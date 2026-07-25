import os
import sys
import time
import psutil
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)


try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

try:
    from torchcam.methods import GradCAM
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False


NUM_CLASSES = 13
DATASET_PATH = "balanced_dataset"
INPUT_SIZE = (224, 224)
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]

CLASS_MAPPING = {
    "Potato___healthy": "K01",
    "Potato___Early_blight": "K02",
    "Potato___Late_blight": "K03",
    "Tomato_healthy": "T01",
    "Tomato_Early_blight": "T02",
    "Tomato_Late_blight": "T03",
    "Tomato_Bacterial_spot": "T04",
    "Tomato_Leaf_Mold": "T05",
    "Tomato_Target_Spot": "T06",
    "Tomato_Septoria_leaf_spot": "T07",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "T08",
    "Tomato_Tomato_YellowLeaf__Curl_Virus": "T09",
    "Tomato_Tomato_mosaic_virus": "T10",
    "Tomato__Target_Spot": "T06",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "T09",
    "Tomato__Tomato_mosaic_virus": "T10"
}

MODEL_CONFIGS = {
    
    'shufflenet': {
        'pth': {
            'model_path': "sn_run_40_finetune_lr0.01_bs32_optsgd_wd0.pth",
            'output_dir': "inference_results/shufflenetv2_FP32",
            'arch': 'shufflenet_v2_x1_0',
            'target_layer': 'conv5', 
        },
        'int8': {
            'model_path': "shufflenetv2_int8.tflite",
            'output_dir': "inference_results/shufflenetv2_INT8",
            'arch': 'shufflenet_v2_x1_0',
            'target_layer': 'conv5',
        }
    }
}

print(f"Device: {DEVICE}")
print(f"Dataset path: {DATASET_PATH}")
print(f"Grad-CAM available: {GRADCAM_AVAILABLE}")
print(f"TensorFlow available: {TF_AVAILABLE}")

def get_user_choice():
    """Get model and type choice from user."""
    print("\n" + "="*70)
    print("UNIFIED MODEL INFERENCE")
    print("="*70)
    
    selected_model = 'shufflenet'
    
    print("\nPilih Tipe:")
    print("  1. PyTorch (PTH)")
    print("  2. TensorFlow Lite INT8")
    type_choice = input("Masukkan pilihan (1/2): ").strip()
    
    if type_choice == '1':
        selected_type = 'pth'
    elif type_choice == '2':
        if not TF_AVAILABLE:
            print("Error: TensorFlow tidak terinstal!")
            sys.exit(1)
        selected_type = 'int8'
    else:
        print("Error: Pilihan tidak valid!")
        sys.exit(1)
    
    return selected_model, selected_type

def load_pytorch_model(model_arch, model_path, num_classes, device):
    """Load PyTorch model."""
    if model_arch == 'shufflenet_v2_x1_0':
        model = models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {model_arch}")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file tidak ada: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    print(f"PyTorch model loaded: {model_path}")
    return model


def load_tflite_interpreter(model_path):
    """Load TFLite model interpreter."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"TFLite model file tidak ada: {model_path}")
    
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"TFLite model loaded: {model_path}")
    print(f"   Input shape: {input_details[0]['shape']}, dtype: {input_details[0]['dtype']}")
    print(f"   Output shape: {output_details[0]['shape']}, dtype: {output_details[0]['dtype']}")
    
    return interpreter, input_details, output_details

def load_test_dataset(dataset_path, input_size, batch_size):
    """Load dataset dan reproduksi EXACT split yang sama dengan training asli."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset folder tidak ada: {dataset_path}")

    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)
    ])

    full_dataset = datasets.ImageFolder(dataset_path, transform=transform)
    class_names = full_dataset.classes

    # --- REPRODUKSI SPLIT ASLI DARI NOTEBOOK TRAINING ---
    # Metode ini HARUS SAMA PERSIS dengan yang dipakai saat grid search,
    # supaya test_idx yang dihasilkan identik dan tidak ada data leakage.
    import random as python_random
    total_len = len(full_dataset)
    train_len = int(0.75 * total_len)
    val_len = int(0.15 * total_len)
    test_len = total_len - train_len - val_len

    indices = list(range(total_len))
    python_random.seed(42)
    python_random.shuffle(indices)

    train_idx = indices[:train_len]
    val_idx = indices[train_len:train_len + val_len]
    test_idx = indices[train_len + val_len:]
    # --- AKHIR REPRODUKSI SPLIT ---

    print(f"\nDataset Info:")
    print(f"  Total citra: {total_len}")
    print(f"  Total kelas: {len(class_names)}")
    print(f"  Split (train/val/test): {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    test_dataset = torch.utils.data.Subset(full_dataset, test_idx)
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    print(f"  Test set: {len(test_dataset)} citra in {len(test_loader)} batches")

    return test_loader, test_dataset, class_names, full_dataset

def inference_pytorch(model, test_loader, device, class_names):
    """PyTorch inference."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    inference_times = []
    
    print("\nRunning PyTorch inference...")
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            labels = labels.to(device)
            
            start_time = time.perf_counter()
            outputs = model(images)
            end_time = time.perf_counter()
            
            batch_inference_time = (end_time - start_time) / images.size(0) * 1000
            inference_times.extend([batch_inference_time] * images.size(0))
            
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(torch.nn.functional.softmax(outputs, dim=1).cpu().numpy())
            
            if (batch_idx + 1) % max(1, len(test_loader) // 5) == 0:
                print(f"  Progress: {batch_idx + 1}/{len(test_loader)} batches")
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs), inference_times

def inference_tflite(interpreter, input_details, output_details, test_loader, device, class_names):
    """TFLite INT8 inference."""
    all_preds = []
    all_labels = []
    all_probs = []
    inference_times = []
    
    print("\nRunning TFLite inference...")
    
    input_dtype = input_details[0]['dtype']
    output_dtype = output_details[0]['dtype']
    
    print(f"  Input dtype: {input_dtype}, Output dtype: {output_dtype}")
    
    for batch_idx, (images, labels) in enumerate(test_loader):
        batch_size = images.size(0)
        
        for i in range(batch_size):
            image_tensor = images[i]
            label = int(labels[i])
            
            image_np = image_tensor.cpu().numpy()
            image_nhwc = np.transpose(image_np, (1, 2, 0))
            
            if input_dtype == np.int8:
                input_scale, input_zero_point = input_details[0]['quantization']
                image_prep = np.round((image_nhwc / input_scale) + input_zero_point)
                image_prep = np.clip(image_prep, -128, 127).astype(np.int8)
            elif input_dtype == np.uint8:
                input_scale, input_zero_point = input_details[0]['quantization']
                image_prep = np.round((image_nhwc / input_scale) + input_zero_point)
                image_prep = np.clip(image_prep, 0, 255).astype(np.uint8)
            else:
                image_prep = image_nhwc.astype(np.float32)
            
            image_batch = np.expand_dims(image_prep, axis=0)
            interpreter.set_tensor(input_details[0]['index'], image_batch)
            
            start_time = time.perf_counter()
            interpreter.invoke()
            end_time = time.perf_counter()
    
            inference_times.append((end_time - start_time) * 1000)
            
            output_tensor = interpreter.get_tensor(output_details[0]['index'])
            output_np = output_tensor.squeeze()
            
            if output_dtype == np.int8 or output_dtype == np.uint8:
                scale, zero_point = output_details[0]['quantization']
                if scale != 0:
                    output_float = (output_np.astype(np.float32) - zero_point) * scale
                else:
                    output_float = output_np.astype(np.float32)
            else:
                output_float = output_np.astype(np.float32)
            
            output_probs = np.exp(output_float) / np.sum(np.exp(output_float))
            pred = int(np.argmax(output_probs))
            
            all_preds.append(pred)
            all_labels.append(label)
            all_probs.append(output_probs)
        
        if (batch_idx + 1) % max(1, len(test_loader) // 5) == 0:
            print(f"  Progress: {batch_idx + 1}/{len(test_loader)} batches")
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs), inference_times

def compute_detailed_metrics(all_preds, all_labels, class_names):
    """Compute global and per-class metrics."""
    accuracy = accuracy_score(all_labels, all_preds)
    precision_weighted = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall_weighted = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    
    cm = confusion_matrix(all_labels, all_preds)
    per_class_metrics = {}
    
    for i, class_name in enumerate(class_names):
        y_true_class = (all_labels == i).astype(int)
        y_pred_class = (all_preds == i).astype(int)
        
        tp = np.sum(y_true_class & y_pred_class)
        fp = np.sum((1 - y_true_class) & y_pred_class)
        fn = np.sum(y_true_class & (1 - y_pred_class))
        tn = np.sum((1 - y_true_class) & (1 - y_pred_class))
        
        class_accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        class_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        class_recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        class_f1 = 2 * (class_precision * class_recall) / (class_precision + class_recall) if (class_precision + class_recall) > 0 else 0
        
        per_class_metrics[class_name] = {
            'accuracy': class_accuracy,
            'precision': class_precision,
            'recall': class_recall,
            'f1': class_f1,
            'samples': np.sum(all_labels == i)
        }
    
    print("\n" + "="*70)
    print("METRIK PERFORMA GLOBAL")
    print("="*70)
    print(f"Accuracy:   {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision:  {precision_weighted:.4f}")
    print(f"Recall:     {recall_weighted:.4f}")
    print(f"F1-Score:   {f1_weighted:.4f}")
    print("="*70)
    
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT (PER-CLASS)")
    print("="*70)
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
    
    return {
        'accuracy': accuracy,
        'precision': precision_weighted,
        'recall': recall_weighted,
        'f1': f1_weighted,
        'per_class': per_class_metrics
    }


def compute_confusion_matrix(all_preds, all_labels, class_names, output_dir):
    """Compute and visualize confusion matrix."""
    cm = confusion_matrix(all_labels, all_preds)
    
    short_class_names = [CLASS_MAPPING.get(name, name) for name in class_names]
    
    plt.figure(figsize=(14, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=short_class_names, yticklabels=short_class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=0, ha='center', fontsize=16)
    plt.yticks(rotation=0, fontsize=16)
    plt.tight_layout()
    
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved: {cm_path}")
    plt.close()
    
    return cm

def compute_inference_stats(inference_times):
    """Compute inference statistics."""
    print("\n" + "="*70)
    print("INFERENCE TIME STATISTICS")
    print("="*70)
    print(f"Mean:   {np.mean(inference_times):.2f} ms/image")
    print(f"Median: {np.median(inference_times):.2f} ms/image")
    print(f"Std:    {np.std(inference_times):.2f} ms/image")
    print(f"Min:    {np.min(inference_times):.2f} ms/image")
    print(f"Max:    {np.max(inference_times):.2f} ms/image")
    print(f"FPS:    {1000/np.mean(inference_times):.2f} frames/second")
    print("="*70)
    
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    memory_rss_mb = mem_info.rss / (1024 ** 2)
    memory_vms_mb = mem_info.vms / (1024 ** 2)
    
    print("\nMEMORY USAGE")
    print(f"  Process RSS: {memory_rss_mb:.2f} MB")
    print(f"  Process VMS: {memory_vms_mb:.2f} MB")
    
    cpu_percent = psutil.cpu_percent(interval=1)
    cpu_count = psutil.cpu_count(logical=True)
    vmem = psutil.virtual_memory()
    swap = psutil.swap_memory()
    
    print("\nSYSTEM STATS")
    print(f"  CPU usage: {cpu_percent:.1f}%")
    print(f"  Logical CPUs: {cpu_count}")
    print(f"  Virtual mem: {vmem.available/(1024**2):.1f} MB available")
    print(f"  Swap: {swap.used/(1024**2):.1f} MB used")
    
    return {
        'mean_time': np.mean(inference_times),
        'median_time': np.median(inference_times),
        'std_time': np.std(inference_times),
        'min_time': np.min(inference_times),
        'max_time': np.max(inference_times),
        'fps': 1000/np.mean(inference_times),
        'memory_rss_mb': memory_rss_mb,
        'memory_vms_mb': memory_vms_mb,
        'cpu_percent': cpu_percent,
        'cpu_count': cpu_count,
        'virtual_mem_available_mb': vmem.available / (1024 ** 2),
        'swap_used_mb': swap.used / (1024 ** 2),
    }

def get_true_positive_samples(all_preds, all_labels, test_dataset, num_samples=20):
    """Get true positive sample indices."""
    tp_indices = np.where(all_preds == all_labels)[0]
    
    if len(tp_indices) < num_samples:
        print(f"Warning: Only {len(tp_indices)} TP samples available (requested {num_samples})")
        selected_indices = tp_indices
    else:
        selected_indices = np.random.choice(tp_indices, num_samples, replace=False)
    
    return selected_indices


def visualize_gradcam(model, test_dataset, class_names, tp_indices, device, output_dir, model_arch, num_visualize=5):
    """Visualize Grad-CAM for one sample per class."""
    if not GRADCAM_AVAILABLE:
        print("Grad-CAM skipped - torchcam not installed")
        return
    
    if model_arch == 'shufflenet_v2_x1_0':
        target_layer = model.conv5
    else:
        print("Unknown architecture for Grad-CAM")
        return
    
    print(f"\nGenerating Grad-CAM visualizations...")
    
    selected_by_class = {}
    for idx in range(len(test_dataset)):
        _, lbl = test_dataset[idx]
        if int(lbl) not in selected_by_class:
            selected_by_class[int(lbl)] = idx
        if len(selected_by_class) == len(class_names):
            break
    
    with GradCAM(model, target_layer=target_layer) as cam_extractor:
        vis_idx = 0
        for class_idx in range(len(class_names)):
            if class_idx not in selected_by_class:
                continue
            
            sample_idx = selected_by_class[class_idx]
            image, label = test_dataset[sample_idx]
            image_np = image.numpy()
            
            # Denormalize
            image_denorm = np.transpose(image_np, (1, 2, 0))
            image_denorm = (image_denorm * np.array(IMG_STD).reshape(1, 1, 3) +
                           np.array(IMG_MEAN).reshape(1, 1, 3))
            image_denorm = np.clip(image_denorm, 0, 1)
            
            # Grad-CAM
            image_batch = image.unsqueeze(0).to(device)
            with torch.enable_grad():
                output = model(image_batch)
            
            activation_map = cam_extractor(output.argmax().item(), output)[0]
            
            act = activation_map
            if act.dim() == 2:
                act = act.unsqueeze(0).unsqueeze(0)
            elif act.dim() == 3:
                act = act.unsqueeze(0)
            
            act_resized = F.interpolate(act.float(), size=(image_np.shape[1], image_np.shape[2]), 
                                       mode='bilinear', align_corners=False)
            activation_map_resized = act_resized.squeeze().cpu().numpy()
            activation_map_resized = activation_map_resized - activation_map_resized.min()
            activation_map_resized = activation_map_resized / (activation_map_resized.max() + 1e-8)
            
            # Plot
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            
            true_label_name = class_names[label]
            pred_label_name = class_names[output.argmax().item()]
            short_true = CLASS_MAPPING.get(true_label_name, true_label_name)
            short_pred = CLASS_MAPPING.get(pred_label_name, pred_label_name)
            
            axes[0].imshow(image_denorm)
            axes[0].set_title(f"Original\nTrue: {short_true}", fontsize=10)
            axes[0].axis('off')
            
            axes[1].imshow(activation_map_resized, cmap='jet')
            axes[1].set_title("Grad-CAM", fontsize=10)
            axes[1].axis('off')
            
            axes[2].imshow(image_denorm)
            axes[2].imshow(activation_map_resized, cmap='jet', alpha=0.5)
            axes[2].set_title(f"Overlay\nPred: {short_pred}", fontsize=10)
            axes[2].axis('off')
            
            plt.tight_layout()
            gradcam_path = os.path.join(output_dir, "gradcam", 
                                       f"gradcam_{vis_idx:02d}_{class_idx:02d}_{short_true}.png")
            os.makedirs(os.path.dirname(gradcam_path), exist_ok=True)
            plt.savefig(gradcam_path, dpi=100, bbox_inches='tight')
            plt.close()
            
            vis_idx += 1
            if vis_idx >= num_visualize:
                break
    
    print(f"  Grad-CAM visualizations saved to {output_dir}/gradcam/")

def save_detailed_summary(summary_path, model_name, model_type, metrics, inference_stats, 
                         all_preds, all_labels, class_names):
    """Save detailed summary with per-class metrics."""
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write(f"UNIFIED INFERENCE SUMMARY\n")
        f.write(f"Model: {model_name.upper()} | Type: {model_type.upper()}\n")
        f.write("="*80 + "\n\n")
        
        f.write("GLOBAL METRICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Accuracy:   {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)\n")
        f.write(f"Precision:  {metrics['precision']:.4f}\n")
        f.write(f"Recall:     {metrics['recall']:.4f}\n")
        f.write(f"F1-Score:   {metrics['f1']:.4f}\n\n")
        
        f.write("PER-CLASS METRICS\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Class Name':<35} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}\n")
        f.write("-"*80 + "\n")
        
        for class_name in class_names:
            cm = metrics['per_class'][class_name]
            f.write(f"{class_name:<35} {cm['accuracy']:<12.4f} {cm['precision']:<12.4f} {cm['recall']:<12.4f} {cm['f1']:<12.4f}\n")
        
        f.write("\n")
  
        f.write("INFERENCE STATISTICS\n")
        f.write("-"*80 + "\n")
        f.write(f"Mean Time:     {inference_stats['mean_time']:.2f} ms/image\n")
        f.write(f"Median Time:   {inference_stats['median_time']:.2f} ms/image\n")
        f.write(f"Std Dev:       {inference_stats['std_time']:.2f} ms/image\n")
        f.write(f"Min Time:      {inference_stats['min_time']:.2f} ms/image\n")
        f.write(f"Max Time:      {inference_stats['max_time']:.2f} ms/image\n")
        f.write(f"FPS:           {inference_stats['fps']:.2f} frames/second\n\n")
        
        f.write("MEMORY & SYSTEM STATS\n")
        f.write("-"*80 + "\n")
        f.write(f"Process RSS Memory:       {inference_stats['memory_rss_mb']:.2f} MB\n")
        f.write(f"Process VMS Memory:       {inference_stats['memory_vms_mb']:.2f} MB\n")
        f.write(f"CPU Usage (1s avg):       {inference_stats['cpu_percent']:.1f}%\n")
        f.write(f"Logical CPUs:             {inference_stats['cpu_count']}\n")
        f.write(f"Virtual Memory Available: {inference_stats['virtual_mem_available_mb']:.1f} MB\n")
        f.write(f"Swap Used:                {inference_stats['swap_used_mb']:.1f} MB\n\n")
        
        f.write("DETAILED PER-CLASS ANALYSIS\n")
        f.write("-"*80 + "\n")
        
        for i, class_name in enumerate(class_names):
            cm = metrics['per_class'][class_name]
            samples = cm['samples']
            f.write(f"\n[{i:2d}] {class_name}\n")
            f.write(f"     Samples:   {samples}\n")
            f.write(f"     Accuracy:  {cm['accuracy']:.4f} ({cm['accuracy']*100:.2f}%)\n")
            f.write(f"     Precision: {cm['precision']:.4f}\n")
            f.write(f"     Recall:    {cm['recall']:.4f}\n")
            f.write(f"     F1-Score:  {cm['f1']:.4f}\n")
    
    print(f"Detailed summary saved: {summary_path}")

if __name__ == "__main__":
    model_name, model_type = get_user_choice()
    config = MODEL_CONFIGS[model_name][model_type]
    
    print(f"\nSelected: {model_name.upper()} + {model_type.upper()}")
    print(f"Model path: {config['model_path']}")
    print(f"Output dir: {config['output_dir']}")
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(os.path.join(config['output_dir'], "gradcam"), exist_ok=True)
    
    test_loader, test_dataset, class_names, full_dataset = load_test_dataset(
        DATASET_PATH, INPUT_SIZE, BATCH_SIZE
    )
    
    if model_type == 'pth':
        model = load_pytorch_model(config['arch'], config['model_path'], NUM_CLASSES, DEVICE)
        all_preds, all_labels, all_probs, inference_times = inference_pytorch(
            model, test_loader, DEVICE, class_names
        )
    else:
        from fake_quant_gradcam_patch import load_fake_quantized_int8_model
        
        interpreter, input_details, output_details = load_tflite_interpreter(config['model_path'])
        all_preds, all_labels, all_probs, inference_times = inference_tflite(
            interpreter, input_details, output_details, test_loader, DEVICE, class_names
        )
        
        # Menggunakan model simulasi INT8 (Fake-Quant + STE) untuk Grad-CAM
        model = load_fake_quantized_int8_model(
            config['arch'], 
            MODEL_CONFIGS[model_name]['pth']['model_path'],
            NUM_CLASSES, 
            DEVICE,
            calib_loader=test_loader,
            w_bits=8, a_bits=8, calib_batches=5
        )

    metrics = compute_detailed_metrics(all_preds, all_labels, class_names)
    
    compute_confusion_matrix(all_preds, all_labels, class_names, config['output_dir'])
   
    inference_stats = compute_inference_stats(inference_times)
    
    if GRADCAM_AVAILABLE:
        tp_indices = get_true_positive_samples(all_preds, all_labels, test_dataset, num_samples=20)
        visualize_gradcam(model, test_dataset, class_names, tp_indices, DEVICE, 
                         config['output_dir'], config['arch'], num_visualize=13)
    else:
        print("\nGrad-CAM skipped - install torchcam")
    
    summary_path = os.path.join(config['output_dir'], "summary_detailed.txt")
    save_detailed_summary(summary_path, model_name, model_type, metrics, 
                         inference_stats, all_preds, all_labels, class_names)
    
    print(f"\n" + "="*70)
    print(f"All outputs saved to: {config['output_dir']}")
    print(f"Inference complete!")
    print("="*70)
