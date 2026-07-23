import os
import glob
import shutil
import subprocess
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms

# jumlah kelas, dataset, dan device
NUM_CLASSES = 13
DATASET_PATH = "balanced_dataset"  
CALIB_NPY = "calib_data.npy"
ONNX2TF_SAMPLE_NPY = "calibration_image_sample_data_20x128x128x3_float32.npy"
BATCH_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Mulai konversi — device: {DEVICE}")

# kalibrasi untuk quantization INT8
def generate_calibration_data():
    print("Menyiapkan data kalibrasi INT8 dari dataset lokal...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Folder '{DATASET_PATH}' tidak ditemukan di direktori ini.")

    dataset = datasets.ImageFolder(
        DATASET_PATH,
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
    )

    sample_count = min(100, len(dataset))
    indices = torch.randperm(len(dataset))[:sample_count].tolist()

    print(f"Mengambil {sample_count} gambar sampel untuk kalibrasi...")
    calib_samples = []
    for sample_idx in indices:
        img_tensor, _ = dataset[sample_idx]
        img_nhwc = img_tensor.numpy().transpose(1, 2, 0).astype(np.float32)
        calib_samples.append(img_nhwc)

    calib_data_np = np.stack(calib_samples, axis=0)
    np.save(CALIB_NPY, calib_data_np)
    print(f"Data kalibrasi tersimpan: '{CALIB_NPY}' dengan shape {calib_data_np.shape}\n")


def ensure_onnx2tf_sample_data():
    if os.path.exists(ONNX2TF_SAMPLE_NPY):
        return

    sample_data = np.random.rand(20, 128, 128, 3).astype(np.float32)
    np.save(ONNX2TF_SAMPLE_NPY, sample_data)
    print(f"File sample lokal onnx2tf dibuat: {ONNX2TF_SAMPLE_NPY}")

# ekspor & quantize (ONNX -> TFLite INT8)
def export_and_quantize(pytorch_model, pth_weights_path, base_name):
    print(f"=== Memproses: {base_name} ===")

    if not os.path.exists(pth_weights_path):
        print(f"Lewati: bobot '{pth_weights_path}' tidak ditemukan.\n")
        return

    #muat bobot, pindah ke device, dan ekspor model ke ONNX
    pytorch_model.load_state_dict(torch.load(pth_weights_path, map_location=DEVICE))
    pytorch_model = pytorch_model.to(DEVICE)
    pytorch_model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)
    onnx_file_path = f"{base_name}.onnx"

    torch.onnx.export(
        pytorch_model, dummy_input, onnx_file_path,
        export_params=True, opset_version=18,
        do_constant_folding=True, input_names=['input'], output_names=['output']
    )
    print(f"ONNX dibuat: {onnx_file_path}")

    # jalankan onnx2tf dengan data kalibrasi npy
    out_dir = f"{base_name}_tflite_out"
    print("Menjalankan onnx2tf untuk konversi dan quantize...")
    ensure_onnx2tf_sample_data()

    onnx2tf_exe = os.path.join(".venv", "Scripts", "onnx2tf.exe")
    onnx2tf_cmd = onnx2tf_exe if os.path.exists(onnx2tf_exe) else "onnx2tf"

    cmd = [
        onnx2tf_cmd,
        "-i", onnx_file_path,
        "-o", out_dir,
        "-b", "1",
        "-oiqt",
        "-qt", "per-tensor",
        "-iqd", "int8",
        "-oqd", "int8",
        "-nuo",
        "-cind", "input", CALIB_NPY,
        "[[[[0.485,0.456,0.406]]]]",
        "[[[[0.229,0.224,0.225]]]]",
        "-n",
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"onnx2tf gagal dengan exit code {result.returncode}.")

    # nyalin file .tflite hasil ke lokasi kerja jika tersedia
    final_tflite_path = f"{base_name}_int8.tflite"
    tflite_files = glob.glob(f"{out_dir}/*full_integer_quant*.tflite")
    if not tflite_files:
        tflite_files = glob.glob(f"{out_dir}/*integer_quant*.tflite")
    if not tflite_files:
        tflite_files = glob.glob(f"{out_dir}/*.tflite")

    if tflite_files:
        shutil.copy(tflite_files[0], final_tflite_path)
        print(f"Berhasil: {final_tflite_path}")
    else:
        print("Gagal membuat TFLite INT8 — cek keluaran onnx2tf di terminal.")

    if os.path.exists(final_tflite_path):
        pth_size = os.path.getsize(pth_weights_path) / (1024 * 1024)
        tflite_size = os.path.getsize(final_tflite_path) / (1024 * 1024)
        print(f"Perbandingan ukuran {base_name}:")
        print(f"- .pth  : {pth_size:.2f} MB")
        print(f"- .tflite: {tflite_size:.2f} MB\n")

# proses konversi
if __name__ == "__main__":
    generate_calibration_data()
    
    model_shufflenet = models.shufflenet_v2_x1_0(weights=None)
    model_shufflenet.fc = nn.Linear(model_shufflenet.fc.in_features, NUM_CLASSES)
    export_and_quantize(model_shufflenet, 'sn_run_40_finetune_lr0.01_bs32_optsgd_wd0.pth', 'shufflenetv2')
    print("Done.")