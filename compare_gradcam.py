import os
import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from scipy.stats import spearmanr
import glob

def calculate_iou(mask1, mask2):
    intersection = np.logical_and(mask1, mask2)
    union = np.logical_or(mask1, mask2)
    if np.sum(union) == 0:
        return 1.0 if np.sum(intersection) == 0 else 0.0
    return np.sum(intersection) / np.sum(union)

def main():
    fp32_dir = r"d:\Documents\Semester 8\Tugas Akhir\Dokumen Tugas Akhir LaTex\DataBabIV\inference_results\shufflenetv2_FP32\gradcam"
    int8_dir = r"d:\Documents\Semester 8\Tugas Akhir\Dokumen Tugas Akhir LaTex\DataBabIV\inference_results\shufflenetv2_INT8\gradcam"
    
    if not os.path.exists(fp32_dir) or not os.path.exists(int8_dir):
        print("Salah satu atau kedua direktori tidak ditemukan.")
        return

    fp32_images = glob.glob(os.path.join(fp32_dir, "*.png"))
    if not fp32_images:
        fp32_images = glob.glob(os.path.join(fp32_dir, "*.jpg"))
        
    results = []

    for fp32_path in fp32_images:
        filename = os.path.basename(fp32_path)
        int8_path = os.path.join(int8_dir, filename)
        
        if not os.path.exists(int8_path):
            print(f"Warning: File {filename} tidak ditemukan di direktori INT8.")
            continue
            
        img_fp32 = cv2.imread(fp32_path)
        img_int8 = cv2.imread(int8_path)
        
        if img_fp32 is None or img_int8 is None:
            print(f"Warning: Gagal membaca gambar {filename}.")
            continue
            
        if img_fp32.shape != img_int8.shape:
            img_int8 = cv2.resize(img_int8, (img_fp32.shape[1], img_fp32.shape[0]))

        gray_fp32 = cv2.cvtColor(img_fp32, cv2.COLOR_BGR2GRAY)
        gray_int8 = cv2.cvtColor(img_int8, cv2.COLOR_BGR2GRAY)
        
        score_ssim, _ = ssim(gray_fp32, gray_int8, full=True)
        
        flat_fp32 = gray_fp32.flatten()
        flat_int8 = gray_int8.flatten()
        score_spearman, _ = spearmanr(flat_fp32, flat_int8)
        
        _, mask_fp32 = cv2.threshold(gray_fp32, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, mask_int8 = cv2.threshold(gray_int8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        score_iou = calculate_iou(mask_fp32 > 0, mask_int8 > 0)
        
        results.append({
            'Filename': filename,
            'SSIM': score_ssim,
            'Spearman': score_spearman,
            'IoU': score_iou
        })
        print(f"Processed {filename}: SSIM={score_ssim:.4f}, Spearman={score_spearman:.4f}, IoU={score_iou:.4f}")

    if results:
        df = pd.DataFrame(results)
        
        avg_ssim = df['SSIM'].mean()
        avg_spearman = df['Spearman'].mean()
        avg_iou = df['IoU'].mean()
        
        print("\n--- Ringkasan Hasil ---")
        print(f"Rata-rata SSIM: {avg_ssim:.4f}")
        print(f"Rata-rata Spearman Correlation: {avg_spearman:.4f}")
        print(f"Rata-rata IoU: {avg_iou:.4f}")
        
        output_csv = r"d:\Documents\Semester 8\Tugas Akhir\Dokumen Tugas Akhir LaTex\DataBabIV\gradcam_similarity_metrics.csv"
        df.to_csv(output_csv, index=False)
        print(f"\nHasil detail disimpan ke: {output_csv}")
    else:
        print("Tidak ada gambar yang diproses.")

if __name__ == "__main__":
    main()
