# Repository Pelatihan Model dan Konversi ke TFLite

Repository ini berisi kode sumber, data eksperimen, dan hasil akhir untuk pelatihan model deteksi penyakit daun menggunakan arsitektur ShuffleNetV2. Selain proses pelatihan, repository ini mencakup skrip serta hasil konversi model ke format TensorFlow Lite (TFLite) dengan teknik kuantisasi Integer-8 (INT8). Format ini dioptimalkan untuk keperluan inferensi pada perangkat dengan komputasi terbatas seperti perangkat Android.

## Daftar File dan Deskripsi Singkat

Berikut adalah penjelasan mengenai file utama yang terdapat di dalam repository ini:

* **GridSearch_TAShuffleNetV2.ipynb**
  Notebook Jupyter yang berisi alur kerja pelatihan model ShuffleNetV2. Proses ini mencakup pencarian hiperparameter optimal menggunakan metode Grid Search.
  
* **ConvertPTHtoTFLite.py**
  Skrip Python yang dirancang untuk mengonversi model asli PyTorch (.pth) menjadi format antara ONNX, kemudian ke format akhir TensorFlow Lite (.tflite).

* **ConvertPTHtoTFLite.log**
  File log yang berisi rekaman proses dan keluaran dari eksekusi skrip konversi model.

* **inference_master.py**
  Skrip utama untuk melakukan inferensi, penghitungan metrik evaluasi, serta validasi tingkat akurasi model PyTorch maupun model TFLite.

* **requirements.txt**
  Daftar dependensi pustaka Python yang diperlukan untuk menjalankan seluruh proses, mulai dari pelatihan hingga konversi model.

* **sn_run_40_finetune_lr0.01_bs32_optsgd_wd0.pth**
  File bobot (weights) model PyTorch yang merupakan hasil terbaik dari tahapan pelatihan dan fine-tuning.

* **shufflenetv2.onnx** dan **shufflenetv2.onnx.data**
  Model dalam format Open Neural Network Exchange (ONNX) yang bertindak sebagai representasi perantara sebelum dikonversi menjadi TFLite.

* **shufflenetv2_int8.tflite**
  Model klasifikasi akhir dalam format TFLite hasil kuantisasi (INT8) yang siap diimplementasikan langsung pada proyek aplikasi mobile.

* **calib_data.npy** dan **calibration_image_sample_data_20x128x128x3_float32.npy**
  Kumpulan data sampel yang digunakan dalam tahap kalibrasi saat proses kuantisasi model. Data ini memastikan distribusi bobot dan aktivasi dipetakan dengan akurat ke format integer.

* **fake_quant_gradcam_patch.py**
  Modul untuk mensimulasikan efek kuantisasi INT8 pada model PyTorch (fake quantization). Modul ini memungkinkan pembuatan visualisasi Grad-CAM pada model yang berperilaku seperti model terkuantisasi INT8, karena model TFLite INT8 asli tidak mendukung *backpropagation*.

* **compare_gradcam.py**
  Skrip Python untuk mengukur tingkat kemiripan visual antara hasil Grad-CAM dari model FP32 dan model INT8 menggunakan metrik evaluasi seperti SSIM, korelasi Spearman, dan IoU. Skrip ini berguna untuk mengevaluasi dampak kuantisasi terhadap fokus prediksi model.

## Tautan Tambahan

* Link repo prototype aplikasi android yang digunakan untuk tes performa:
  https://github.com/Randyh-25/SolanaScan

* Link google drive yang isinya hasil tes:
  https://drive.google.com/drive/u/0/folders/1nbBlj3DvuaX3huU6hDX4UJOrqu1vcSsD