"""
    TFLite INT8 graph tidak mendukung backpropagation (non-differentiable),
    sehingga Grad-CAM tidak bisa dijalankan langsung di atasnya. Sebagai
    gantinya, modul ini men-simulasikan numerik INT8 di dalam PyTorch
    (fake quantization / quantize-dequantize) pada bobot DAN aktivasi model,
    memakai skema per-tensor 8-bit -- konsisten dengan flag `-qt per-tensor`
    yang sudah dipakai pada pipeline konversi TFLite asli. Straight-through
    estimator (STE) dipakai supaya forward pass tetap bisa di-backprop untuk
    kebutuhan Grad-CAM, sementara nilai yang dipropagasikan ke depan tetap
    mencerminkan efek pembulatan/pemotongan presisi INT8.

    Hasilnya: heatmap "INT8" yang dihasilkan benar-benar berasal
    dari model yang telah mengalami distorsi kuantisasi, bukan re-run FP32.
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. Fake-quantization BOBOT (weight-only, per-tensor symmetric INT8)
# ---------------------------------------------------------------------------
def fake_quantize_weights_(model, bits=8):
    """
    Membulatkan bobot setiap Conv2d/Linear ke presisi INT8 (per-tensor,
    symmetric), lalu dequantize kembali ke float secara in-place.
    Tidak mengubah struktur/attribute model (mis. model.conv5 tetap valid),
    hanya nilai .weight.data-nya.
    """
    qmax = 2 ** (bits - 1) - 1
    qmin = -2 ** (bits - 1)

    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                w = module.weight.data
                scale = w.abs().max() / qmax
                if scale > 0:
                    w_q = torch.clamp(torch.round(w / scale), qmin, qmax)
                    module.weight.data = w_q * scale
    return model


# ---------------------------------------------------------------------------
# 2. Fake-quantization AKTIVASI (per-tensor affine, via forward hook + STE)
# ---------------------------------------------------------------------------
class ActivationQuantCalibrator:
    """
    Tahap 1 (enabled=True)  : mengumpulkan statistik min/max tiap layer.
    Tahap 2 (enabled=False) : menerapkan fake-quant INT8 memakai statistik
                              yang sudah dikalibrasi, dengan STE agar
                              gradien tetap mengalir untuk Grad-CAM.
    """
    def __init__(self):
        self.stats = {}       # nama_layer -> [min, max]
        self.enabled = True   # True = mode kalibrasi

    def make_hook(self, name, bits=8):
        def hook(module, inp, out):
            if self.enabled:
                with torch.no_grad():
                    mn, mx = out.min().item(), out.max().item()
                    if name not in self.stats:
                        self.stats[name] = [mn, mx]
                    else:
                        self.stats[name][0] = min(self.stats[name][0], mn)
                        self.stats[name][1] = max(self.stats[name][1], mx)
                return out

            mn, mx = self.stats[name]
            qmin, qmax = 0, 2 ** bits - 1
            scale = max((mx - mn) / (qmax - qmin), 1e-8)
            zero_point = qmin - mn / scale

            out_q = torch.clamp(torch.round(out / scale + zero_point), qmin, qmax)
            out_dq = (out_q - zero_point) * scale

            # Straight-through estimator: forward pakai nilai terkuantisasi,
            # backward tetap pakai gradien dari `out` asli.
            return out + (out_dq - out).detach()
        return hook


def attach_activation_fake_quant(model, calibrator, bits=8,
                                  layer_types=(nn.Conv2d, nn.ReLU)):
    handles = []
    for name, module in model.named_modules():
        if isinstance(module, layer_types):
            h = module.register_forward_hook(calibrator.make_hook(name, bits=bits))
            handles.append(h)
    return handles


# ---------------------------------------------------------------------------
# 3. Fungsi utama: bangun model "INT8 tersimulasi" siap pakai untuk Grad-CAM
# ---------------------------------------------------------------------------
def load_fake_quantized_int8_model(model_arch, fp32_model_path, num_classes,
                                    device, calib_loader,
                                    w_bits=8, a_bits=8, calib_batches=5):
    """
    Mengembalikan model PyTorch yang bobot & aktivasinya sudah disimulasikan
    ke presisi INT8 (per-tensor), tapi tetap differentiable

    Parameters
    ----------
    model_arch, fp32_model_path, num_classes, device : sama seperti
        load_pytorch_model() yang sudah ada di inference_master.py
    calib_loader : DataLoader (bisa pakai `test_loader` yang sudah ada)
    calib_batches : jumlah batch dipakai untuk mengumpulkan statistik
        min/max aktivasi (5 batch @ batch_size=32 = 160 citra, cukup
        representatif untuk PTQ per-tensor)
    """
    # import lokal supaya file ini tidak bergantung urutan import di caller
    from inference_master import load_pytorch_model

    model = load_pytorch_model(model_arch, fp32_model_path, num_classes, device)
    model.eval()

    fake_quantize_weights_(model, bits=w_bits)

    calibrator = ActivationQuantCalibrator()
    attach_activation_fake_quant(model, calibrator, bits=a_bits)

    print(f"Kalibrasi aktivasi fake-quant ({calib_batches} batch)...")
    with torch.no_grad():
        for i, (images, _) in enumerate(calib_loader):
            model(images.to(device))
            if i + 1 >= calib_batches:
                break

    calibrator.enabled = False  # switch ke mode terapkan fake-quant
    print(f"Fake-quant INT8 model siap ({len(calibrator.stats)} layer aktivasi terkalibrasi).")

    return model
