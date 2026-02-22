#!/usr/bin/env python3
"""
Export AdaptiveRespiratoryModel (.pth) → ONNX for mobile deployment.

This script exports TWO separate ONNX models:
  1. preprocessing.onnx  – audio waveform → mel-PCEN spectrograms
  2. classifier.onnx     – spectrograms → logits (normal / abnormal)

Splitting them lets us keep the preprocessing in pure torch (no HF dependency
at runtime) and makes the classifier model smaller and easier to optimise.

Usage:
    python export_to_onnx.py \
        --checkpoint best_model.pth \
        --output_dir ./onnx_models \
        --num_classes 2

Requirements:
    pip install torch torchaudio transformers onnx onnxruntime
"""

import argparse
import math
import os
import sys
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ---------------------------------------------------------------------------
# 1.  Re-create the audio preprocessing as a traceable nn.Module
# ---------------------------------------------------------------------------

def _enclosing_power_of_two(value: int) -> int:
    return int(2 ** math.ceil(math.log2(value))) if value > 0 else 1


class AudioPreprocessor(nn.Module):
    """
    Converts raw 16 kHz mono audio → [B, num_chunks, 1, 192, 128] spectrograms.

    This reimplements the HeAR `preprocess_audio` + chunking logic from your
    training code so it can be traced to ONNX.
    """

    SAMPLE_RATE = 16_000
    CHUNK_SAMPLES = 32_000          # 2 s × 16 kHz
    FRAME_LENGTH = 16 * 25          # 400
    FRAME_STEP = 160
    NUM_MEL_BINS = 128
    TARGET_H = 192
    TARGET_W = 128

    def __init__(self, max_duration: float = 12.0):
        super().__init__()
        self.max_samples = int(self.SAMPLE_RATE * max_duration)

        # Pre-compute mel weight matrix and register as buffer
        fft_length = _enclosing_power_of_two(self.FRAME_LENGTH)
        num_spec_bins = fft_length // 2 + 1
        mel_matrix = self._build_mel_matrix(num_spec_bins)
        self.register_buffer("mel_matrix", mel_matrix)

    # -- mel filter bank (matches audio_utils._linear_to_mel_weight_matrix) ---
    @staticmethod
    def _hertz_to_mel(f):
        return 1127.0 * torch.log(1.0 + f / 700.0)

    def _build_mel_matrix(self, num_spectrogram_bins, sample_rate=16000,
                          lower_edge_hertz=80.0, upper_edge_hertz=7600.0,
                          num_mel_bins=128):
        nyquist = sample_rate / 2.0
        bands_to_zero = 1
        linear_frequencies = torch.linspace(0, nyquist, num_spectrogram_bins)[bands_to_zero:]
        spectrogram_bins_mel = self._hertz_to_mel(linear_frequencies).unsqueeze(1)

        band_edges_mel = torch.linspace(
            self._hertz_to_mel(torch.tensor(lower_edge_hertz)),
            self._hertz_to_mel(torch.tensor(upper_edge_hertz)),
            num_mel_bins + 2,
        )
        band_edges_mel = band_edges_mel.unfold(0, 3, 1)
        lower_edge_mel = band_edges_mel[:, 0].unsqueeze(0)
        center_mel = band_edges_mel[:, 1].unsqueeze(0)
        upper_edge_mel = band_edges_mel[:, 2].unsqueeze(0)

        lower_slopes = (spectrogram_bins_mel - lower_edge_mel) / (center_mel - lower_edge_mel)
        upper_slopes = (upper_edge_mel - spectrogram_bins_mel) / (upper_edge_mel - center_mel)
        mel_weights = torch.maximum(torch.tensor(0.0), torch.minimum(lower_slopes, upper_slopes))
        mel_weights = F.pad(mel_weights, (0, 0, bands_to_zero, 0), value=0.0)
        return mel_weights  # [num_spec_bins, num_mel_bins]

    # -- PCEN (simplified, no loop – use the EMA from audio_utils) -----------
    @staticmethod
    def _ema(inputs, smooth_coef=0.04):
        """Simple EMA across time dimension (dim=1)."""
        B, T, C = inputs.shape
        out = torch.zeros_like(inputs)
        state = inputs[:, 0, :]
        out[:, 0, :] = state
        for t in range(1, T):
            state = smooth_coef * inputs[:, t, :] + (1 - smooth_coef) * state
            out[:, t, :] = state
        return out

    @staticmethod
    def _pcen(mel, alpha=0.8, smooth_coef=0.04, delta=2.0, root=2.0, floor=1e-8):
        ema = AudioPreprocessor._ema(mel, smooth_coef)
        return (mel / (floor + ema) ** alpha + delta) ** (1.0 / root) - delta ** (1.0 / root)

    def _mel_pcen(self, x):
        x = x.float()
        x = x - x.min(dim=-1, keepdim=True).values
        x = x / (x.max(dim=-1, keepdim=True).values + 1e-8)
        x = x * 2 - 1

        # STFT
        window = torch.hann_window(self.FRAME_LENGTH, device=x.device, dtype=x.dtype)
        fft_length = _enclosing_power_of_two(self.FRAME_LENGTH)

        # Pad
        n_frames = math.ceil(x.shape[-1] / self.FRAME_STEP) if x.shape[-1] > 0 else 0
        padded_length = max(0, (n_frames - 1) * self.FRAME_STEP + self.FRAME_LENGTH) if n_frames > 0 else self.FRAME_LENGTH
        padding_needed = max(0, padded_length - x.shape[-1])
        if padding_needed > 0:
            x = F.pad(x, (0, padding_needed))

        framed = x.unfold(-1, self.FRAME_LENGTH, self.FRAME_STEP)
        framed = framed * window
        stft = torch.fft.rfft(framed, n=fft_length, dim=-1)
        spectrograms = torch.abs(stft) ** 2

        mel = torch.matmul(spectrograms, self.mel_matrix.to(x.device))
        return self._pcen(mel)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: [B, samples] mono 16 kHz audio (up to max_duration seconds)

        Returns:
            spectrograms: [B, num_chunks, 1, 192, 128]
            lengths:      [B] number of valid chunks per sample
        """
        B = waveform.shape[0]
        # Truncate
        if waveform.shape[1] > self.max_samples:
            waveform = waveform[:, :self.max_samples]

        total_samples = waveform.shape[1]
        num_chunks = max(1, math.ceil(total_samples / self.CHUNK_SAMPLES))

        all_specs = []
        for i in range(num_chunks):
            start = i * self.CHUNK_SAMPLES
            end = min(start + self.CHUNK_SAMPLES, total_samples)
            chunk = waveform[:, start:end]
            if chunk.shape[1] < self.CHUNK_SAMPLES:
                chunk = F.pad(chunk, (0, self.CHUNK_SAMPLES - chunk.shape[1]))

            spec = self._mel_pcen(chunk)               # [B, T_frames, 128]
            spec = spec.unsqueeze(1)                     # [B, 1, T_frames, 128]
            spec = F.interpolate(spec, size=(192, 128), mode='bilinear', align_corners=False)
            all_specs.append(spec)

        # Stack: [B, num_chunks, 1, 192, 128]
        stacked = torch.stack(all_specs, dim=1)
        return stacked


# ---------------------------------------------------------------------------
# 2.  Re-create the classifier head (loads from checkpoint)
# ---------------------------------------------------------------------------
class GatedAttentionPool(nn.Module):
    def __init__(self, dim, attn_hidden=128, dropout=0.0):
        super().__init__()
        self.V = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, attn_hidden))
        self.U = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, attn_hidden))
        self.w = nn.Linear(attn_hidden, 1)

    def forward(self, x, lengths):
        Vx = self.V(x)
        Ux = self.U(x)
        scores = self.w(Vx * Ux).squeeze(-1)
        idxs = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        mask = idxs >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=1)
        pooled = torch.sum(x * attn.unsqueeze(-1), dim=1)
        return pooled, attn


class LoRALinear(nn.Module):
    def __init__(self, base_linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.scale = alpha / r if r > 0 else 1.0
        if r > 0:
            self.lora_A = nn.Parameter(torch.zeros(r, self.in_features))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, r))

    def forward(self, x):
        y = self.base(x)
        if self.r > 0:
            y = y + self.scale * ((x @ self.lora_A.t()) @ self.lora_B.t())
        return y


class ClassifierForExport(nn.Module):
    """
    Takes [B, T, 1, 192, 128] spectrograms + [B] lengths →
    runs HeAR backbone → attention pool → classifier head → logits [B, 2].

    This is the full model minus the audio preprocessing.
    """

    def __init__(self, full_model):
        super().__init__()
        self.hear = full_model.hear
        self.gate = full_model.gate
        self.classifier = full_model.classifier

    def forward(self, spectrogram_seq, lengths):
        B, T, C, H, W = spectrogram_seq.shape
        x = spectrogram_seq.view(B * T, C, H, W)
        outputs = self.hear(x, return_dict=True)
        emb = outputs.pooler_output
        emb_seq = emb.view(B, T, -1)
        pooled, _ = self.gate(emb_seq, lengths)
        logits = self.classifier(pooled)
        return logits


# ---------------------------------------------------------------------------
# 3.  Main export logic
# ---------------------------------------------------------------------------

def export(checkpoint_path: str, output_dir: str, num_classes: int = 2):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")

    # --- Load full model ------------------------------------------------
    print("Loading full model …")
    # We need to import the original model class so the checkpoint loads.
    # Add the directory containing the training script to sys.path if needed.
    from transformers import AutoModel

    # Build model shell
    class _FullModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.hear = AutoModel.from_pretrained("google/hear-pytorch", trust_remote_code=True)
            # Freeze then apply LoRA matching training config
            for p in self.hear.parameters():
                p.requires_grad = False
            self.feature_dim = 512
            self.gate = GatedAttentionPool(dim=512, attn_hidden=512, dropout=0.0)
            self.classifier = nn.Sequential(
                nn.Linear(512, 256), nn.GELU(), nn.Linear(256, num_classes)
            )

        def forward(self, x, lengths):
            pass  # unused

    full_model = _FullModel()

    # Apply LoRA to match the checkpoint structure
    layers = full_model.hear.encoder.layer
    start = max(0, len(layers) - 6)  # lora_last_n_blocks=6
    for i in range(start, len(layers)):
        attn = layers[i].attention.attention
        attn.query = LoRALinear(attn.query, r=16, alpha=16)
        attn.value = LoRALinear(attn.value, r=16, alpha=16)

    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path} …")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
    full_model.load_state_dict(state_dict, strict=False)
    full_model.eval()

    # --- Export classifier ONNX -----------------------------------------
    print("Exporting classifier.onnx …")
    classifier_model = ClassifierForExport(full_model).eval()

    # Dummy inputs: batch=1, T=6 chunks (12s / 2s), 1 channel, 192×128
    dummy_spec = torch.randn(1, 6, 1, 192, 128)
    dummy_lengths = torch.tensor([6], dtype=torch.long)

    classifier_onnx_path = os.path.join(output_dir, "classifier.onnx")
    torch.onnx.export(
        classifier_model,
        (dummy_spec, dummy_lengths),
        classifier_onnx_path,
        input_names=["spectrograms", "lengths"],
        output_names=["logits"],
        dynamic_axes={
            "spectrograms": {0: "batch", 1: "num_chunks"},
            "lengths": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17,
    )


    onnx.save_model(
        m,
        classifier_onnx_path
    )
    
    print(f"  → Saved single-file {classifier_onnx_path}")


    # --- Export preprocessing ONNX --------------------------------------
    print("Exporting preprocessing.onnx …")
    preprocessor = AudioPreprocessor(max_duration=12.0).eval()

    dummy_audio = torch.randn(1, 16000 * 12)  # 12 s
    preproc_onnx_path = os.path.join(output_dir, "preprocessing.onnx")
    
    # Note: The EMA loop makes this hard to trace perfectly.
    # For mobile, we recommend reimplementing preprocessing natively in Dart
    # and only shipping the classifier ONNX. See the Flutter app for details.
    try:
        # Try tracing
        traced = torch.jit.trace(preprocessor, dummy_audio)
        torch.onnx.export(
            traced,
            dummy_audio,
            preproc_onnx_path,
            input_names=["waveform"],
            output_names=["spectrograms"],
            dynamic_axes={
                "waveform": {0: "batch", 1: "samples"},
                "spectrograms": {0: "batch", 1: "num_chunks"},
            },
            opset_version=17,
        )
        print(f"  → Saved {preproc_onnx_path}")
    except Exception as e:
        print(f"  ⚠ Could not export preprocessing to ONNX: {e}")
        print("  → Preprocessing will be done natively in Dart (recommended anyway)")

    # --- Save config / thresholds ---------------------------------------
    config = {
        "num_classes": num_classes,
        "class_names": ["normal", "abnormal"],
        "sample_rate": 16000,
        "chunk_duration_s": 2.0,
        "max_duration_s": 12.0,
        "spectrogram_shape": [1, 192, 128],
    }

    # Try to extract thresholds from checkpoint
    if "thresholds" in ckpt:
        config["thresholds"] = ckpt["thresholds"].tolist() if hasattr(ckpt["thresholds"], "tolist") else list(ckpt["thresholds"])
    elif "best_thresholds" in ckpt:
        config["thresholds"] = ckpt["best_thresholds"].tolist() if hasattr(ckpt["best_thresholds"], "tolist") else list(ckpt["best_thresholds"])
    else:
        config["thresholds"] = [0.5, 0.5]
        print("  ⚠ No thresholds found in checkpoint, using default [0.5, 0.5]")

    config_path = os.path.join(output_dir, "model_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"  → Saved {config_path}")

    print("\n✅ Export complete!")
    print(f"   Copy the contents of {output_dir}/ into your Flutter app's assets/models/ folder.")


if __name__ == "__main__":
    !pip install onnxscript
    import onnx
    from onnx import external_data_helper
    export("/content/drive/MyDrive/SPRSound/SPRSound-main/checkpoints/best_model.pth", "/content/drive/MyDrive/SPRSound/SPRSound-main/checkpoints", 2)