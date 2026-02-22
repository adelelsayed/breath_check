# BreatheCheck - Pediatric Respiratory Sound Classifier

A Flutter mobile app that uses your HeAR-based deep learning model to classify
pediatric breath sounds as **Normal** or **Abnormal**, entirely on-device.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Flutter App                         │
│                                                         │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────┐  │
│  │ Recorder  │──▶│ Preprocessor │──▶│ ONNX Runtime   │  │
│  │ (16kHz    │   │ (Dart)       │   │ classifier.onnx│  │
│  │  mono WAV)│   │              │   │                │  │
│  └──────────┘   │ • 2s chunks  │   │ HeAR backbone  │  │
│                 │ • mel-PCEN   │   │ + GatedAttnPool │  │
│                 │ • resize     │   │ + classifier    │  │
│                 │   192×128    │   │                │  │
│                 └──────────────┘   └───────┬────────┘  │
│                                            │            │
│                                      ┌─────▼─────┐     │
│                                      │  Softmax   │     │
│                                      │ +threshold │     │
│                                      └─────┬─────┘     │
│                                            │            │
│                                   Normal / Abnormal     │
└─────────────────────────────────────────────────────────┘
```

## Setup Instructions

### Step 1: Export your PyTorch model to ONNX

```bash
# Install dependencies
pip install torch torchaudio transformers onnx onnxruntime

# Run the export script
python export_to_onnx.py \
    --checkpoint /path/to/best_model.pth \
    --output_dir ./onnx_models \
    --num_classes 2
```

This produces:
- `onnx_models/classifier.onnx` — the main model
- `onnx_models/model_config.json` — class names & thresholds

### Step 2: Copy ONNX files into the Flutter project

```bash
mkdir -p assets/models
cp onnx_models/classifier.onnx assets/models/
cp onnx_models/model_config.json assets/models/
```

### Step 3: Configure platform permissions

**Android** — `android/app/src/main/AndroidManifest.xml`:
```xml
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
    <uses-permission android:name="android.permission.RECORD_AUDIO"/>
    <!-- ... existing content ... -->
</manifest>
```

Also set minSdkVersion in `android/app/build.gradle`:
```gradle
android {
    defaultConfig {
        minSdkVersion 24  // Required for ONNX Runtime
    }
}
```

**iOS** — `ios/Runner/Info.plist`:
```xml
<key>NSMicrophoneUsageDescription</key>
<string>BreatheCheck needs microphone access to record breath sounds for analysis.</string>
```

### Step 4: Build and run

```bash
flutter pub get
flutter run
```

## Project Structure

```
lib/
├── main.dart                          # App entry point
├── screens/
│   └── home_screen.dart               # Main UI (record, results, animations)
└── services/
    ├── audio_preprocessor.dart         # HeAR mel-PCEN pipeline in pure Dart
    ├── model_service.dart              # ONNX Runtime inference
    └── recorder_service.dart           # Microphone recording → PCM

export_to_onnx.py                      # PyTorch .pth → ONNX conversion
assets/models/
├── classifier.onnx                    # Exported model (you generate this)
└── model_config.json                  # Class names, thresholds
```

## How It Works

1. **Recording**: Captures up to 12 seconds of 16kHz mono audio via the phone mic
2. **Preprocessing** (in Dart, no server):
   - Splits audio into 2-second non-overlapping chunks
   - For each chunk: normalizes → STFT (400-sample Hann window, 160 step) → mel filterbank (128 bins) → PCEN
   - Bilinear resize each spectrogram to [192, 128]
3. **Inference** (ONNX Runtime on-device):
   - Feeds [num_chunks, 1, 192, 128] spectrograms into the HeAR ViT backbone
   - Gated attention pool aggregates chunk embeddings
   - Classifier head outputs 2 logits → softmax → threshold-based decision
4. **Result**: Screen turns green (normal) or red (abnormal) with confidence scores

## Model Details

- **Backbone**: Google HeAR (Health Acoustic Representations) — ViT with LoRA fine-tuning
- **Head**: GatedAttentionPool (512-dim) → Linear(512→256) → GELU → Linear(256→2)
- **Training data**: SPRSound dataset (BioCAS 2022-2025)
- **Classes**: Normal (0), Abnormal (1)
- **Input**: Variable-length audio chunked into 2s segments at 16kHz

## Important Notes

- **This is a screening tool, NOT a diagnostic device.** Always consult a healthcare professional.
- The model runs entirely on-device — no data is sent to any server.
- First inference may be slower as the model loads; subsequent calls are faster.
- For best results, record in a quiet environment with the phone microphone close to the chest.
- The ONNX model is ~350MB (HeAR ViT backbone). Consider quantization for smaller devices.

## Optimization Tips

To reduce the model size for mobile:
```python
# After exporting to ONNX, quantize:
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "onnx_models/classifier.onnx",
    "onnx_models/classifier_quantized.onnx",
    weight_type=QuantType.QUInt8
)
```
This can reduce the model to ~90MB with minimal accuracy loss.
