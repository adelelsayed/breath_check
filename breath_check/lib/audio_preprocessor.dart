import 'dart:math';
import 'dart:typed_data';

/// Implements the HeAR audio preprocessing pipeline in pure Dart:
///   raw 16kHz mono PCM → 2s chunks → mel-PCEN spectrogram [1, 192, 128]
///
/// This avoids needing a second ONNX model for preprocessing.
class AudioPreprocessor {
  static const int sampleRate = 16000;
  static const int chunkSamples = 32000; // 2s
  static const int frameLength = 400; // 16 * 25
  static const int frameStep = 160;
  static const int numMelBins = 128;
  static const int targetH = 192;
  static const int targetW = 128;

  late final Float32List _melMatrix;
  late final Float32List _hannWindow;
  late final int _fftLength;
  late final int _numSpecBins;

  AudioPreprocessor() {
    _fftLength = _enclosingPowerOfTwo(frameLength);
    _numSpecBins = _fftLength ~/ 2 + 1;
    _hannWindow = _buildHannWindow(frameLength);
    _melMatrix = _buildMelMatrix(_numSpecBins, sampleRate, 80.0, 7600.0, numMelBins);
  }

  /// Process a complete audio buffer (up to 12s at 16kHz) into spectrograms.
  ///
  /// Returns a [Float32List] of shape [numChunks, 1, 192, 128] flattened.
  /// Also returns the number of chunks.
  ({Float32List spectrograms, int numChunks}) process(Float32List audio) {
    final int maxSamples = sampleRate * 12;
    if (audio.length > maxSamples) {
      audio = Float32List.sublistView(audio, 0, maxSamples);
    }

    final int totalSamples = audio.length;
    final int numChunks = max(1, (totalSamples + chunkSamples - 1) ~/ chunkSamples);

    // Each spectrogram: 1 * 192 * 128 = 24576 floats
    const int specSize = 1 * targetH * targetW;
    final result = Float32List(numChunks * specSize);

    for (int c = 0; c < numChunks; c++) {
      final int start = c * chunkSamples;
      final int end = min(start + chunkSamples, totalSamples);

      // Get chunk (zero-padded to 32000)
      final chunk = Float32List(chunkSamples);
      for (int i = 0; i < end - start; i++) {
        chunk[i] = audio[start + i];
      }

      // Compute mel-PCEN spectrogram
      final spec = _melPcen(chunk); // [T_frames, 128]
      final int numFrames = spec.length ~/ numMelBins;

      // Bilinear resize to [192, 128]
      final resized = _bilinearResize(spec, numFrames, numMelBins, targetH, targetW);

      // Copy into result (channel dim = 1, so just copy directly)
      final int offset = c * specSize;
      for (int i = 0; i < specSize; i++) {
        result[offset + i] = resized[i];
      }
    }

    return (spectrograms: result, numChunks: numChunks);
  }

  // ──────────────────────────────────────────────────────────────────────
  //  Mel-PCEN pipeline
  // ──────────────────────────────────────────────────────────────────────

  Float32List _melPcen(Float32List x) {
    // Normalize to [-1, 1]
    double minVal = double.infinity, maxVal = double.negativeInfinity;
    for (final v in x) {
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
    final range = maxVal - minVal;
    final normalized = Float32List(x.length);
    for (int i = 0; i < x.length; i++) {
      normalized[i] = ((x[i] - minVal) / (range + 1e-8)) * 2 - 1;
    }

    // STFT
    final stftResult = _computeStft(normalized);
    final int numFrames = stftResult.length ~/ _numSpecBins;

    // Power spectrogram
    final power = Float32List(numFrames * _numSpecBins);
    for (int i = 0; i < power.length; i++) {
      power[i] = stftResult[i]; // already squared magnitude
    }

    // Mel transform: [numFrames, numSpecBins] × [numSpecBins, numMelBins]
    final mel = Float32List(numFrames * numMelBins);
    for (int t = 0; t < numFrames; t++) {
      for (int m = 0; m < numMelBins; m++) {
        double sum = 0;
        for (int s = 0; s < _numSpecBins; s++) {
          sum += power[t * _numSpecBins + s] * _melMatrix[s * numMelBins + m];
        }
        mel[t * numMelBins + m] = sum;
      }
    }

    // PCEN
    return _pcen(mel, numFrames, numMelBins);
  }

  /// Compute STFT → power spectrogram (squared magnitude).
  /// Returns flattened [numFrames, numSpecBins].
  Float32List _computeStft(Float32List x) {
    // Pad
    final int nFrames = x.isEmpty ? 0 : ((x.length - 1) ~/ frameStep + 1);
    final int paddedLength = nFrames > 0
        ? max(0, (nFrames - 1) * frameStep + frameLength)
        : frameLength;
    final padded = Float32List(paddedLength);
    for (int i = 0; i < min(x.length, paddedLength); i++) {
      padded[i] = x[i];
    }

    // Frame and window
    final int actualFrames = max(0, (paddedLength - frameLength) ~/ frameStep + 1);
    final result = Float32List(actualFrames * _numSpecBins);

    for (int f = 0; f < actualFrames; f++) {
      final int start = f * frameStep;

      // Apply window and prepare for FFT
      final frame = Float32List(_fftLength);
      for (int i = 0; i < frameLength; i++) {
        frame[i] = padded[start + i] * _hannWindow[i];
      }

      // Real FFT → power spectrum
      final power = _rfftPower(frame);
      for (int i = 0; i < _numSpecBins; i++) {
        result[f * _numSpecBins + i] = power[i];
      }
    }

    return result;
  }

  /// PCEN: Per-Channel Energy Normalization
  Float32List _pcen(Float32List mel, int T, int C,
      {double alpha = 0.8, double smoothCoef = 0.04,
       double delta = 2.0, double root = 2.0, double floor = 1e-8}) {
    // EMA
    final ema = Float32List(T * C);
    // Init state = first frame
    for (int c = 0; c < C; c++) {
      ema[c] = mel[c];
    }
    for (int t = 1; t < T; t++) {
      for (int c = 0; c < C; c++) {
        ema[t * C + c] = smoothCoef * mel[t * C + c] +
            (1 - smoothCoef) * ema[(t - 1) * C + c];
      }
    }

    // PCEN formula
    final oneOverRoot = 1.0 / root;
    final deltaPow = pow(delta, oneOverRoot);
    final result = Float32List(T * C);
    for (int i = 0; i < T * C; i++) {
      final smoothed = pow(floor + ema[i], alpha);
      result[i] = (pow(mel[i] / smoothed + delta, oneOverRoot) - deltaPow).toDouble();
    }
    return result;
  }

  // ──────────────────────────────────────────────────────────────────────
  //  FFT (Cooley-Tukey radix-2 DIT)
  // ──────────────────────────────────────────────────────────────────────

  /// Returns squared magnitude of rfft: [N/2 + 1] values
  Float32List _rfftPower(Float32List x) {
    final int n = x.length;
    // Full complex FFT
    final realPart = Float64List(n);
    final imagPart = Float64List(n);
    for (int i = 0; i < n; i++) {
      realPart[i] = x[i];
    }
    _fft(realPart, imagPart, n);

    // Power spectrum (first N/2+1 bins)
    final int bins = n ~/ 2 + 1;
    final power = Float32List(bins);
    for (int i = 0; i < bins; i++) {
      power[i] = (realPart[i] * realPart[i] + imagPart[i] * imagPart[i]).toDouble();
    }
    return power;
  }

  void _fft(Float64List real, Float64List imag, int n) {
    if (n <= 1) return;

    // Bit-reversal permutation
    int j = 0;
    for (int i = 0; i < n; i++) {
      if (i < j) {
        final tr = real[i]; real[i] = real[j]; real[j] = tr;
        final ti = imag[i]; imag[i] = imag[j]; imag[j] = ti;
      }
      int m = n >> 1;
      while (m >= 1 && j >= m) {
        j -= m;
        m >>= 1;
      }
      j += m;
    }

    // Cooley-Tukey
    for (int len = 2; len <= n; len <<= 1) {
      final double angle = -2.0 * pi / len;
      final wR = cos(angle);
      final wI = sin(angle);
      for (int i = 0; i < n; i += len) {
        double curR = 1.0, curI = 0.0;
        for (int k = 0; k < len ~/ 2; k++) {
          final int u = i + k;
          final int v = i + k + len ~/ 2;
          final tR = curR * real[v] - curI * imag[v];
          final tI = curR * imag[v] + curI * real[v];
          real[v] = real[u] - tR;
          imag[v] = imag[u] - tI;
          real[u] = real[u] + tR;
          imag[u] = imag[u] + tI;
          final newR = curR * wR - curI * wI;
          final newI = curR * wI + curI * wR;
          curR = newR;
          curI = newI;
        }
      }
    }
  }

  // ──────────────────────────────────────────────────────────────────────
  //  Bilinear resize
  // ──────────────────────────────────────────────────────────────────────

  Float32List _bilinearResize(Float32List src, int srcH, int srcW, int dstH, int dstW) {
    final dst = Float32List(dstH * dstW);
    for (int y = 0; y < dstH; y++) {
      // TF-compatible coordinate mapping (align_corners=false)
      final srcY = (y + 0.5) * srcH / dstH - 0.5;
      final y0 = max(0, srcY.floor());
      final y1 = min(srcH - 1, y0 + 1);
      final fy = srcY - y0;

      for (int x = 0; x < dstW; x++) {
        final srcX = (x + 0.5) * srcW / dstW - 0.5;
        final x0 = max(0, srcX.floor());
        final x1 = min(srcW - 1, x0 + 1);
        final fx = srcX - x0;

        final v00 = src[y0 * srcW + x0];
        final v01 = src[y0 * srcW + x1];
        final v10 = src[y1 * srcW + x0];
        final v11 = src[y1 * srcW + x1];

        dst[y * dstW + x] =
            (v00 * (1 - fy) * (1 - fx) +
             v01 * (1 - fy) * fx +
             v10 * fy * (1 - fx) +
             v11 * fy * fx).toDouble();
      }
    }
    return dst;
  }

  // ──────────────────────────────────────────────────────────────────────
  //  Utility builders
  // ──────────────────────────────────────────────────────────────────────

  static int _enclosingPowerOfTwo(int value) {
    if (value <= 0) return 1;
    return pow(2, (log(value) / ln2).ceil()).toInt();
  }

  static Float32List _buildHannWindow(int length) {
    final w = Float32List(length);
    for (int i = 0; i < length; i++) {
      w[i] = 0.5 * (1 - cos(2 * pi * i / length));
    }
    return w;
  }

  static double _hertzToMel(double f) => 1127.0 * log(1.0 + f / 700.0);

  static Float32List _buildMelMatrix(
      int numSpecBins, int sr, double lowerHz, double upperHz, int numMelBins) {
    final nyquist = sr / 2.0;
    const bandsToZero = 1;

    // Linear frequencies (skip DC bin)
    final linFreqs = List<double>.generate(
        numSpecBins, (i) => i * nyquist / (numSpecBins - 1));
    final specMel = linFreqs.sublist(bandsToZero).map(_hertzToMel).toList();

    // Mel band edges
    final lowerMel = _hertzToMel(lowerHz);
    final upperMel = _hertzToMel(upperHz);
    final edges = List<double>.generate(
        numMelBins + 2, (i) => lowerMel + i * (upperMel - lowerMel) / (numMelBins + 1));

    // Build matrix: [numSpecBins, numMelBins]
    final matrix = Float32List(numSpecBins * numMelBins);
    final numActiveBins = numSpecBins - bandsToZero;

    for (int s = 0; s < numActiveBins; s++) {
      final mel = specMel[s];
      for (int m = 0; m < numMelBins; m++) {
        final lower = edges[m];
        final center = edges[m + 1];
        final upper = edges[m + 2];

        double lowerSlope = (mel - lower) / (center - lower + 1e-10);
        double upperSlope = (upper - mel) / (upper - center + 1e-10);
        double val = max(0.0, min(lowerSlope, upperSlope));

        // Offset by bandsToZero in the output
        matrix[(s + bandsToZero) * numMelBins + m] = val;
      }
    }

    return matrix;
  }
}
