import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:path_provider/path_provider.dart';

import 'audio_preprocessor.dart';

class ClassificationResult {
  final String label;
  final double confidence;
  final List<double> probabilities;

  const ClassificationResult({
    required this.label,
    required this.confidence,
    required this.probabilities,
  });

  bool get isNormal => label == 'normal';
}

// ─────────────────────────────────────────────────────────────────────────────
// Top-level isolate entry point — must be a plain function (not a closure or
// method) so that Flutter's compute() can spawn it in a background isolate.
// This keeps the heavy FFT / mel-spectrogram work off the UI thread in release.
// ─────────────────────────────────────────────────────────────────────────────
Map<String, dynamic> _preprocessIsolate(Float32List audio) {
  final pre = AudioPreprocessor();
  final result = pre.process(audio);
  return {
    'spectrograms': result.spectrograms,
    'numChunks': result.numChunks,
  };
}

class ModelService extends ChangeNotifier {
  final OnnxRuntime _ort = OnnxRuntime();

  OrtSession? _session;

  List<double> _thresholds = [0.5, 0.5];
  List<String> _classNames = ['normal', 'abnormal'];

  bool _isLoaded = false;
  bool _isLoading = false;
  String? _error;

  bool get isLoaded => _isLoaded;
  bool get isLoading => _isLoading;
  String? get error => _error;

  ModelService() {
    _init();
  }

  static const _channel = MethodChannel('asset_copier');

  Future<String> _copyAssetToSupport(String assetFileName) async {
    final dir = await getApplicationSupportDirectory();
    final filePath = '${dir.path}/$assetFileName';

    if (await File(filePath).exists()) {
      debugPrint('⚡ $assetFileName already cached at $filePath');
      return filePath;
    }

    debugPrint('📦 Copying $assetFileName via native channel → $filePath');
    try {
      await _channel.invokeMethod('copyAsset', {
        'asset': assetFileName,
        'dest': filePath,
      });
    } catch (e) {
      final f = File(filePath);
      if (await f.exists()) await f.delete();
      rethrow;
    }
    debugPrint(
        '✅ $assetFileName copied (${(await File(filePath).length() / 1024 / 1024).toStringAsFixed(1)} MB)');
    return filePath;
  }

  Future<void> _init() async {
    _isLoading = true;
    notifyListeners();

    try {
      debugPrint('✅ Step 1: loading config');

      final configStr =
          await rootBundle.loadString('assets/model/model_config.json');
      final config = jsonDecode(configStr) as Map<String, dynamic>;
      debugPrint('✅ Step 2: config loaded — $config');

      _classNames =
          List<String>.from(config['class_names'] ?? ['normal', 'abnormal']);
      _thresholds = List<double>.from(
        (config['thresholds'] ?? [0.5, 0.5])
            .map((e) => (e as num).toDouble()),
      );

      debugPrint('✅ Step 3: ensuring model files are on disk');
      final modelPath = await _copyAssetToSupport('classifier.onnx');
      await _copyAssetToSupport('classifier.onnx.data');

      debugPrint('✅ Step 4: creating ORT session from $modelPath');
      _session = await _ort.createSession(modelPath);

      debugPrint('✅ Step 5: session ready — '
          'inputs=${_session!.inputNames} outputs=${_session!.outputNames}');

      _isLoaded = true;
      _error = null;
    } catch (e, st) {
      _error = 'Failed to load model: $e';
      debugPrint('❌ $_error\n$st');
      _isLoaded = false;
    } finally {
      _isLoading = false;
      notifyListeners();
    }
  }

  Future<ClassificationResult> classify(Float32List pcmData) async {
    final session = _session;

    if (!_isLoaded || session == null) {
      throw StateError('Model not loaded');
    }

    try {
      // ── 1) Preprocess in a background isolate ─────────────────────────────
      // compute() serialises Float32List efficiently via TransferableTypedData.
      // IMPORTANT: In release mode, the returned Map may deserialize typed data
      // as List<dynamic> rather than Float32List. We must cast defensively.
      final preprocessed = await compute(_preprocessIsolate, pcmData);

      final rawSpec = preprocessed['spectrograms'];
      final Float32List spectrograms = rawSpec is Float32List
          ? rawSpec
          : Float32List.fromList(
              (rawSpec as List).map((e) => (e as num).toDouble()).toList());
      final int numChunks = preprocessed['numChunks'] as int;

      // ── 2) Build input tensors ────────────────────────────────────────────
      final specShape = [1, numChunks, 1, 192, 128];

      final OrtValue specTensor = await OrtValue.fromList(
        spectrograms,
        specShape,
      );

      // Use Int64List — ONNX models typically define integer inputs as int64.
      // Int32List may cause native layer crashes on certain Android ABIs in
      // release mode where the ONNX runtime expects 8-byte integers.
      final OrtValue lengthsTensor = await OrtValue.fromList(
        Int64List.fromList([numChunks]),
        [1],
      );

      try {
        // ── 3) Run inference ────────────────────────────────────────────────
        final outputs = await session.run({
          'spectrograms': specTensor,
          'lengths': lengthsTensor,
        });

        // ── 4) Read logits ──────────────────────────────────────────────────
        final outName = session.outputNames.isNotEmpty
            ? session.outputNames.first
            : outputs.keys.first;

        final logitsValue = outputs[outName];
        if (logitsValue == null) {
          throw StateError('Missing output: $outName');
        }

        final raw = await logitsValue.asFlattenedList();
        final logits = raw.map((e) => (e as num).toDouble()).toList();

        for (final v in outputs.values) {
          await v.dispose();
        }

        // ── 5) Softmax ──────────────────────────────────────────────────────
        final probs = _softmax(logits);

        // ── 6) Threshold-margin decision ────────────────────────────────────
        final margins = List<double>.generate(
            probs.length, (i) => probs[i] - _thresholds[i]);

        int predIdx = 0;
        double bestMargin = margins[0];
        for (int i = 1; i < margins.length; i++) {
          if (margins[i] > bestMargin) {
            bestMargin = margins[i];
            predIdx = i;
          }
        }

        return ClassificationResult(
          label: _classNames[predIdx],
          confidence: probs[predIdx],
          probabilities: probs,
        );
      } finally {
        await specTensor.dispose();
        await lengthsTensor.dispose();
      }
    } catch (e, st) {
      debugPrint('❌ classify() failed: $e\n$st');
      rethrow;
    }
  }

  List<double> _softmax(List<double> logits) {
    final maxLogit = logits.reduce((a, b) => a > b ? a : b);
    final exps = logits.map((l) => math.exp(l - maxLogit)).toList();
    final sumExp = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / sumExp).toList();
  }

  @override
  void dispose() {
    _session?.close();
    _session = null;
    super.dispose();
  }
}