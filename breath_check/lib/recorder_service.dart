import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';

/// Handles audio recording and conversion to 16kHz mono PCM Float32.
class RecorderService {
  final AudioRecorder _recorder = AudioRecorder();
  Timer? _timer;
  String? _currentPath;

  bool _isRecording = false;
  bool _isStopping = false;
  bool _stopCalled = false; // Guard against double-stop in release mode
  int _elapsedSeconds = 0;
  static const int maxDurationSeconds = 12;

  bool get isRecording => _isRecording;
  int get elapsedSeconds => _elapsedSeconds;
  int get maxDuration => maxDurationSeconds;

  VoidCallback? onTick;
  VoidCallback? onAutoStop;

  /// Check & request microphone permission.
  Future<bool> requestPermission() async {
    return await _recorder.hasPermission();
  }

  /// Start recording audio (WAV, 16kHz, mono).
  Future<void> startRecording() async {
    // Reset stop guard for new recording session
    _stopCalled = false;

    final tempDir = await getTemporaryDirectory();
    _currentPath =
        '${tempDir.path}/breath_recording_${DateTime.now().millisecondsSinceEpoch}.wav';

    await _recorder.start(
      const RecordConfig(
        encoder: AudioEncoder.wav,
        sampleRate: 16000,
        numChannels: 1,
        bitRate: 256000,
      ),
      path: _currentPath!,
    );

    _isRecording = true;
    _elapsedSeconds = 0;

    // Countdown timer
    _timer = Timer.periodic(const Duration(seconds: 1), (timer) {
    _elapsedSeconds++;
    onTick?.call();

    if (_elapsedSeconds >= maxDurationSeconds) {
      _timer?.cancel();
      _timer = null;
      onAutoStop?.call(); // let UI stop exactly once
    }
  });
  }

  /// Stop recording and return the raw PCM Float32 data.
  /// Returns null if called more than once or if recording never started.
  Future<Float32List?> stopRecording() async {
    // Guard against double-stop (auto-stop timer + manual tap race in release)
    if (_stopCalled || _isStopping) return null;
    _stopCalled = true;
    _isStopping = true;

    _timer?.cancel();
    _timer = null;

    if (!_isRecording) {
      _isStopping = false;
      return null;
    }
    _isRecording = false;

    try {
      final path = await _recorder.stop();
      if (path == null) return null;

      final file = File(path);
      if (!await file.exists()) return null;

      final bytes = await file.readAsBytes();
      return _parseWavToPcm(bytes);
    } catch (e) {
      debugPrint('❌ stopRecording error: $e');
      return null;
    } finally {
      _isStopping = false;
    }
  }

  /// Parse a WAV file (16kHz, mono, 16-bit PCM) to Float32 samples in [-1, 1].
  Float32List? _parseWavToPcm(Uint8List wavBytes) {
    if (wavBytes.length < 44) return null;

    // Find "data" chunk
    int dataOffset = -1;
    int dataSize = 0;

    for (int i = 12; i < wavBytes.length - 8; i++) {
      if (wavBytes[i] == 0x64 && // 'd'
          wavBytes[i + 1] == 0x61 && // 'a'
          wavBytes[i + 2] == 0x74 && // 't'
          wavBytes[i + 3] == 0x61) {
        // 'a'
        dataSize = wavBytes[i + 4] |
            (wavBytes[i + 5] << 8) |
            (wavBytes[i + 6] << 16) |
            (wavBytes[i + 7] << 24);
        dataOffset = i + 8;
        break;
      }
    }

    if (dataOffset < 0) return null;

    // Read bits per sample from header
    final bitsPerSample = wavBytes[34] | (wavBytes[35] << 8);
    final numChannels = wavBytes[22] | (wavBytes[23] << 8);

    final int bytesPerSample = bitsPerSample ~/ 8;
    final int totalSamples = dataSize ~/ (bytesPerSample * numChannels);

    final pcm = Float32List(totalSamples);
    final byteData = ByteData.sublistView(wavBytes);

    for (int i = 0; i < totalSamples; i++) {
      final offset = dataOffset + i * bytesPerSample * numChannels;
      if (offset + bytesPerSample > wavBytes.length) break;

      if (bitsPerSample == 16) {
        final sample = byteData.getInt16(offset, Endian.little);
        pcm[i] = sample / 32768.0;
      } else if (bitsPerSample == 32) {
        pcm[i] = byteData.getFloat32(offset, Endian.little);
      } else {
        // 8-bit unsigned
        pcm[i] = (wavBytes[offset] - 128) / 128.0;
      }
    }

    // Clean up temp file
    File(_currentPath ?? '').delete().catchError((_) {});

    return pcm;
  }

  void dispose() {
    _timer?.cancel();
    _recorder.dispose();
  }
}