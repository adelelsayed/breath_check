import 'dart:async';

import 'package:flutter/material.dart';
import 'package:provider/provider.dart';

import '../model_service.dart';
import '../recorder_service.dart';

/// App states for the home screen.
enum AppState {
  idle, //        Ready to record
  recording, //   Currently recording
  processing, //  Running inference
  resultNormal,
  resultAbnormal,
  error,
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> with TickerProviderStateMixin {
  final RecorderService _recorder = RecorderService();
  AppState _state = AppState.idle;
  String _errorMessage = '';
  ClassificationResult? _result;
  bool _permissionGranted = false;

  // Animations
  late AnimationController _pulseController;
  late AnimationController _resultController;
  late AnimationController _bgController;
  late Animation<double> _pulseAnimation;
  late Animation<double> _resultFadeAnimation;

  @override
  void initState() {
    super.initState();

    _pulseController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1200),
    );
    _pulseAnimation = Tween<double>(begin: 1.0, end: 1.15).animate(
      CurvedAnimation(parent: _pulseController, curve: Curves.easeInOut),
    );

    _resultController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 800),
    );
    _resultFadeAnimation = Tween<double>(begin: 0.0, end: 1.0).animate(
      CurvedAnimation(parent: _resultController, curve: Curves.easeOut),
    );

    _bgController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 600),
    );

    _recorder.onTick = () {
      if (mounted) setState(() {});
    };
    _recorder.onAutoStop = () => _stopRecording();

    _requestPermission();
  }

  Future<void> _requestPermission() async {
    final granted = await _recorder.requestPermission();
    if (mounted) setState(() => _permissionGranted = granted);
  }

  @override
  void dispose() {
    _pulseController.dispose();
    _resultController.dispose();
    _bgController.dispose();
    _recorder.dispose();
    super.dispose();
  }

  // ──────────────────────────────────────────────────────────────────────
  //  Recording flow
  // ──────────────────────────────────────────────────────────────────────

  Future<void> _startRecording() async {
    if (!_permissionGranted) {
      await _requestPermission();
      if (!_permissionGranted) {
        if (!mounted) return;
        setState(() {
          _state = AppState.error;
          _errorMessage = 'Microphone permission is required.';
        });
        return;
      }
    }

    if (!mounted) return;
    setState(() {
      _state = AppState.recording;
      _result = null;
    });

    _pulseController.repeat(reverse: true);
    _resultController.reset();

    try {
      await _recorder.startRecording();
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _state = AppState.error;
        _errorMessage = 'Failed to start recording: $e';
      });
      _pulseController.stop();
    }
  }

  Future<void> _stopRecording() async {
    // Hard guard: if we're already processing, ignore duplicate stop calls.
    // This prevents the race between auto-stop timer and manual tap in release.
    if (_state != AppState.recording) return;

    _pulseController.stop();
    _pulseController.reset();
    await _onRecordingComplete();
  }

  Future<void> _onRecordingComplete() async {
    // ── Guard: prevent double-entry (manual stop + auto-stop race) ────────
    // In release mode the timer and the tap handler can both arrive before
    // the first setState() is visible to the other, so check _state first.
    if (_state == AppState.processing) {
      return;
    }

    if (!mounted) return;
    setState(() => _state = AppState.processing);

    // ── Capture context-dependent objects BEFORE any await ────────────────
    // After an await the widget may be unmounted. Reading Provider context
    // before the first async gap is the safe pattern for release builds.
    final modelService = context.read<ModelService>();

    try {
      final pcmData = await _recorder.stopRecording();

      if (!mounted) return;

      if (pcmData == null || pcmData.isEmpty) {
        setState(() {
          _state = AppState.error;
          _errorMessage = 'No audio data captured.';
        });
        return;
      }

      if (!modelService.isLoaded) {
        setState(() {
          _state = AppState.error;
          _errorMessage = 'Model is still loading. Please wait.';
        });
        return;
      }

      final result = await modelService.classify(pcmData);

      if (!mounted) return;

      setState(() {
        _result = result;
        _state = result.isNormal ? AppState.resultNormal : AppState.resultAbnormal;
      });

      _resultController.forward();
      _bgController.forward();
    } catch (e) {
      if (!mounted) return;
      setState(() {
        _state = AppState.error;
        _errorMessage = 'Analysis failed: $e';
      });
    }
  }

  void _reset() {
    _bgController.reverse();
    Future.delayed(const Duration(milliseconds: 300), () {
      if (mounted) {
        setState(() {
          _state = AppState.idle;
          _result = null;
          _errorMessage = '';
        });
      }
    });
  }

  // ──────────────────────────────────────────────────────────────────────
  //  Build
  // ──────────────────────────────────────────────────────────────────────

  @override
  Widget build(BuildContext context) {
    final modelService = context.watch<ModelService>();

    return Scaffold(
      body: AnimatedBuilder(
        animation: _bgController,
        builder: (context, child) {
          return Container(
            decoration: BoxDecoration(
              gradient: _buildBackgroundGradient(),
            ),
            child: SafeArea(
              child: Column(
                children: [
                  _buildHeader(modelService),
                  Expanded(child: _buildBody(modelService)),
                  _buildFooter(),
                ],
              ),
            ),
          );
        },
      ),
    );
  }

  LinearGradient _buildBackgroundGradient() {
    final t = _bgController.value;
    Color top, bottom;

    switch (_state) {
      case AppState.resultNormal:
        top = Color.lerp(const Color(0xFF0D1B2A), const Color(0xFF0A2E1A), t)!;
        bottom = Color.lerp(const Color(0xFF1B2838), const Color(0xFF0F4A2A), t)!;
      case AppState.resultAbnormal:
        top = Color.lerp(const Color(0xFF0D1B2A), const Color(0xFF3A0A0A), t)!;
        bottom = Color.lerp(const Color(0xFF1B2838), const Color(0xFF4A1010), t)!;
      default:
        top = const Color(0xFF0D1B2A);
        bottom = const Color(0xFF1B2838);
    }

    return LinearGradient(
      begin: Alignment.topCenter,
      end: Alignment.bottomCenter,
      colors: [top, bottom],
    );
  }

  Widget _buildHeader(ModelService modelService) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
      child: Row(
        children: [
          Container(
            padding: const EdgeInsets.all(8),
            decoration: BoxDecoration(
              color: Colors.white.withValues(alpha: 0.08),
              borderRadius: BorderRadius.circular(12),
            ),
            child: Icon(
              Icons.air,
              color: Colors.tealAccent.shade200,
              size: 24,
            ),
          ),
          const SizedBox(width: 12),
          Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              const Text(
                'BreatheCheck',
                style: TextStyle(
                  fontSize: 20,
                  fontWeight: FontWeight.w700,
                  color: Colors.white,
                  letterSpacing: -0.5,
                ),
              ),
              Text(
                modelService.isLoaded
                    ? 'AI Model Ready'
                    : modelService.isLoading
                        ? 'Loading model...'
                        : 'Model unavailable',
                style: TextStyle(
                  fontSize: 12,
                  color: modelService.isLoaded
                      ? Colors.tealAccent.shade200
                      : Colors.white.withValues(alpha: 0.4),
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildBody(ModelService modelService) {
    return switch (_state) {
      AppState.idle => _buildIdleView(modelService),
      AppState.recording => _buildRecordingView(),
      AppState.processing => _buildProcessingView(),
      AppState.resultNormal || AppState.resultAbnormal => _buildResultView(),
      AppState.error => _buildErrorView(),
    };
  }

  // ──────────────────────────────────────────────────────────────────────
  //  IDLE view
  // ──────────────────────────────────────────────────────────────────────

  Widget _buildIdleView(ModelService modelService) {
    final ready = modelService.isLoaded;
    return Center(
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Container(
            width: 180,
            height: 180,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: Colors.tealAccent.withValues(alpha: 0.08),
              border: Border.all(
                color: Colors.tealAccent.withValues(alpha: ready ? 0.4 : 0.15),
                width: 2,
              ),
              boxShadow: ready
                  ? [
                      BoxShadow(
                        color: Colors.tealAccent.withValues(alpha: 0.15),
                        blurRadius: 40,
                        spreadRadius: 10,
                      ),
                    ]
                  : null,
            ),
            child: Icon(
              Icons.mic_rounded,
              size: 72,
              color: ready
                  ? Colors.tealAccent.shade200
                  : Colors.white.withValues(alpha: 0.2),
            ),
          ),
          const SizedBox(height: 40),
          Text(
            ready ? 'Ready to Analyse' : 'Preparing…',
            style: const TextStyle(
              fontSize: 24,
              fontWeight: FontWeight.w700,
              color: Colors.white,
              letterSpacing: -0.5,
            ),
          ),
          const SizedBox(height: 12),
          Text(
            ready
                ? 'Place your phone near your chest\nand tap the button to begin.'
                : 'Loading AI model, please wait…',
            textAlign: TextAlign.center,
            style: TextStyle(
              fontSize: 15,
              color: Colors.white.withValues(alpha: 0.5),
              height: 1.5,
            ),
          ),
          const SizedBox(height: 48),
          GestureDetector(
            onTap: ready ? _startRecording : null,
            child: Container(
              width: 80,
              height: 80,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: ready
                    ? Colors.tealAccent.withValues(alpha: 0.15)
                    : Colors.white.withValues(alpha: 0.05),
                border: Border.all(
                  color: ready
                      ? Colors.tealAccent.withValues(alpha: 0.6)
                      : Colors.white.withValues(alpha: 0.1),
                  width: 2,
                ),
              ),
              child: Icon(
                Icons.play_arrow_rounded,
                size: 40,
                color: ready
                    ? Colors.tealAccent.shade200
                    : Colors.white.withValues(alpha: 0.2),
              ),
            ),
          ),
        ],
      ),
    );
  }

  // ──────────────────────────────────────────────────────────────────────
  //  RECORDING view
  // ──────────────────────────────────────────────────────────────────────

  Widget _buildRecordingView() {
    final remaining = _recorder.maxDuration - _recorder.elapsedSeconds;
    return Center(
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Text(
            '${remaining}s',
            style: const TextStyle(
              fontSize: 64,
              fontWeight: FontWeight.w200,
              color: Colors.white,
              letterSpacing: -2,
            ),
          ),
          const SizedBox(height: 8),
          Text(
            'Recording…',
            style: TextStyle(
              fontSize: 16,
              color: Colors.white.withValues(alpha: 0.6),
            ),
          ),
          const SizedBox(height: 48),
          AnimatedBuilder(
            animation: _pulseAnimation,
            builder: (_, __) {
              return Transform.scale(
                scale: _pulseAnimation.value,
                child: GestureDetector(
                  onTap: _stopRecording,
                  child: Container(
                    width: 100,
                    height: 100,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: Colors.red.withValues(alpha: 0.85),
                      boxShadow: [
                        BoxShadow(
                          color: Colors.red.withValues(alpha: 0.4),
                          blurRadius: 30,
                          spreadRadius: 8,
                        ),
                      ],
                    ),
                    child: const Icon(
                      Icons.stop_rounded,
                      size: 48,
                      color: Colors.white,
                    ),
                  ),
                ),
              );
            },
          ),
          const SizedBox(height: 16),
          Text(
            'Tap to stop early',
            style: TextStyle(
              fontSize: 14,
              color: Colors.white.withValues(alpha: 0.5),
            ),
          ),
        ],
      ),
    );
  }

  // ──────────────────────────────────────────────────────────────────────
  //  PROCESSING view
  // ──────────────────────────────────────────────────────────────────────

  Widget _buildProcessingView() {
    return Center(
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          SizedBox(
            width: 80,
            height: 80,
            child: CircularProgressIndicator(
              strokeWidth: 3,
              color: Colors.tealAccent.shade200,
            ),
          ),
          const SizedBox(height: 32),
          const Text(
            'Analyzing breath sounds…',
            style: TextStyle(
              fontSize: 18,
              color: Colors.white,
              fontWeight: FontWeight.w500,
            ),
          ),
          const SizedBox(height: 8),
          Text(
            'Running AI model on device',
            style: TextStyle(
              fontSize: 14,
              color: Colors.white.withValues(alpha: 0.5),
            ),
          ),
        ],
      ),
    );
  }

  // ──────────────────────────────────────────────────────────────────────
  //  RESULT view
  // ──────────────────────────────────────────────────────────────────────

  Widget _buildResultView() {
    final isNormal = _state == AppState.resultNormal;
    final color = isNormal ? Colors.green : Colors.red;
    final icon = isNormal ? Icons.check_circle_rounded : Icons.warning_rounded;
    final label = isNormal ? 'Normal' : 'Abnormal';
    final subtitle = isNormal
        ? 'Breath sounds appear normal.'
        : 'Abnormal sounds detected.\nPlease consult a healthcare professional.';

    return FadeTransition(
      opacity: _resultFadeAnimation,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 32),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Container(
              width: 140,
              height: 140,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: color.withValues(alpha: 0.15),
                border: Border.all(color: color.withValues(alpha: 0.4), width: 3),
                boxShadow: [
                  BoxShadow(
                    color: color.withValues(alpha: 0.3),
                    blurRadius: 40,
                    spreadRadius: 10,
                  ),
                ],
              ),
              child: Icon(icon, size: 72, color: color.shade300),
            ),
            const SizedBox(height: 32),
            Text(
              label,
              style: TextStyle(
                fontSize: 36,
                fontWeight: FontWeight.w700,
                color: color.shade200,
                letterSpacing: -1,
              ),
            ),
            const SizedBox(height: 12),
            Text(
              subtitle,
              textAlign: TextAlign.center,
              style: TextStyle(
                fontSize: 16,
                color: Colors.white.withValues(alpha: 0.7),
                height: 1.5,
              ),
            ),
            if (_result != null) ...[
              const SizedBox(height: 24),
              Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: Colors.white.withValues(alpha: 0.06),
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: Colors.white.withValues(alpha: 0.08)),
                ),
                child: Column(
                  children: [
                    _buildConfidenceRow('Normal', _result!.probabilities[0], Colors.green),
                    const SizedBox(height: 12),
                    _buildConfidenceRow('Abnormal', _result!.probabilities[1], Colors.red),
                  ],
                ),
              ),
            ],
            const SizedBox(height: 40),
            FilledButton.icon(
              onPressed: _reset,
              icon: const Icon(Icons.refresh_rounded),
              label: const Text('Record Again'),
              style: FilledButton.styleFrom(
                backgroundColor: Colors.white.withValues(alpha: 0.12),
                foregroundColor: Colors.white,
                padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 16),
                textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
                shape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(16),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildConfidenceRow(String label, double probability, MaterialColor color) {
    return Row(
      children: [
        SizedBox(
          width: 80,
          child: Text(
            label,
            style: TextStyle(
              fontSize: 13,
              color: Colors.white.withValues(alpha: 0.7),
              fontWeight: FontWeight.w500,
            ),
          ),
        ),
        Expanded(
          child: ClipRRect(
            borderRadius: BorderRadius.circular(4),
            child: LinearProgressIndicator(
              value: probability.clamp(0.0, 1.0),
              backgroundColor: Colors.white.withValues(alpha: 0.08),
              color: color.shade300,
              minHeight: 8,
            ),
          ),
        ),
        const SizedBox(width: 12),
        SizedBox(
          width: 48,
          child: Text(
            '${(probability * 100).toStringAsFixed(1)}%',
            textAlign: TextAlign.right,
            style: TextStyle(
              fontSize: 13,
              color: color.shade200,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
      ],
    );
  }

  // ──────────────────────────────────────────────────────────────────────
  //  ERROR view
  // ──────────────────────────────────────────────────────────────────────

  Widget _buildErrorView() {
    return Center(
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 32),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Icon(Icons.error_outline_rounded, size: 64, color: Colors.amber.shade300),
            const SizedBox(height: 24),
            Text(
              _errorMessage,
              textAlign: TextAlign.center,
              style: TextStyle(
                fontSize: 16,
                color: Colors.white.withValues(alpha: 0.7),
                height: 1.5,
              ),
            ),
            const SizedBox(height: 32),
            FilledButton.icon(
              onPressed: _reset,
              icon: const Icon(Icons.arrow_back_rounded),
              label: const Text('Try Again'),
              style: FilledButton.styleFrom(
                backgroundColor: Colors.white.withValues(alpha: 0.12),
                foregroundColor: Colors.white,
                padding: const EdgeInsets.symmetric(horizontal: 32, vertical: 16),
              ),
            ),
          ],
        ),
      ),
    );
  }

  // ──────────────────────────────────────────────────────────────────────
  //  Footer
  // ──────────────────────────────────────────────────────────────────────

  Widget _buildFooter() {
    return Padding(
      padding: const EdgeInsets.all(16),
      child: Text(
        'For screening purposes only. Not a medical diagnosis.\nConsult a healthcare professional for clinical decisions.',
        textAlign: TextAlign.center,
        style: TextStyle(
          fontSize: 11,
          color: Colors.white.withValues(alpha: 0.3),
          height: 1.4,
        ),
      ),
    );
  }
}