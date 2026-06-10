import 'dart:async';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;
import 'package:image/image.dart' as img;

late List<CameraDescription> cameras;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  cameras = await availableCameras();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
        debugShowCheckedModeBanner: false,
        theme: ThemeData.dark(useMaterial3: true)
            .copyWith(scaffoldBackgroundColor: Colors.black),
        home: const CameraScreen(),
      );
}

// ── Palette ───────────────────────────────────────────────────────────────────
const Color kNeon  = Color(0xFF00FFB2);
const Color kAlert = Color(0xFFFF3D3D);
const Color kWarn  = Color(0xFFFFB800);
const Color kPanel = Color(0xCC0D1117);
const Color kDim   = Color(0xFF0A0A0A);

// Labels and colors for each of the 4 calibration points
// Order: top-left, top-right, bottom-right, bottom-left
const List<String> kPointLabels = ["TL", "TR", "BR", "BL"];
const List<Color>  kPointColors = [kNeon, kWarn, kAlert, Color(0xFF00BFFF)];

Color speedColor(double? s) {
  if (s == null) return Colors.white38;
  if (s > 80)   return kAlert;
  if (s > 40)   return kWarn;
  return kNeon;
}

class DetectedObject {
  final int id;
  final List<double> bbox;
  final double? speedKmh;
  final double area;

  DetectedObject({required this.id, required this.bbox,
      required this.speedKmh, required this.area});

  factory DetectedObject.fromJson(Map<String, dynamic> j) => DetectedObject(
        id:       (j["id"] as num).toInt(),
        bbox:     (j["bbox"] as List).map((e) => (e as num).toDouble()).toList(),
        speedKmh: j["speed_kmh"] == null ? null : (j["speed_kmh"] as num).toDouble(),
        area:     ((j["area"] ?? 0) as num).toDouble(),
      );
}

class CrossingLog {
  final int id;
  final double peakSpeed;
  final String time;

  CrossingLog({required this.id, required this.peakSpeed, required this.time});

  factory CrossingLog.fromJson(Map<String, dynamic> j) => CrossingLog(
        id:        (j["id"] as num).toInt(),
        peakSpeed: ((j["speed_kmh"] ?? 0) as num).toDouble(),
        time:      (j["time"] ?? "").toString(),
      );
}

// ── Screen ────────────────────────────────────────────────────────────────────
class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});
  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen>
    with TickerProviderStateMixin {
  static const String backendUrl      = "http://127.0.0.1:5000";
  static const int    sendIntervalMs  = 20;
  static const double kMinBoxFraction = 0.002;
  static const double kMinLiveSpeed   = 0.8;

  CameraController? controller;
  bool ready = false, busy = false;
  int  lastSentMs = 0;

  // 4-point calibration state
  bool   calibrating    = false;
  bool   calibrated     = false;
  bool   calibrateBusy  = false;

  // Exactly 4 screen-space tap points; null = not yet placed
  final List<Offset?> calibPoints = [null, null, null, null];
  double realWidthM  = 2.0;
  double realHeightM = 1.0;

  int frameW = 0, frameH = 0;

  DetectedObject? primaryObject;
  double?  liveSpeed;
  double?  capturedSpeed;
  String   capturedTime = "";
  List<CrossingLog> history = [];
  String _lastLogKey = "";
  bool _showHistory  = false;

  late AnimationController _captureCtrl;
  late Animation<double>   _captureScale;
  late Animation<double>   _captureOpacity;
  late AnimationController _liveCtrl;
  late Animation<double>   _liveAnim;
  late AnimationController _calibPulseCtrl;
  late Animation<double>   _calibPulse;

  @override
  void initState() {
    super.initState();

    _captureCtrl = AnimationController(
        vsync: this, duration: const Duration(milliseconds: 700));
    _captureScale = Tween<double>(begin: 1.18, end: 1.0).animate(
        CurvedAnimation(parent: _captureCtrl, curve: Curves.easeOut));
    _captureOpacity = Tween<double>(begin: 0.0, end: 1.0).animate(
        CurvedAnimation(parent: _captureCtrl, curve: Curves.easeIn));

    _liveCtrl = AnimationController(
        vsync: this, duration: const Duration(milliseconds: 400));
    _liveAnim = Tween<double>(begin: 1.0, end: 1.08).animate(
        CurvedAnimation(parent: _liveCtrl, curve: Curves.easeInOut));

    _calibPulseCtrl = AnimationController(
        vsync: this, duration: const Duration(milliseconds: 1200))
      ..repeat(reverse: true);
    _calibPulse = Tween<double>(begin: 0.6, end: 1.0).animate(
        CurvedAnimation(parent: _calibPulseCtrl, curve: Curves.easeInOut));

    _initCam();
  }

  Future<void> _initCam() async {
    try {
      final cam = cameras.firstWhere(
          (c) => c.lensDirection == CameraLensDirection.back,
          orElse: () => cameras.first);
      controller = CameraController(cam, ResolutionPreset.medium,
          enableAudio: false, imageFormatGroup: ImageFormatGroup.yuv420);
      await controller!.initialize();
      await controller!.startImageStream(_onFrame);
      if (!mounted) return;
      setState(() => ready = true);
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text("Camera error: $e")));
    }
  }

  Future<void> _onFrame(CameraImage image) async {
    if (!ready || busy) return;
    final now = DateTime.now().millisecondsSinceEpoch;
    if (now - lastSentMs < sendIntervalMs) return;
    busy = true; lastSentMs = now;

    try {
      final bytes = _toJpeg(image);
      final res = await http.post(
        Uri.parse("$backendUrl/process_frame"),
        headers: {"Content-Type": "application/json"},
        body: jsonEncode({"frame": base64Encode(bytes)}),
      ).timeout(const Duration(seconds: 5));

      if (res.statusCode != 200) return;

      final data      = jsonDecode(res.body) as Map<String, dynamic>;
      final w         = ((data["frame_w"] ?? 0) as num).toInt();
      final h         = ((data["frame_h"] ?? 0) as num).toInt();
      final frameArea = (w * h).toDouble();

      final rawObjects = (data["objects"] as List)
          .map((e) => DetectedObject.fromJson(e as Map<String, dynamic>))
          .where((o) => frameArea <= 0 || o.area / frameArea >= kMinBoxFraction)
          .toList()
        ..sort((a, b) => b.area.compareTo(a.area));

      final best = rawObjects.isNotEmpty ? rawObjects.first : null;
      double? live;
      if (best?.speedKmh != null && best!.speedKmh! >= kMinLiveSpeed) {
        live = best.speedKmh;
      }

      final newLogs = (data["recent_logs"] as List? ?? [])
          .map((e) => CrossingLog.fromJson(e as Map<String, dynamic>))
          .toList();

      final newKey = newLogs.isNotEmpty
          ? "${newLogs.first.id}-${newLogs.first.time}"
          : "";
      final isNewCrossing = newKey.isNotEmpty && newKey != _lastLogKey;

      if (!mounted) return;
      setState(() {
        if (w > 0 && h > 0) { frameW = w; frameH = h; }
        primaryObject = best;

        final prevLive = liveSpeed;
        liveSpeed = live;
        if (live != null && live != prevLive) {
          _liveCtrl.forward(from: 0).then((_) => _liveCtrl.reverse());
        }

        if (isNewCrossing) {
          _lastLogKey   = newKey;
          capturedSpeed = newLogs.first.peakSpeed;
          capturedTime  = newLogs.first.time;
          history       = newLogs.take(5).toList();
          _captureCtrl.forward(from: 0);
        }
      });
    } catch (_) {
    } finally {
      busy = false;
    }
  }

  Uint8List _toJpeg(CameraImage image) {
    final w = image.width, h = image.height;
    final out = img.Image(width: w, height: h);
    final yP = image.planes[0], uP = image.planes[1], vP = image.planes[2];
    final yB = yP.bytes, uB = uP.bytes, vB = vP.bytes;
    final yS = yP.bytesPerRow, uvS = uP.bytesPerRow;
    final uvPx = uP.bytesPerPixel ?? 1;
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        final yi  = y * yS + x;
        final uvi = (y ~/ 2) * uvS + (x ~/ 2) * uvPx;
        final yp = yB[yi], up = uB[uvi], vp = vB[uvi];
        out.setPixelRgb(x, y,
          (yp + 1.370705 * (vp - 128)).round().clamp(0, 255),
          (yp - 0.698001 * (vp - 128) - 0.337633 * (up - 128)).round().clamp(0, 255),
          (yp + 1.732446 * (up - 128)).round().clamp(0, 255),
        );
      }
    }
    return Uint8List.fromList(img.encodeJpg(out, quality: 70));
  }

  Rect _displayRect(Size s) {
    if (frameW <= 0 || frameH <= 0 || controller == null) {
      return Rect.fromLTWH(0, 0, s.width, s.height);
    }
    final camAspect = controller!.value.aspectRatio;
    double previewW, previewH;
    if (s.width / s.height > camAspect) {
      previewH = s.height;
      previewW = previewH * camAspect;
    } else {
      previewW = s.width;
      previewH = previewW / camAspect;
    }
    return Rect.fromLTWH(
      (s.width  - previewW) / 2,
      (s.height - previewH) / 2,
      previewW, previewH,
    );
  }

  Rect _toScreen(List<double> b, Rect r) => Rect.fromLTRB(
        r.left + (b[0] / frameW) * r.width,
        r.top  + (b[1] / frameH) * r.height,
        r.left + (b[2] / frameW) * r.width,
        r.top  + (b[3] / frameH) * r.height,
      );

  // Convert screen tap to frame pixel coordinate
  Offset _toFramePx(Offset screen, Rect frameRect) => Offset(
        ((screen.dx - frameRect.left) / frameRect.width).clamp(0.0, 1.0) *
            (frameW > 0 ? frameW.toDouble() : 640.0),
        ((screen.dy - frameRect.top) / frameRect.height).clamp(0.0, 1.0) *
            (frameH > 0 ? frameH.toDouble() : 480.0),
      );

  int get _nextPointIndex =>
      calibPoints.indexWhere((p) => p == null);

  bool get _allPointsSet =>
      calibPoints.every((p) => p != null);

  Future<void> _startCalibration() async {
    // Ask for real-world dimensions
    final wCtrl = TextEditingController(text: realWidthM.toStringAsFixed(2));
    final hCtrl = TextEditingController(text: realHeightM.toStringAsFixed(2));

    final ok = await showDialog<bool>(
      context: context,
      builder: (_) => AlertDialog(
        backgroundColor: kDim,
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(20)),
        title: const Text("Rectangle dimensions",
            style: TextStyle(color: kNeon, fontWeight: FontWeight.bold)),
        content: Column(mainAxisSize: MainAxisSize.min, children: [
          const Text(
            "Enter the real-world size of the rectangle you will tap.\n"
            "Tap order: Top-Left → Top-Right → Bottom-Right → Bottom-Left",
            style: TextStyle(color: Colors.white60, fontSize: 13),
          ),
          const SizedBox(height: 14),
          Row(children: [
            Expanded(child: _dimField(wCtrl, "Width (m)")),
            const SizedBox(width: 10),
            Expanded(child: _dimField(hCtrl, "Height (m)")),
          ]),
        ]),
        actions: [
          TextButton(
              onPressed: () => Navigator.pop(context, false),
              child: const Text("Cancel",
                  style: TextStyle(color: Colors.white54))),
          FilledButton(
            style: FilledButton.styleFrom(
                backgroundColor: kNeon, foregroundColor: Colors.black),
            onPressed: () => Navigator.pop(context, true),
            child: const Text("Tap 4 corners"),
          ),
        ],
      ),
    );
    if (ok != true) return;

    final w = double.tryParse(wCtrl.text.trim());
    final h = double.tryParse(hCtrl.text.trim());
    if (w == null || h == null || w <= 0 || h <= 0) return;

    setState(() {
      realWidthM  = w;
      realHeightM = h;
      calibrating = true;
      calibrated  = false;
      for (int i = 0; i < 4; i++) calibPoints[i] = null;
    });
  }

  Widget _dimField(TextEditingController ctrl, String label) => TextField(
        controller: ctrl,
        autofocus: true,
        keyboardType: const TextInputType.numberWithOptions(decimal: true),
        style: const TextStyle(color: Colors.white),
        decoration: InputDecoration(
          labelText: label,
          labelStyle: const TextStyle(color: Colors.white54),
          suffixText: "m",
          suffixStyle: const TextStyle(color: kNeon),
          enabledBorder: OutlineInputBorder(
              borderSide: const BorderSide(color: kNeon),
              borderRadius: BorderRadius.circular(12)),
          focusedBorder: OutlineInputBorder(
              borderSide: const BorderSide(color: kNeon, width: 2),
              borderRadius: BorderRadius.circular(12)),
        ),
      );

  Future<void> _confirmCalibration(Rect frameRect) async {
    if (!_allPointsSet || calibrateBusy) return;
    setState(() => calibrateBusy = true);

    try {
      final framePts = calibPoints
          .map((p) => _toFramePx(p!, frameRect))
          .map((o) => [o.dx, o.dy])
          .toList();

      final res = await http.post(
        Uri.parse("$backendUrl/calibrate"),
        headers: {"Content-Type": "application/json"},
        body: jsonEncode({
          "points":        framePts,
          "real_width_m":  realWidthM,
          "real_height_m": realHeightM,
        }),
      );

      if (!mounted) return;
      if (res.statusCode == 200) {
        setState(() { calibrated = true; calibrating = false; });
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(
          content: Text(
              "✓ Calibrated — ${realWidthM.toStringAsFixed(1)} m × "
              "${realHeightM.toStringAsFixed(1)} m"),
          backgroundColor: kNeon.withOpacity(0.85),
        ));
      } else {
        ScaffoldMessenger.of(context).showSnackBar(
            SnackBar(content: Text("Failed: ${res.body}")));
      }
    } finally {
      if (mounted) setState(() => calibrateBusy = false);
    }
  }

  Future<void> _reset() async {
    await http.post(Uri.parse("$backendUrl/reset"));
    if (!mounted) return;
    setState(() {
      primaryObject = null;
      liveSpeed     = null;
      capturedSpeed = null;
      capturedTime  = "";
      history       = [];
      _lastLogKey   = "";
      calibrated    = false;
      calibrating   = false;
      for (int i = 0; i < 4; i++) calibPoints[i] = null;
    });
  }

  @override
  void dispose() {
    _captureCtrl.dispose();
    _liveCtrl.dispose();
    _calibPulseCtrl.dispose();
    controller?.stopImageStream();
    controller?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final size      = MediaQuery.of(context).size;
    final frameRect = _displayRect(size);
    final topPad    = MediaQuery.of(context).padding.top;

    return Scaffold(
      backgroundColor: Colors.black,
      body: Stack(children: [

        // ── Camera ───────────────────────────────────────────────────────
        if (ready && controller != null)
          Positioned.fill(
            child: FittedBox(
              fit: BoxFit.contain,
              child: SizedBox(
                width:  controller!.value.previewSize!.height,
                height: controller!.value.previewSize!.width,
                child: CameraPreview(controller!),
              ),
            ),
          ),

        // ── Detection box ─────────────────────────────────────────────
        if (frameW > 0 && frameH > 0 && primaryObject != null)
          Builder(builder: (_) {
            final r   = _toScreen(primaryObject!.bbox, frameRect);
            final col = speedColor(liveSpeed);
            return Positioned(
              left: r.left, top: r.top, width: r.width, height: r.height,
              child: _DetectionBox(color: col, speed: liveSpeed),
            );
          }),

        // ── Top HUD ──────────────────────────────────────────────────
        if (!calibrating)
          Positioned(
            top: topPad + 10, left: 14, right: 14,
            child: _TopHud(
              calibrated:      calibrated,
              liveSpeed:       liveSpeed,
              liveAnim:        _liveAnim,
              capturedSpeed:   capturedSpeed,
              capturedTime:    capturedTime,
              captureScale:    _captureScale,
              captureOpacity:  _captureOpacity,
              showHistory:     _showHistory,
              onToggleHistory: () => setState(() => _showHistory = !_showHistory),
            ),
          ),

        // ── History panel ─────────────────────────────────────────────
        if (!calibrating && _showHistory && history.isNotEmpty)
          Positioned(
            top: topPad + 220, left: 14, right: 14,
            child: _HistoryPanel(logs: history),
          ),

        // ── 4-point calibration overlay ───────────────────────────────
        if (calibrating)
          Positioned.fill(
            child: _CalibrationOverlay(
              topPad:         topPad,
              frameRect:      frameRect,
              calibPoints:    calibPoints,
              nextIndex:      _nextPointIndex,
              allSet:         _allPointsSet,
              pulseAnim:      _calibPulse,
              realWidthM:     realWidthM,
              realHeightM:    realHeightM,
              onTap: (pos) {
                final idx = _nextPointIndex;
                if (idx == -1) return;
                setState(() => calibPoints[idx] = pos);
              },
              onUndo: () {
                // Remove the last placed point
                final last = calibPoints.lastIndexWhere((p) => p != null);
                if (last >= 0) setState(() => calibPoints[last] = null);
              },
            ),
          ),

        // ── Bottom controls ───────────────────────────────────────────
        Positioned(
          bottom: MediaQuery.of(context).padding.bottom + 14,
          left: 14, right: 14,
          child: _BottomControls(
            calibrating:   calibrating,
            calibrated:    calibrated,
            calibrateBusy: calibrateBusy,
            allPointsSet:  _allPointsSet,
            onCalibrate:   _startCalibration,
            onCancel: () => setState(() {
              calibrating = false;
              for (int i = 0; i < 4; i++) calibPoints[i] = null;
            }),
            onConfirm: () => _confirmCalibration(frameRect),
            onReset:   _reset,
          ),
        ),
      ]),
    );
  }
}

// ── 4-point calibration overlay ───────────────────────────────────────────────
class _CalibrationOverlay extends StatelessWidget {
  final double topPad;
  final Rect frameRect;
  final List<Offset?> calibPoints;
  final int nextIndex;
  final bool allSet;
  final Animation<double> pulseAnim;
  final double realWidthM, realHeightM;
  final void Function(Offset) onTap;
  final VoidCallback onUndo;

  const _CalibrationOverlay({
    required this.topPad,
    required this.frameRect,
    required this.calibPoints,
    required this.nextIndex,
    required this.allSet,
    required this.pulseAnim,
    required this.realWidthM,
    required this.realHeightM,
    required this.onTap,
    required this.onUndo,
  });

  @override
  Widget build(BuildContext context) {
    final placedPoints = calibPoints
        .asMap()
        .entries
        .where((e) => e.value != null)
        .toList();

    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTapDown: (d) {
        final p = d.localPosition;
        if (!frameRect.contains(p)) return;
        onTap(p);
      },
      child: Stack(children: [

        Positioned.fill(
            child: Container(color: Colors.black.withOpacity(0.45))),

        // Draw quadrilateral lines between placed points
        if (placedPoints.length >= 2)
          Positioned.fill(child: CustomPaint(
              painter: _QuadPainter(calibPoints))),

        // Draw each placed pin
        for (final e in placedPoints)
          _CalibPin(
            pos:       e.value!,
            label:     kPointLabels[e.key],
            color:     kPointColors[e.key],
            pulseAnim: pulseAnim,
          ),

        // Instruction chip
        Positioned(
          top: topPad + 12, left: 20, right: 20,
          child: _GlassChip(child: Row(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              Icon(
                allSet
                    ? Icons.check_circle_outline_rounded
                    : Icons.touch_app_rounded,
                color: allSet ? kNeon : kPointColors[nextIndex.clamp(0, 3)],
                size: 14,
              ),
              const SizedBox(width: 6),
              Text(
                allSet
                    ? "All 4 corners set — confirm below"
                    : "TAP corner ${kPointLabels[nextIndex.clamp(0, 3)]} "
                      "(${nextIndex + 1}/4)",
                style: TextStyle(
                  color: allSet
                      ? kNeon
                      : kPointColors[nextIndex.clamp(0, 3)],
                  fontWeight: FontWeight.w600,
                  letterSpacing: 0.6,
                  fontSize: 13,
                ),
              ),
            ],
          )),
        ),

        // Dimension badge in centre
        if (allSet)
          Positioned(
            left: frameRect.center.dx - 50,
            top:  frameRect.center.dy - 14,
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
              decoration: BoxDecoration(
                color: const Color(0xDD0D1117),
                borderRadius: BorderRadius.circular(8),
                border: Border.all(color: kNeon.withOpacity(0.5)),
              ),
              child: Text(
                "${realWidthM.toStringAsFixed(1)} m × "
                "${realHeightM.toStringAsFixed(1)} m",
                style: const TextStyle(
                    color: kNeon, fontSize: 11, fontWeight: FontWeight.w700),
              ),
            ),
          ),

        // Undo button
        if (placedPoints.isNotEmpty && !allSet)
          Positioned(
            top: topPad + 60, right: 20,
            child: GestureDetector(
              onTap: onUndo,
              child: Container(
                padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
                decoration: BoxDecoration(
                  color: kWarn.withOpacity(0.15),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: kWarn.withOpacity(0.5)),
                ),
                child: const Row(mainAxisSize: MainAxisSize.min, children: [
                  Icon(Icons.undo_rounded, color: kWarn, size: 15),
                  SizedBox(width: 4),
                  Text("Undo", style: TextStyle(
                      color: kWarn, fontSize: 12, fontWeight: FontWeight.w600)),
                ]),
              ),
            ),
          ),
      ]),
    );
  }
}

// ── Quad outline painter ──────────────────────────────────────────────────────
class _QuadPainter extends CustomPainter {
  final List<Offset?> pts;
  const _QuadPainter(this.pts);

  @override
  void paint(Canvas canvas, Size size) {
    final placed = pts.where((p) => p != null).map((p) => p!).toList();
    if (placed.length < 2) return;

    final paint = Paint()
      ..color       = kNeon.withOpacity(0.55)
      ..strokeWidth = 1.5
      ..style       = PaintingStyle.stroke
      ..strokeCap   = StrokeCap.round;

    for (int i = 0; i < placed.length - 1; i++) {
      _drawDashed(canvas, placed[i], placed[i + 1], paint);
    }

    // Close the quad once all 4 are placed
    if (placed.length == 4) {
      _drawDashed(canvas, placed[3], placed[0], paint);
    }
  }

  void _drawDashed(Canvas canvas, Offset a, Offset b, Paint paint) {
    final dx  = b.dx - a.dx, dy = b.dy - a.dy;
    final len = math.sqrt(dx * dx + dy * dy);
    double t  = 0;
    while (t < len) {
      final t1 = t / len;
      final t2 = math.min((t + 8) / len, 1.0);
      canvas.drawLine(Offset(a.dx + dx * t1, a.dy + dy * t1),
                      Offset(a.dx + dx * t2, a.dy + dy * t2), paint);
      t += 13;
    }
  }

  @override
  bool shouldRepaint(_QuadPainter o) => true;
}

// ── Top HUD ───────────────────────────────────────────────────────────────────
class _TopHud extends StatelessWidget {
  final bool calibrated;
  final double? liveSpeed;
  final Animation<double> liveAnim;
  final double? capturedSpeed;
  final String capturedTime;
  final Animation<double> captureScale;
  final Animation<double> captureOpacity;
  final bool showHistory;
  final VoidCallback onToggleHistory;

  const _TopHud({
    required this.calibrated,
    required this.liveSpeed,
    required this.liveAnim,
    required this.capturedSpeed,
    required this.capturedTime,
    required this.captureScale,
    required this.captureOpacity,
    required this.showHistory,
    required this.onToggleHistory,
  });

  @override
  Widget build(BuildContext context) {
    final liveCol     = speedColor(liveSpeed);
    final capturedCol = speedColor(capturedSpeed);

    return Container(
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: kPanel,
        borderRadius: BorderRadius.circular(22),
        border: Border.all(
            color: (liveSpeed != null ? liveCol : capturedCol).withOpacity(0.35),
            width: 1.2),
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [

        Row(children: [
          Container(width: 7, height: 7,
              decoration: BoxDecoration(
                color: calibrated ? kNeon : kAlert,
                shape: BoxShape.circle)),
          const SizedBox(width: 6),
          Text(
            calibrated ? "LIVE DETECTION" : "NOT CALIBRATED",
            style: TextStyle(
              color: calibrated ? kNeon : kAlert,
              fontSize: 10, fontWeight: FontWeight.w700, letterSpacing: 1.8),
          ),
          const Spacer(),
          GestureDetector(
            onTap: onToggleHistory,
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 180),
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              decoration: BoxDecoration(
                color: showHistory
                    ? kNeon.withOpacity(0.15)
                    : Colors.white.withOpacity(0.05),
                borderRadius: BorderRadius.circular(10),
                border: Border.all(
                    color: showHistory ? kNeon.withOpacity(0.5) : Colors.white12),
              ),
              child: Row(mainAxisSize: MainAxisSize.min, children: [
                Icon(Icons.history_rounded,
                    color: showHistory ? kNeon : Colors.white38, size: 16),
                const SizedBox(width: 4),
                Text("History",
                    style: TextStyle(
                        color: showHistory ? kNeon : Colors.white38,
                        fontSize: 11, fontWeight: FontWeight.w600)),
              ]),
            ),
          ),
        ]),

        const SizedBox(height: 12),

        Row(crossAxisAlignment: CrossAxisAlignment.end, children: [
          Expanded(child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text("LIVE", style: TextStyle(
                  color: liveSpeed != null ? liveCol : Colors.white24,
                  fontSize: 9, fontWeight: FontWeight.w700, letterSpacing: 2)),
              const SizedBox(height: 2),
              ScaleTransition(
                scale: liveAnim,
                child: RichText(text: TextSpan(children: [
                  TextSpan(
                    text: liveSpeed != null
                        ? liveSpeed!.toStringAsFixed(1) : "--",
                    style: TextStyle(
                      color: liveSpeed != null ? liveCol : Colors.white24,
                      fontSize: 44, fontWeight: FontWeight.w900,
                      height: 1, letterSpacing: -1),
                  ),
                  TextSpan(
                    text: " km/h",
                    style: TextStyle(
                        color: (liveSpeed != null ? liveCol : Colors.white24)
                            .withOpacity(0.6),
                        fontSize: 12, fontWeight: FontWeight.w500),
                  ),
                ])),
              ),
              const Text("updates while moving",
                  style: TextStyle(color: Colors.white24, fontSize: 10)),
            ],
          )),

          Container(width: 1, height: 70, color: Colors.white12,
              margin: const EdgeInsets.symmetric(horizontal: 14)),

          Expanded(child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text("CAPTURED", style: TextStyle(
                  color: capturedSpeed != null ? capturedCol : Colors.white24,
                  fontSize: 9, fontWeight: FontWeight.w700, letterSpacing: 2)),
              const SizedBox(height: 2),
              AnimatedBuilder(
                animation: captureScale,
                builder: (_, __) => Transform.scale(
                  scale: captureScale.value,
                  alignment: Alignment.centerLeft,
                  child: FadeTransition(
                    opacity: capturedSpeed != null
                        ? const AlwaysStoppedAnimation(1.0)
                        : captureOpacity,
                    child: RichText(text: TextSpan(children: [
                      TextSpan(
                        text: capturedSpeed != null
                            ? capturedSpeed!.toStringAsFixed(1) : "--",
                        style: TextStyle(
                          color: capturedSpeed != null
                              ? capturedCol : Colors.white24,
                          fontSize: 44, fontWeight: FontWeight.w900,
                          height: 1, letterSpacing: -1),
                      ),
                      TextSpan(
                        text: " km/h",
                        style: TextStyle(
                            color: (capturedSpeed != null
                                    ? capturedCol : Colors.white24)
                                .withOpacity(0.6),
                            fontSize: 12, fontWeight: FontWeight.w500),
                      ),
                    ])),
                  ),
                ),
              ),
              Text(
                capturedSpeed != null
                    ? "peak at $capturedTime" : "awaiting crossing",
                style: const TextStyle(color: Colors.white24, fontSize: 10),
              ),
            ],
          )),
        ]),
      ]),
    );
  }
}

// ── History panel ─────────────────────────────────────────────────────────────
class _HistoryPanel extends StatelessWidget {
  final List<CrossingLog> logs;
  const _HistoryPanel({required this.logs});

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: kPanel,
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: Colors.white12),
      ),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        const Text("CROSSING HISTORY",
            style: TextStyle(color: kNeon, fontSize: 9,
                fontWeight: FontWeight.w700, letterSpacing: 2)),
        const SizedBox(height: 10),
        ...logs.asMap().entries.map((e) {
          final idx = e.key;
          final l   = e.value;
          final col = speedColor(l.peakSpeed);
          return Padding(
            padding: const EdgeInsets.symmetric(vertical: 4),
            child: Row(children: [
              Container(
                width: 22, height: 22,
                decoration: BoxDecoration(
                  color: idx == 0
                      ? col.withOpacity(0.2)
                      : Colors.white.withOpacity(0.05),
                  shape: BoxShape.circle,
                  border: Border.all(
                      color: idx == 0 ? col : Colors.white12, width: 1)),
                child: Center(child: Text("${idx + 1}",
                    style: TextStyle(
                        color: idx == 0 ? col : Colors.white38,
                        fontSize: 10, fontWeight: FontWeight.bold))),
              ),
              const SizedBox(width: 10),
              Text("${l.peakSpeed.toStringAsFixed(1)} km/h",
                  style: TextStyle(
                    color: col,
                    fontSize: idx == 0 ? 18 : 15,
                    fontWeight: FontWeight.w800)),
              const Spacer(),
              Text(l.time,
                  style: const TextStyle(color: Colors.white30, fontSize: 11)),
            ]),
          );
        }),
      ]),
    );
  }
}

// ── Detection box ─────────────────────────────────────────────────────────────
class _DetectionBox extends StatelessWidget {
  final Color color;
  final double? speed;
  const _DetectionBox({required this.color, required this.speed});

  @override
  Widget build(BuildContext context) {
    return Stack(clipBehavior: Clip.none, children: [
      CustomPaint(painter: _CornerPainter(color: color)),
      if (speed != null)
        Positioned(
          top: -1, left: 0,
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
            decoration: BoxDecoration(
              color: color.withOpacity(0.9),
              borderRadius: const BorderRadius.only(
                  topLeft: Radius.circular(4),
                  bottomRight: Radius.circular(8)),
            ),
            child: Text("${speed!.toStringAsFixed(1)} km/h",
                style: const TextStyle(
                    color: Colors.black, fontSize: 12,
                    fontWeight: FontWeight.bold, letterSpacing: 0.3)),
          ),
        ),
    ]);
  }
}

class _CornerPainter extends CustomPainter {
  final Color color;
  const _CornerPainter({required this.color});
  @override
  void paint(Canvas canvas, Size size) {
    final p = Paint()
      ..color       = color
      ..strokeWidth = 2.5
      ..style       = PaintingStyle.stroke
      ..strokeCap   = StrokeCap.round;
    final l = math.min(size.width, size.height) * 0.22;
    canvas.drawLine(Offset(0, l), Offset.zero, p);
    canvas.drawLine(Offset.zero, Offset(l, 0), p);
    canvas.drawLine(Offset(size.width - l, 0), Offset(size.width, 0), p);
    canvas.drawLine(Offset(size.width, 0), Offset(size.width, l), p);
    canvas.drawLine(Offset(0, size.height - l), Offset(0, size.height), p);
    canvas.drawLine(Offset(0, size.height), Offset(l, size.height), p);
    canvas.drawLine(Offset(size.width - l, size.height),
                    Offset(size.width, size.height), p);
    canvas.drawLine(Offset(size.width, size.height - l),
                    Offset(size.width, size.height), p);
  }
  @override
  bool shouldRepaint(_CornerPainter o) => o.color != color;
}

// ── Calibration pin ───────────────────────────────────────────────────────────
class _CalibPin extends StatelessWidget {
  final Offset pos;
  final String label;
  final Color color;
  final Animation<double> pulseAnim;

  const _CalibPin({
    required this.pos,
    required this.label,
    required this.color,
    required this.pulseAnim,
  });

  @override
  Widget build(BuildContext context) {
    return Positioned(
      left: pos.dx - 20,
      top:  pos.dy - 20,
      child: AnimatedBuilder(
        animation: pulseAnim,
        builder: (_, __) => CustomPaint(
          size: const Size(40, 40),
          painter: _CrosshairPainter(
              color: color, pulse: pulseAnim.value, label: label),
        ),
      ),
    );
  }
}

class _CrosshairPainter extends CustomPainter {
  final Color color;
  final double pulse;
  final String label;
  const _CrosshairPainter(
      {required this.color, required this.pulse, required this.label});

  @override
  void paint(Canvas canvas, Size size) {
    final cx = size.width / 2, cy = size.height / 2;

    canvas.drawCircle(Offset(cx, cy), 16 + 4 * pulse,
        Paint()
          ..color       = color.withOpacity(0.25 * pulse)
          ..style       = PaintingStyle.stroke
          ..strokeWidth = 1.0);

    canvas.drawCircle(Offset(cx, cy), 7,
        Paint()
          ..color       = color.withOpacity(0.9)
          ..style       = PaintingStyle.stroke
          ..strokeWidth = 1.5);

    canvas.drawCircle(Offset(cx, cy), 2,
        Paint()..color = color..style = PaintingStyle.fill);

    final lp = Paint()
      ..color       = color.withOpacity(0.85)
      ..strokeWidth = 1.2
      ..strokeCap   = StrokeCap.round;
    const gap = 9.0, reach = 18.0;
    canvas.drawLine(Offset(cx, cy - reach), Offset(cx, cy - gap), lp);
    canvas.drawLine(Offset(cx, cy + gap),   Offset(cx, cy + reach), lp);
    canvas.drawLine(Offset(cx - reach, cy), Offset(cx - gap, cy), lp);
    canvas.drawLine(Offset(cx + gap, cy),   Offset(cx + reach, cy), lp);

    final tp = TextPainter(
      text: TextSpan(
          text: label,
          style: TextStyle(
              color: color, fontSize: 9,
              fontWeight: FontWeight.w800, letterSpacing: 0.5)),
      textDirection: TextDirection.ltr,
    )..layout();
    tp.paint(canvas, Offset(cx - tp.width / 2, cy - 30));
  }

  @override
  bool shouldRepaint(_CrosshairPainter o) =>
      o.color != color || o.pulse != pulse || o.label != label;
}

// ── Bottom controls ───────────────────────────────────────────────────────────
class _BottomControls extends StatelessWidget {
  final bool calibrating, calibrated, calibrateBusy, allPointsSet;
  final VoidCallback onCalibrate, onCancel, onConfirm, onReset;

  const _BottomControls({
    required this.calibrating,
    required this.calibrated,
    required this.calibrateBusy,
    required this.allPointsSet,
    required this.onCalibrate,
    required this.onCancel,
    required this.onConfirm,
    required this.onReset,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      decoration: BoxDecoration(
        color: kPanel,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: Colors.white10),
      ),
      child: Row(children: [
        Expanded(flex: 5, child: _NeonBtn(
          label: calibrating
              ? "Cancel"
              : (calibrated ? "Re-Calibrate" : "Calibrate"),
          icon:  calibrating ? Icons.close : Icons.grid_4x4_rounded,
          color: calibrating ? kWarn : kNeon,
          onTap: calibrating ? onCancel : onCalibrate,
        )),
        if (calibrating) ...[
          const SizedBox(width: 10),
          Expanded(flex: 5, child: AnimatedOpacity(
            duration: const Duration(milliseconds: 200),
            opacity: allPointsSet ? 1.0 : 0.3,
            child: _NeonBtn(
              label: calibrateBusy ? "Saving…" : "Confirm",
              icon:  Icons.check_circle_outline,
              color: kNeon,
              onTap: (allPointsSet && !calibrateBusy) ? onConfirm : null,
            ),
          )),
        ],
        const SizedBox(width: 10),
        GestureDetector(
          onTap: onReset,
          child: Container(
            padding: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              color: Colors.white.withOpacity(0.06),
              borderRadius: BorderRadius.circular(14),
              border: Border.all(color: Colors.white12),
            ),
            child: const Icon(Icons.refresh_rounded,
                color: Colors.white54, size: 22),
          ),
        ),
      ]),
    );
  }
}

class _NeonBtn extends StatelessWidget {
  final String label;
  final IconData icon;
  final Color color;
  final VoidCallback? onTap;
  const _NeonBtn(
      {required this.label, required this.icon,
       required this.color, required this.onTap});

  @override
  Widget build(BuildContext context) => GestureDetector(
    onTap: onTap,
    child: Container(
      padding: const EdgeInsets.symmetric(vertical: 12),
      decoration: BoxDecoration(
        color: color.withOpacity(0.12),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: color.withOpacity(0.5)),
      ),
      child: Row(mainAxisAlignment: MainAxisAlignment.center, children: [
        Icon(icon, color: color, size: 18),
        const SizedBox(width: 7),
        Text(label,
            style: TextStyle(
                color: color, fontWeight: FontWeight.w700,
                fontSize: 14, letterSpacing: 0.4)),
      ]),
    ),
  );
}

// ── Glass chip ────────────────────────────────────────────────────────────────
class _GlassChip extends StatelessWidget {
  final Widget child;
  const _GlassChip({required this.child});
  @override
  Widget build(BuildContext context) => Container(
    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 10),
    decoration: BoxDecoration(
      color: kPanel,
      borderRadius: BorderRadius.circular(30),
      border: Border.all(color: kNeon.withOpacity(0.4)),
    ),
    child: child,
  );
}