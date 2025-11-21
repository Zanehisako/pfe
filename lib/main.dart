import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera_macos/camera_macos.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:onnxruntime_v2/onnxruntime_v2.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  OrtEnv.instance.init();
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      home: const MyHomePage(title: 'MacOS Camera UltraFace'),
    );
  }
}

class MyHomePage extends StatefulWidget {
  const MyHomePage({super.key, required this.title});
  final String title;
  @override
  State<MyHomePage> createState() => _MyHomePageState();
}

class _MyHomePageState extends State<MyHomePage> {
  final GlobalKey cameraKey = GlobalKey();
  late CameraMacOSController macOSController;

  // 1. ADD THIS LINE
  final RectSmoother _smoother = RectSmoother();

  List<Rect> faces = [];
  bool _isProcessing = false;

  final sessionOptions = OrtSessionOptions();
  // IMPORTANT: Ensure this matches the 320x240 model
  static const assetFileName = 'assets/models/version-slim-320.onnx';
  late OrtSession session;
  bool _isModelLoaded = false;
  late List<List<double>> _anchors;

  @override
  void initState() {
    super.initState();
    _anchors = AnchorGenerator.generate(320, 240);
    _initializeModel();
  }

  @override
  void dispose() {
    if (_isModelLoaded) {
      session.release();
      sessionOptions.release();
    }
    super.dispose();
  }

  Future<void> _initializeModel() async {
    sessionOptions.appendDefaultProviders();
    try {
      final rawAssetFile = await rootBundle.load(assetFileName);
      final bytes = rawAssetFile.buffer.asUint8List();
      session = OrtSession.fromBuffer(bytes, sessionOptions);
      setState(() => _isModelLoaded = true);
      print("Model loaded. Anchors: ${_anchors.length}");
    } catch (e) {
      print("Error loading model: $e");
    }
  }

  // ----------------------------------------------------------------------
  // CORE FIX: Handle Stride & Convert to NCHW (Planar)
  // ----------------------------------------------------------------------
  Float32List _preprocessFrame(CameraImageData img) {
    // 1. Parameters
    final int width = img.width;
    final int height = img.height;
    final int bytesPerRow = img.bytesPerRow; // CRITICAL: Padding bytes
    final Uint8List srcBytes = img.bytes;

    // Target dimensions for UltraFace
    const int targetW = 320;
    const int targetH = 240;

    // We need a Float32List for ONNX: [1, 3, 240, 320]
    // Total float count = 3 * 240 * 320 = 230,400
    final floatList = Float32List(3 * targetH * targetW);

    // Pointers for Planar Separation (NCHW)
    // R is at offset 0
    // G is at offset 320*240
    // B is at offset 320*240*2
    final int planeSize = targetH * targetW;
    int rPtr = 0;
    int gPtr = planeSize;
    int bPtr = planeSize * 2;

    for (int y = 0; y < targetH; y++) {
      for (int x = 0; x < targetW; x++) {
        // Nearest Neighbor Resize Coordinates
        // Map target pixel (x,y) back to source pixel (srcX, srcY)
        final int srcX = (x * width / targetW).floor();
        final int srcY = (y * height / targetH).floor();

        // Calculate index in source buffer taking Stride (bytesPerRow) into account
        // Source is BGRA (4 bytes)
        final int srcIndex = (srcY * bytesPerRow) + (srcX * 4);

        // Extract RGB from BGRA
        // srcBytes[srcIndex]     = Blue
        // srcBytes[srcIndex + 1] = Green
        // srcBytes[srcIndex + 2] = Red

        final int b = srcBytes[srcIndex];
        final int g = srcBytes[srcIndex + 1];
        final int r = srcBytes[srcIndex + 2];

        // Normalize (x - 127) / 128  (Standard for UltraFace)
        // And Assign to Planar arrays
        floatList[rPtr++] = (r - 127.0) / 128.0;
        floatList[gPtr++] = (g - 127.0) / 128.0;
        floatList[bPtr++] = (b - 127.0) / 128.0;
      }
    }

    return floatList;
  }

  Future<void> _processCameraFrame(CameraImageData frameData) async {
    if (_isProcessing || !_isModelLoaded) return;
    _isProcessing = true;

    try {
      // 1. Preprocess (Stride fix + Planar conversion)
      final inputFloats = _preprocessFrame(frameData);

      // 2. Inference
      final shape = [1, 3, 240, 320]; // NCHW
      final tensor = OrtValueTensor.createTensorWithDataList(
        inputFloats,
        shape,
      );
      final runOptions = OrtRunOptions();

      final outputs = await session.runAsync(runOptions, {"input": tensor});

      runOptions.release();
      tensor.release();

      if (outputs != null && outputs.length >= 2) {
        var rawScores = outputs[0]!.value as List;
        var rawBoxes = outputs[1]!.value as List;

        // Unwrap batch if necessary
        if (rawScores.length == 1 && rawScores[0] is List) {
          rawScores = rawScores[0] as List;
          rawBoxes = rawBoxes[0] as List;
        }

        // 3. Post Process
        final detected = UltraFacePostProcessor.process(
          rawScores,
          rawBoxes,
          _anchors,
          scoreThreshold: 0.7,
        );
        // 2. APPLY SMOOTHING LOGIC HERE
        List<Rect> smoothedFaces = [];
        if (detected.isNotEmpty) {
          // For this example, we smooth the primary face (the first one)
          // Ideally, you'd match faces by ID, but for single-user apps, this works great.
          final smoothed = _smoother.process(detected.first);
          smoothedFaces.add(smoothed);

          // If you have multiple faces, you just add the rest unsmoothed
          // or create a List<RectSmoother> to track them.
          if (detected.length > 1) {
            smoothedFaces.addAll(detected.sublist(1));
          }
        } else {
          // No face seen? Reset smoother so next time face appears it snaps instantly
          _smoother.reset();
        }

        if (mounted) {
          setState(() => faces = smoothedFaces); // Update with SMOOTHED faces
        }

        for (var e in outputs) {
          e?.release();
        }
      }
    } catch (e, stack) {
      print("Error: $e $stack");
    } finally {
      _isProcessing = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Stack(
        children: [
          CameraMacOSView(
            key: cameraKey,
            fit: BoxFit.fill,
            cameraMode: CameraMacOSMode.video,
            onCameraInizialized: (CameraMacOSController controller) {
              setState(() => macOSController = controller);
              macOSController.startImageStream((CameraImageData? imageData) {
                if (imageData != null) {
                  Stopwatch stopwatch = Stopwatch()..start();
                  _processCameraFrame(imageData);
                  stopwatch.stop();
                  print(
                    'Frame processed in ${stopwatch.elapsedMilliseconds} ms',
                  );
                }
              });
            },
          ),
          if (faces.isNotEmpty)
            CustomPaint(size: Size.infinite, painter: FacePainter(faces)),
        ],
      ),
    );
  }
}

class FacePainter extends CustomPainter {
  final List<Rect> faces;
  FacePainter(this.faces);

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = Colors.redAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3.0;

    for (var rect in faces) {
      // Scale normalized [0..1] to screen size
      canvas.drawRect(
        Rect.fromLTRB(
          rect.left * size.width,
          rect.top * size.height,
          rect.right * size.width,
          rect.bottom * size.height,
        ),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(FacePainter old) => true;
}

// ---------------------------------------------------
// HELPERS (Anchor Generator & NMS)
// ---------------------------------------------------

class AnchorGenerator {
  static List<List<double>> generate(int inputW, int inputH) {
    List<List<double>> anchors = [];
    final strides = [8, 16, 32, 64];
    final minSizes = [
      [10.0, 16.0, 24.0],
      [32.0, 48.0],
      [64.0, 96.0],
      [128.0, 176.0, 256.0],
    ];

    for (int i = 0; i < strides.length; i++) {
      int stride = strides[i];
      int featureW = (inputW / stride).ceil();
      int featureH = (inputH / stride).ceil();
      for (int y = 0; y < featureH; y++) {
        for (int x = 0; x < featureW; x++) {
          for (double minSize in minSizes[i]) {
            double w = minSize / inputW;
            double h = minSize / inputH;
            double cx = (x * stride + stride / 2) / inputW;
            double cy = (y * stride + stride / 2) / inputH;
            anchors.add([cx, cy, w, h]);
          }
        }
      }
    }
    return anchors;
  }
}

class UltraFacePostProcessor {
  static List<Rect> process(
    List scores, 
    List boxes, 
    List<List<double>> anchors, 
    {
      double scoreThreshold = 0.7, 
      double iouThreshold = 0.15, // Lowered from 0.3 to 0.15 (Stricter)
    }
  ) {
    List<Rect> candidates = [];
    List<double> candidateScores = [];

    for (int i = 0; i < scores.length; i++) {
      var s = scores[i] as List;
      double faceScore = s[1].toDouble();

      if (faceScore > scoreThreshold) {
        var box = boxes[i] as List;
        var anchor = anchors[i];

        double cx = box[0] * 0.1 * anchor[2] + anchor[0];
        double cy = box[1] * 0.1 * anchor[3] + anchor[1];
        double w = math.exp(box[2] * 0.2) * anchor[2];
        double h = math.exp(box[3] * 0.2) * anchor[3];

        candidates.add(Rect.fromLTRB(
          (cx - w / 2).clamp(0.0, 1.0),
          (cy - h / 2).clamp(0.0, 1.0),
          (cx + w / 2).clamp(0.0, 1.0),
          (cy + h / 2).clamp(0.0, 1.0)
        ));
        candidateScores.add(faceScore);
      }
    }

    return _nms(candidates, candidateScores, iouThreshold);
  }

  static List<Rect> _nms(List<Rect> boxes, List<double> scores, double iouThreshold) {
    List<int> indices = List.generate(boxes.length, (i) => i);
    // Sort by score descending (Highest confidence first)
    indices.sort((a, b) => scores[b].compareTo(scores[a]));

    List<Rect> results = [];
    while (indices.isNotEmpty) {
      int current = indices.removeAt(0);
      Rect boxA = boxes[current];
      results.add(boxA);

      indices.removeWhere((index) {
        Rect boxB = boxes[index];
        
        // 1. Calculate Intersection Area
        Rect intersect = boxA.intersect(boxB);
        if (intersect.width <= 0 || intersect.height <= 0) return false;

        double intersectArea = intersect.width * intersect.height;
        double areaA = boxA.width * boxA.height;
        double areaB = boxB.width * boxB.height;
        double unionArea = areaA + areaB - intersectArea;

        // 2. Standard IoU Check (Intersection over Union)
        double iou = intersectArea / unionArea;
        if (iou > iouThreshold) return true;

        // 3. NEW: Containment Check (Intersection over Smaller Area)
        // This fixes "Box inside Box" issues where IoU is low because one box is huge.
        // If > 80% of the smaller box is covered by the larger box, remove it.
        double smallerArea = math.min(areaA, areaB);
        if (smallerArea > 0 && (intersectArea / smallerArea) > 0.85) {
          return true; 
        }

        return false;
      });
    }
    return results;
  }
}

/// A simple 1D Kalman filter implementation.
///
/// [R] - Measurement Noise. Higher = smoother but slower (more lag).
/// [Q] - Process Noise. Higher = more responsive to fast movements but more jittery.
class SimpleKalmanFilter {
  SimpleKalmanFilter({this.q = 0.0001, this.r = 0.01});

  final double q; // Process noise covariance
  final double r; // Measurement noise covariance

  double _x = 0.0; // Value estimate
  double _p = 1.0; // Estimation error covariance
  double _k = 0.0; // Kalman gain

  /// Initialize the filter with a starting value
  void setState(double value) {
    _x = value;
    _p = 1.0;
  }

  /// Update the filter with a new measurement
  double process(double measurement) {
    // 1. Prediction update
    _p = _p + q;

    // 2. Measurement update
    _k = _p / (_p + r);
    _x = _x + _k * (measurement - _x);
    _p = (1 - _k) * _p;

    return _x;
  }
}

/// A wrapper that applies Kalman filtering to all 4 sides of a Rect
class RectSmoother {
  // We use 4 filters, one for each coordinate: Left, Top, Right, Bottom
  final SimpleKalmanFilter _fLeft = SimpleKalmanFilter(r: 0.1, q: 0.005);
  final SimpleKalmanFilter _fTop = SimpleKalmanFilter(r: 0.1, q: 0.005);
  final SimpleKalmanFilter _fRight = SimpleKalmanFilter(r: 0.1, q: 0.005);
  final SimpleKalmanFilter _fBottom = SimpleKalmanFilter(r: 0.1, q: 0.005);

  bool _isInitialized = false;

  Rect process(Rect detection) {
    // If the new box is WAY too far from the old one, it's likely a different face
    // or a jump cut. Reset the filter to snap instantly.
    if (_isInitialized) {
      double diff =
          (detection.left - _fLeft._x).abs() + (detection.top - _fTop._x).abs();
      // Threshold: if box moved more than 30% of screen instantly, reset.
      if (diff > 0.3) {
        _isInitialized = false;
      }
    }

    if (!_isInitialized) {
      _fLeft.setState(detection.left);
      _fTop.setState(detection.top);
      _fRight.setState(detection.right);
      _fBottom.setState(detection.bottom);
      _isInitialized = true;
      return detection;
    }

    return Rect.fromLTRB(
      _fLeft.process(detection.left),
      _fTop.process(detection.top),
      _fRight.process(detection.right),
      _fBottom.process(detection.bottom),
    );
  }

  void reset() {
    _isInitialized = false;
  }
}
