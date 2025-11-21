import 'dart:ffi';
import 'dart:typed_data';

import 'package:camera_macos/camera_macos_arguments.dart';
import 'package:camera_macos/camera_macos_controller.dart';
import 'package:camera_macos/camera_macos_view.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:onnxruntime_v2/onnxruntime_v2.dart';

Future<void> main() async {
  // REQUIRED for async work before runApp
  WidgetsFlutterBinding.ensureInitialized();

  // REQUIRED: Initialize ONNX Runtime BEFORE any session
  OrtEnv.instance.init();

  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Flutter Demo',
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: Colors.black87)),
      home: const MyHomePage(title: 'Flutter Demo Home Page'),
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

  final sessionOptions = OrtSessionOptions();
  static const assetFileName = 'assets/xor.onnx';
  late OrtSession session;

  @override
  void initState() {
    super.initState();
    _initializeModel();
  }

  Future<void> _initializeModel() async {
    // Try GPU, fallback to CPU
    sessionOptions.appendDefaultProviders();

    final rawAssetFile = await rootBundle.load(assetFileName);
    final bytes = rawAssetFile.buffer.asUint8List();

    // IMPORTANT: must use async constructor
    session = await OrtSession.fromBuffer(bytes, sessionOptions);
    print("ONNX model loaded successfully!");
  }

  Future<void> _runInference(List<double> data) async {
  // Convert to Float32List (required by ONNX)
  final inputData = Float32List.fromList(data.map((e) => e.toDouble()).toList());

  final shape = [1, 2]; // XOR expects 2 inputs

  final inputTensor = OrtValueTensor.createTensorWithDataList(inputData, shape);
  final inputs = {'input': inputTensor};

  final runOptions = OrtRunOptions();

  final outputs = await session.runAsync(runOptions, inputs);

  for (var out in outputs!) {
    print("Output: ${out!.value}");
    out.release();
  }

  inputTensor.release();
  runOptions.release();
}


  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: CameraMacOSView(
        key: cameraKey,
        fit: BoxFit.fill,
        cameraMode: CameraMacOSMode.photo,
        onCameraInizialized: (CameraMacOSController controller) {
          setState(() {
            macOSController = controller;
          });
        },
      ),
      floatingActionButton: FloatingActionButton(
        onPressed: () async {
          // Example XOR inputs
          // Try [0,1] → expect ~1
          await _runInference([0, 1]);
        },
        tooltip: 'Run Inference',
        child: const Icon(Icons.play_arrow),
      ),
    );
  }
}
