import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import 'match_image.dart';
import 'select_image.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  List<CameraDescription> cameras = [];
  String? cameraError;
  try {
    cameras = await availableCameras();
  } catch (error) {
    cameraError = 'Could not access the cameras: $error';
  }
  runApp(MyApp(cameras: cameras, cameraError: cameraError));
}

class MyApp extends StatelessWidget {
  const MyApp({required this.cameras, this.cameraError, super.key});

  final List<CameraDescription> cameras;
  final String? cameraError;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Feature matching example',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
        useMaterial3: true,
      ),
      home: const SelectImage(),
      onGenerateRoute: (settings) {
        if (settings.name != '/matching') return null;
        return MaterialPageRoute<void>(
          builder: (_) => MatchImage(
            cameras: cameras,
            arguments: settings.arguments! as Map<String, dynamic>,
            cameraError: cameraError,
          ),
        );
      },
    );
  }
}
