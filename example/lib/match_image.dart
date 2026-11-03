import 'dart:async';
import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_featurematching/flutter_featurematching.dart';

import 'camera_aspect_ration.dart';
import 'marker_dot.dart';
import 'query_dot.dart';
import 'reference_image.dart';

class MatchImage extends StatefulWidget {
  const MatchImage({
    required this.cameras,
    required this.arguments,
    this.cameraError,
    super.key,
  });

  final List<CameraDescription> cameras;
  final Map<String, dynamic> arguments;
  final String? cameraError;

  @override
  State<MatchImage> createState() => _MatchImageState();
}

class _MatchImageState extends State<MatchImage> {
  CameraController? _controller;
  PixelMatching? _matching;
  late final Future<void> _initialization;
  Future<void>? _comparison;
  Future<void>? _release;
  bool _ready = false;
  bool _closing = false;
  String? _error;
  int displayedImageIndex = 0;
  List<Widget> markerDots = [];
  List<Widget> queryDots = [];
  double confidenceRate = 0;
  int processingTime = 0;

  List<List<Widget>> _buildDots(List<ObjectMatching> objectMatchings) {
    int i = 0;
    List<Widget> bufferMarkerDots = [];
    List<Widget> bufferQueryDots = [];

    List<Color> colors = [
      Colors.red,
      Colors.yellow,
      Colors.green,
      Colors.blue,
      Colors.indigo,
    ];

    int currentColor = 0;
    for (var matching in objectMatchings) {
      for (var match in matching.matches) {
        // the original image that we compare the camera feed to
        bufferMarkerDots.add(MarkerDot(
          x: match.train.dx,
          y: match.train.dy,
          color: colors[currentColor],
          label: i.toString(),
          mrkAspectRatio:
              widget.arguments["height"] / widget.arguments["width"],
          qryAspectRatio: CameraAspectRatio().low,
        ));
        // the camera feed images
        bufferQueryDots.add(QueryDot(
          x: match.query.dx,
          y: match.query.dy,
          color: colors[currentColor],
          label: i.toString(),
          qryAspectRatio: CameraAspectRatio().low,
        ));
        ++i;
      }
      currentColor++;
      currentColor = currentColor % colors.length;
    }

    return [bufferQueryDots, bufferMarkerDots];
  }

  @override
  void initState() {
    super.initState();
    _initialization = _initialize();
    unawaited(_initialization.then((_) {
      if (_error != null) unawaited(_close());
    }));
  }

  Future<void> _initialize() async {
    try {
      if (widget.cameraError != null) throw StateError(widget.cameraError!);
      if (widget.cameras.isEmpty) throw StateError('No camera is available.');
      final paths = widget.arguments['imgUrls'] as List<String>;
      if (paths.isEmpty) {
        throw StateError('Select at least one reference image.');
      }

      final matching = PixelMatching();
      _matching = matching;
      for (final path in paths) {
        final reference = await loadReferenceImage(path);
        if (_closing || !mounted) return;
        final registered = await matching.initialize(image: reference);
        if (_closing || !mounted) return;
        if (!registered) {
          throw StateError('Could not extract enough features from $path');
        }
      }

      final controller = CameraController(
        widget.cameras.first,
        ResolutionPreset.low,
        enableAudio: false,
        imageFormatGroup: Platform.isAndroid
            ? ImageFormatGroup.yuv420
            : ImageFormatGroup.bgra8888,
      );
      _controller = controller;
      await controller.initialize();
      if (_closing || !mounted) return;
      await controller.startImageStream(handleCameraStream);
      if (_closing || !mounted) return;
      setState(() => _ready = true);
    } catch (error) {
      if (_closing || !mounted) return;
      setState(() => _error = 'Could not start feature matching: $error');
    }
  }

  void handleCameraStream(CameraImage image) {
    if (!_ready || _closing || _comparison != null) return;
    final comparison = _compareFrame(image);
    _comparison = comparison;
    unawaited(comparison.whenComplete(() => _comparison = null));
  }

  Future<void> _compareFrame(CameraImage image) async {
    final timer = Stopwatch()..start();
    try {
      final objectMatchings = await _matching!.similarity(image);
      if (_closing || !mounted) return;
      setState(() {
        processingTime = timer.elapsedMilliseconds;
        if (objectMatchings.isEmpty) {
          confidenceRate = 0;
          markerDots = [];
          queryDots = [];
          return;
        }
        // Keep the source app's reference selection and overlay behavior.
        ObjectMatching primaryMatching = objectMatchings.first;
        int maxMatches = 0;
        for (final object in objectMatchings) {
          if (object.matchesNumber > maxMatches) {
            maxMatches = object.matchesNumber;
            primaryMatching = object;
          }
        }
        displayedImageIndex = primaryMatching.imageIndex;
        confidenceRate = primaryMatching.confidenceRate;
        final dots = _buildDots(objectMatchings);
        queryDots = dots[0];
        markerDots = dots[1];
      });
    } catch (error) {
      if (_closing || !mounted) return;
      setState(() {
        _ready = false;
        _error = 'Could not compare the camera frame: $error';
      });
      unawaited(_close());
    }
  }

  Future<void> _close() => _release ??= _releaseResources();

  Future<void> _releaseResources() async {
    _closing = true;
    _ready = false;
    // Initialization may still be registering a reference or opening the camera.
    await _initialization;
    final controller = _controller;
    try {
      if (controller != null && controller.value.isStreamingImages) {
        await controller.stopImageStream();
      }
    } catch (error) {
      debugPrint('Could not stop the camera stream: $error');
    }
    // Finish the native request before releasing its buffers and processor.
    await _comparison;
    try {
      await controller?.dispose();
    } catch (error) {
      debugPrint('Could not release the camera: $error');
    } finally {
      _matching?.dispose();
    }
  }

  @override
  void dispose() {
    unawaited(_close());
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    if (_error != null || !_ready || controller == null) {
      return Scaffold(
        appBar: AppBar(title: const Text('Feature matching')),
        body: Center(
          child: _error != null
              ? Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(_error!),
                )
              : const CircularProgressIndicator(),
        ),
      );
    }

    double qryHeight =
        MediaQuery.of(context).size.width * CameraAspectRatio().low;

    return Scaffold(
      body: Center(
        child: Column(
          children: [
            Stack(children: [
              CameraPreview(controller),
              ...queryDots,
              Container(
                margin: EdgeInsets.only(top: qryHeight, left: 0),
                height: MediaQuery.of(context).size.height - qryHeight,
                child: Image.file(
                  File(widget.arguments['imgUrls'][displayedImageIndex]),
                  fit: BoxFit.fitHeight,
                ),
              ),
              ...markerDots,
              Container(
                margin: EdgeInsets.only(
                    top: qryHeight + 10,
                    left: MediaQuery.of(context).size.width - 70),
                child: Text('confidence: $confidenceRate'),
              ),
              Container(
                margin: EdgeInsets.only(
                    top: qryHeight + 50,
                    left: MediaQuery.of(context).size.width - 70),
                child: Text('processing time (single run of matching algorithm): ${processingTime}ms'),
              ),
            ]),
          ],
        ),
      ),
    );
  }
}
