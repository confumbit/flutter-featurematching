# Flutter Feature Matching

Match reference images against photos or camera frames using OpenCV, with matched feature coordinates and a similarity score. Native C++ processing runs through Dart FFI in a background isolate on Android (SDK 24+) and iOS (11.0+).

This package is a fork of [flutter_pixelmatching](https://github.com/lowapple/flutter_pixelmatching), created by **Junseo Youn (lowapple)**. This fork is by [confumbit](https://github.com/confumbit).

## What's new in this fork

- Access to matched feature coordinates in both the reference and query images, including the RANSAC inlier pairs for the best matching reference. The original package returned only a similarity score.
- Multiple reference images, identified by their registration index.
- Structured `ObjectMatching` results containing feature pairs, match counts, and confidence scores.

**API change:** `similarity()` now returns `Future<List<ObjectMatching>>`, replacing the original `double` similarity value. Import `package:flutter_featurematching/flutter_featurematching.dart` and use `PixelMatching`. The original `flutter_pixelmatching.dart` entry point remains available for compatibility.

## Demo

Live matching demo and a sample result:

<p>
  <img src="https://github.com/user-attachments/assets/e31c63f9-269f-40f2-b342-e76fea2ab89b" alt="Animated demo of live feature matching" width="280">
  <img src="https://github.com/user-attachments/assets/9ffc7e94-9bf5-407e-9f1d-3c38ca80058d" alt="Sample feature matching result with matched points" width="280">
</p>

[Watch the original video](demo.mp4).

## Get started

```sh
flutter pub add flutter_featurematching
```

Both `initialize(image: ...)` and `similarity(...)` accept encoded JPEG/PNG bytes (`Uint8List`), an `Image` from `package:image`, or a `CameraImage` from `package:camera`.

### Quick start

```dart
import 'dart:typed_data';
import 'package:flutter_featurematching/flutter_featurematching.dart';

Future<void> compareImages(Uint8List reference, Uint8List query) async {
  final matching = PixelMatching();
  try {
    if (!await matching.initialize(image: reference)) {
      throw StateError('Could not extract enough reference features.');
    }

    final List<ObjectMatching> results = await matching.similarity(query);
    if (results.isEmpty) return; // No successful comparison.

    final best = results.first;
    print('Reference ${best.imageIndex}: ${best.confidenceRate}');
    print('${best.matchesNumber} feature matches');
    for (final pair in best.matches) {
      print('Reference: ${pair.train}, query: ${pair.query}');
    }
  } finally {
    matching.dispose();
  }
}
```

To register more references, call and await `initialize(image: ...)` for each image before querying. References accumulate in registration order, starting at index `0`. Use one active `PixelMatching` instance: the native processor is shared. Call `dispose()` when finished to release it and the worker isolate.

For camera streams, pass each `CameraImage` to `similarity()` after initialization. Wait for a comparison to finish before submitting the next frame.

See the [example app](example/README.md) for selecting multiple references and displaying live feature matches.

## Results and API

| Member | Meaning |
| --- | --- |
| `ObjectMatching.imageIndex` | Zero-based reference registration index. The reference with the most accepted feature matches is returned first. |
| `ObjectMatching.confidenceRate` | Image similarity score, nominally 0–1, attached to the first result; other reference entries currently use `0`. This is not a calibrated probability. |
| `ObjectMatching.matches` | List of `Match` feature pairs. The first result contains RANSAC inliers; other references contain unfiltered feature matches. |
| `ObjectMatching.matchesNumber` | Number of returned feature pairs (`matches.length`). |
| `Match.train` / `Match.query` | Reference/query coordinates as Flutter `Offset` values, normalized to 0–1. |

Coordinates refer to the internally resized, centered, **256 × 256 padded images**. Account for that padding when drawing matches over an original image or camera preview.

`getStateCode()` returns a `PixelMatchingState`. `isInitialized` indicates worker readiness; check the boolean returned by `initialize()` to confirm reference registration. `getMarkerQueryDifferenceImage()` returns an optional diagnostic `Image`. The legacy `setQuery()` method is deprecated; use `similarity()`.

## How it works

Images are converted to grayscale and resized with their aspect ratio preserved. OpenCV extracts features using **SIFT on Android** and **KAZE on iOS**, then uses FLANN matching and a ratio test. The reference with the most accepted matches supplies a RANSAC homography to align the query and filter outliers. Contrast equalization and normalized template correlation produce the similarity score. Algorithms are configured in native code, with no Dart API to switch them.

## Platform notes

Android and iOS only; web and desktop are not supported.

### iOS

Set your app's deployment target to **iOS 11.0 or later**. If an Xcode archive reports missing native FFI symbols, open `ios/Runner.xcworkspace`, select the **Runner target → Build Settings → Strip Style**, and change **All Symbols** to **Non-Global Symbols** for the configuration used to archive.

### Android

Set your app's `minSdkVersion` to **24 or later**. The package bundles `libopencv_java4.so` for `armeabi-v7a`, `arm64-v8a`, and `x86_64`. Other plugins bundling OpenCV may introduce duplicate libraries or version conflicts; check their compatibility when combining them.

### Camera input

Configure camera permissions in your app: `NSCameraUsageDescription` in the iOS `Info.plist` and `android.permission.CAMERA` in the Android manifest. Camera capture and permission handling belong to your app and its camera plugin; this package processes the frames you supply.

| Camera format | Android | iOS |
| --- | --- | --- |
| `yuv420` | Yes | Yes |
| `jpeg` | Yes | Yes |
| `bgra8888` | No | Yes |
| `nv21` | No | No |

Choose a supported camera stream format explicitly; `nv21` and unknown formats are rejected. The original package added `yuv420` support to work around issues with JPEG camera streams.

## License

[MIT](LICENSE). Original copyright © 2023 lowapple; modifications copyright © 2024–2026 confumbit. The original license and attribution are retained.
