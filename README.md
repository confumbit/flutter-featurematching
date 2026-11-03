# Flutter Feature Matching

Match reference images against photos or camera frames using OpenCV, with matched feature coordinates and a similarity score. Native C++ processing runs through Dart FFI in a background isolate on Android (SDK 24+) and iOS (11.0+).

This package is a fork of [flutter_pixelmatching](https://github.com/lowapple/flutter_pixelmatching), created by **Junseo Youn (lowapple)**. The original Flutter/OpenCV implementation is his work; this fork contains modifications by [confumbit](https://github.com/confumbit) (Heatblast0044).

## What's new in this fork

- Matched feature coordinates in both the reference and query images, with RANSAC outlier filtering for the best matching reference.
- Multiple reference images, identified by their registration index.
- Structured `ObjectMatching` results containing feature pairs, match counts, and confidence scores.

**API change:** `similarity()` now returns `Future<List<ObjectMatching>>`, replacing the original `double` similarity value and the intermediate fork's raw coordinate string. The package name is `flutter_featurematching`; the entry point and class retain their original names: `flutter_pixelmatching.dart` and `PixelMatching`.

## Get started

```sh
flutter pub add flutter_featurematching
```

Both `initialize(image: ...)` and `similarity(...)` accept encoded JPEG/PNG bytes (`Uint8List`), an `Image` from `package:image`, or a `CameraImage` from `package:camera`.

### Quick start

```dart
import 'dart:typed_data';
import 'package:flutter_featurematching/flutter_pixelmatching.dart';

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

| Camera format | Android | iOS |
| --- | --- | --- |
| `yuv420` | Yes | Yes |
| `jpeg` | Yes | Yes |
| `bgra8888` | No | Yes |
| `nv21` | No | No |

For iOS archive symbol errors, set **Runner → Build Settings → Strip Style → Non-Global Symbols**. Android bundles `libopencv_java4.so`, which may conflict with other plugins that bundle OpenCV.

## License

[MIT](LICENSE). Original copyright © 2023 lowapple; the original license and attribution are retained.
