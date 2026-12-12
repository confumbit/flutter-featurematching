# Flutter Feature Matching

[![pub.dev](https://img.shields.io/pub/v/flutter_featurematching.svg)](https://pub.dev/packages/flutter_featurematching)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/confumbit/flutter-featurematching/blob/main/LICENSE)

Find a book cover, poster, or product label in a photo or live camera frame. Register one or more **reference images**, then pass in a **query**. OpenCV finds corresponding points in both images so you can identify the reference and draw the matches in your Flutter app.

[Quick start](#quick-start) · [Reference database](#reference-database) · [Camera](#camera) · [Coordinates](#coordinates) · [API reference](#api-reference) · [Example app](https://github.com/confumbit/flutter-featurematching/tree/main/example)

<p>
  <img src="https://i.ibb.co/HLFz0KKY/693754150-e31c63f9-269f-40f2-b342-e76fea2ab89b.gif" alt="Live camera demo showing feature matches as the camera moves" width="240">
  <img src="https://i.ibb.co/pBWDNYwP/693754917-9ffc7e94-9bf5-407e-9f1d-3c38ca80058d.jpg" alt="Matched points on the reference image and camera preview" width="240">
</p>

## Quick start

Use **Flutter 3.44+** with **Dart 3.12 to <4.0** on **Android API 24+** or **iOS 13+**. The plugin podspec declares iOS 11, but the dependency on [camera 0.12.2](https://pub.dev/packages/camera/versions/0.12.2) raises the supported app target to 13. Web and desktop are unsupported.

```sh
flutter pub add flutter_featurematching
```

### Compare two photos

Start with a clear, detailed reference and a second photo of the same object. Pass the JPEG or PNG file bytes to this function. For example, use `await file.readAsBytes()` for each file. No camera setup is needed for this comparison.

```dart
import 'dart:typed_data';
import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_featurematching/flutter_featurematching.dart';

Future<ObjectMatching?> comparePhotos(
  Uint8List reference,
  Uint8List photo,
) async {
  final matcher = PixelMatching();
  try {
    if (!await matcher.initialize(image: reference)) {
      throw StateError('Try a sharper reference with more detail.');
    }

    final results = await matcher.similarity(photo);
    if (results.isEmpty) return null;

    final best = results.first;
    debugPrint('Found ${best.matchesNumber} pairs, score ${best.confidenceRate}');
    for (final pair in best.matches) {
      debugPrint('${pair.train} in the reference → ${pair.query} in the photo');
    }
    return best;
  } finally {
    matcher.dispose();
  }
}
```

A `null` return from this helper means the comparison produced no usable match. For a stream or a batch of photos, keep the matcher open and reuse the registered references across queries.

## Reference database

The database is an **ordered collection in native memory**. Each call to `initialize` extracts keypoints and descriptors for one reference and appends them to the collection. Queries search the whole collection. There is no database server, file format, or persistence layer to configure.

| Task | How to do it |
| --- | --- |
| Build a collection | Use one active `PixelMatching` instance. All instances share one native processor. Await registrations one at a time. |
| Identify a result | Keep your IDs in registration order. `imageIndex` starts at zero and stays tied to that order even when the winner changes. |
| Handle a failed registration | Stop and dispose of the session. Native code can allocate a slot before returning `false`, so skipping that item can misalign your IDs. Rebuild with valid images. |
| Replace, remove, or clear | End the session and register the desired set in a new session. There is no individual update, delete, count, or list method. |
| Restore after restart | Store IDs and original images or paths in your app. Register them again in the same order. The package cannot save or reload descriptors. |

### Match a catalog by ID

This helper takes an ordered map of IDs to encoded images. If you register `cover` and then `poster`, a winning `imageIndex` of `1` means `poster`, even though it appears at `results.first`.

```dart
import 'dart:typed_data';
import 'package:flutter_featurematching/flutter_featurematching.dart';

Future<String?> identify(
  Map<String, Uint8List> catalog,
  Uint8List photo,
) async {
  if (catalog.isEmpty) return null;
  final matcher = PixelMatching();
  final ids = <String>[];
  try {
    for (final entry in catalog.entries) {
      if (!await matcher.initialize(image: entry.value)) {
        throw StateError('Could not register ${entry.key}');
      }
      ids.add(entry.key);
    }
    final results = await matcher.similarity(photo);
    return results.isEmpty ? null : ids[results.first.imageIndex];
  } finally {
    matcher.dispose();
  }
}
```

### Read the results

- **Empty list** means the comparison failed. The leading reference needs at least five feature pairs after the ratio test, and the matcher must be able to align the images.
- **First result** identifies the reference with the most pairs before geometric filtering. Ties favor the earlier registration. Its `matches` contain only pairs consistent with the estimated perspective transform (RANSAC inliers).
- **Remaining results** follow registration order with the winner omitted. They have a score of `0` and may contain only a subset of their unverified pairs. Avoid sorting by `matchesNumber` because only the winner receives geometric filtering.

> **Multi-reference score limitation**
>
> The native code aligns the query using the winning reference but computes correlation against the **last registered image**. When these differ, the first score can describe the wrong comparison. Use `results.first.imageIndex` to identify the candidate. For a score specific to one image, register only that reference. The nominal 0–1 score is a similarity measure, not a probability.

## Camera

Use a saved JPEG or PNG as the reference. Pass live `CameraImage` frames directly to `similarity`. The current `initialize` implementation has an inverted debug assertion for successfully converted camera frames, so use encoded bytes or a decoded `Image` for registration.

1. Add `camera` as a direct dependency if you import it. Configure [camera permissions](https://pub.dev/packages/camera#setup) in your app, including `android.permission.CAMERA` on Android and the camera and microphone usage descriptions in the iOS `Info.plist`.
2. Register all references before starting the stream. Request a supported `ImageFormatGroup` when creating your camera controller.
3. Allow one comparison at a time. Skip incoming frames while busy and clear the busy flag in `finally`. Stop the stream and let the pending comparison finish before disposing of the matcher.

| Frame format | Android | iOS |
| --- | --- | --- |
| `yuv420` | Recommended | Only with three compatible planes |
| `bgra8888` | Unsupported | Recommended |
| `jpeg` | If supplied by the camera | If supplied by the camera |
| `nv21`, `unknown` | Unsupported | Unsupported |

The YUV converter reads three planes and requires the second plane’s `bytesPerPixel`. Check the actual frame layout on the device. See the [working stream handler](https://github.com/confumbit/flutter-featurematching/blob/main/example/lib/match_image.dart) for startup, frame skipping, and cleanup.

## Coordinates

Each `Match` links `train` on the reference to `query` on the input photo or frame. Both are Flutter `Offset` values normalized to a **256 × 256 square**, with the origin at the top left. OpenCV scales each image to fit and centers it with padding.

For example, a 640 × 480 photo becomes 256 × 192 with 32 pixels above and below. Its top edge is at `dy = 0.125`. Remove the padding before drawing on the original photo.

```dart
import 'dart:ui';

Offset originalPixels(Offset point, int width, int height) {
  final longest = width > height ? width : height;
  final w = (256 * width / longest).round();
  final h = (256 * height / longest).round();
  final left = (256 - w) ~/ 2;
  final top = (256 - h) ~/ 2;
  return Offset(
    (point.dx * 256 - left) * width / w,
    (point.dy * 256 - top) * height / h,
  );
}
```

Use the reference dimensions for `pair.train` and the frame dimensions for `pair.query`. Then apply the same scaling, cropping, rotation, and mirroring as your preview widget.

## API reference

Import `package:flutter_featurematching/flutter_featurematching.dart`. The compatibility entry point `package:flutter_featurematching/flutter_pixelmatching.dart` exports the same API. See also the [generated Dart documentation](https://pub.dev/documentation/flutter_featurematching/latest/).

### PixelMatching

| Signature | Behavior |
| --- | --- |
| `PixelMatching()` | Creates a Dart handle. The first registration starts the worker isolate. |
| `Future<bool> initialize({required dynamic image})` | Appends one reference. Check the returned boolean before querying. |
| `bool get isInitialized` | Reports worker readiness. Registration can still fail. |
| `Future<List<ObjectMatching>> similarity(dynamic query)` | Compares one input with all references. Check `isEmpty` before reading `first`. |
| `Future<PixelMatchingState> getStateCode()` | Reports processor state. Returns `notInitialized` before worker startup. |
| `Future<Image?> getMarkerQueryDifferenceImage()` | After comparison, returns the last registered image, unaligned query, and thresholded absolute difference side by side, or `null` when unavailable. |
| `void dispose()` | Starts asynchronous cleanup of the shared processor and worker. Call once after pending work finishes. It returns no awaitable future. |
| `Future<List<ObjectMatching>> setQuery(String imageType, Uint8List image, int width, int height, {int rotation = 0})` | Deprecated. Legacy input types are `jpeg` and `bgra8888`. Prefer `similarity`. |

Both image arguments accept encoded `Uint8List` bytes (JPEG/PNG), an `Image` from [package:image](https://pub.dev/packages/image) (encoded internally as JPEG), or a `CameraImage` with the [limitations above](#camera). The diagnostic image also uses `package:image`. Pass valid image data, as invalid bytes or unsupported formats can fail before a result is returned.

### Result types

| Constructor or member | Meaning |
| --- | --- |
| `ObjectMatching(int imageIndex, double confidenceRate, List<Match> matches)` | Creates a result for one reference. |
| `int imageIndex` | Zero-based reference index. |
| `double confidenceRate` | Correlation score on the first result only. See [score limitations](#read-the-results). |
| `List<Match> matches` | Returned feature pairs for this reference. |
| `int get matchesNumber` | Current length of `matches`. |
| `Match({required Offset train, required Offset query})` | Creates a pair of corresponding points. |
| `Offset train` | Normalized reference point. |
| `Offset query` | Normalized query point. |

### PixelMatchingState

| Value | Meaning |
| --- | --- |
| `notInitialized` | Worker or processor unavailable. |
| `noMarker` | Waiting for reference registration. |
| `noQuery` | Ready for a query, including after a comparison. |
| `processing` | Native processing in progress. |

### Conversion helper

`Uint8List? cameraImageToQuery(PixelMatchingBindings native, CameraImage cameraImage)` converts a supported frame to JPEG bytes or passes through JPEG data. Unsupported platforms and formats throw. The bindings type is internal and is not re-exported. Apps can pass the frame directly to `similarity`.

## How matching works

A background isolate calls native C++ through Dart FFI. OpenCV converts images to grayscale, resizes and pads them, then extracts **SIFT** features on Android or **KAZE** features on iOS. FLANN searches for nearby descriptors. A ratio test (0.65) rejects ambiguous pairs. RANSAC estimates a homography for the leading reference. Contrast equalization and normalized template correlation produce the score. Detector choice and thresholds are fixed in native code.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Registration returns `false` | A reference needs at least four descriptors. Try a sharp, evenly lit image with distinct corners and texture. |
| Frequent empty results | Move closer, reduce glare, and keep the reference surface visible. Test with the same photo as both inputs first. |
| Dots drift near the edges | Check [padding and preview transforms](#coordinates) separately for each image. |
| Android OpenCV build error | Check for conflicting copies of `libopencv_java4.so`. Supported ABIs are `armeabi-v7a`, `arm64-v8a`, and `x86_64`. For a Git checkout, follow the [native setup steps](https://github.com/confumbit/flutter-featurematching/tree/main/example#run-from-a-git-checkout). |
| iOS archive loses FFI symbols | Open `ios/Runner.xcworkspace`. Under **Runner → Build Settings → Strip Style**, select **Non-Global Symbols** for the archive configuration. |

## Credits and migration

**Junseo Youn (lowapple)** created [flutter_pixelmatching](https://github.com/lowapple/flutter_pixelmatching), including YUV420 support to work around JPEG stream issues. [confumbit](https://github.com/confumbit) created this fork.

The original package returned a single similarity score. This fork adds multiple references identified by registration index, matched coordinates in both images, RANSAC inlier pairs for the winning reference, and structured `ObjectMatching` results with match counts and scores. When migrating, keep `PixelMatching` and update callers of `similarity()` to handle `Future<List<ObjectMatching>>` instead of `double`.

[MIT license](https://github.com/confumbit/flutter-featurematching/blob/main/LICENSE) · Original copyright © 2023 lowapple · Modifications © 2024–2026 confumbit

[Changelog](https://pub.dev/packages/flutter_featurematching/changelog) · [Report an issue](https://github.com/confumbit/flutter-featurematching/issues)
