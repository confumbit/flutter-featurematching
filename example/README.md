# Live feature matching example

Choose one or more reference images, point the camera at an object, and see corresponding points on the photo and live preview. This app was migrated from [confumbit/sift-flutter](https://github.com/confumbit/sift-flutter). It uses the [parent package](../README.md) through a local path dependency.

## Run from a Git checkout

Use Flutter 3.44+ and Dart 3.12 to <4.0 with a physical Android API 24+ or iOS 13+ device. The following native setup applies to a fresh clone. Apps using the published package can follow the [quick start](../README.md#quick-start).

**Android** — The repository ignores the OpenCV headers and shared libraries. Download the [OpenCV 4.5.4 Android SDK](https://sourceforge.net/projects/opencvlibrary/files/4.5.4/opencv-4.5.4-android-sdk.zip/download) and extract it. Copy the following paths relative to the repository root.

| From `OpenCV-android-sdk/sdk/native/` | Destination |
| --- | --- |
| `jni/include/opencv2/` | `include/opencv2/` |
| `libs/<abi>/libopencv_java4.so` | `android/src/main/jniLibs/<abi>/libopencv_java4.so` |

Repeat the library copy for `arm64-v8a`, `armeabi-v7a`, and `x86_64`. The plugin build uses Java 17, Android compile SDK 36, and NDK `28.0.12433566`.

**iOS** — On macOS, copy the repository’s `src/` directory to `ios/Classes/src/` so CocoaPods can compile the native sources. The [sync script](../scripts/setup_ios.sh) replaces that destination. The plugin podspec pulls in OpenCV. The example currently declares iOS 12.0, so set both the [Podfile](ios/Podfile) platform and Runner deployment target to at least 13.0 for the camera dependency. Runner already uses **Strip Style → Non-Global Symbols**.

From the repository root, run

```sh
flutter pub get
cd example
flutter pub get
flutter run
```

## Try a book cover

1. Tap **gallery** to choose a JPEG or PNG of a detailed book cover, or tap **camera** to photograph it. Repeat to add more references.
2. Tap **next** and allow camera access. Hold the book in view, then tilt it slightly and watch the matching points move.
3. Check the displayed reference, confidence, and processing time. Go back to select a different set.

## Read the overlay

Each result gets one color for both its reference and camera dots. Colors cycle through red, yellow, green, blue, and indigo in result order. A reference can change color between frames. Colors repeat after five results.

The demo retains the original overlay calculations and displays the reference with the largest **returned** pair count. That can differ from the package’s first result, which is chosen **before** geometric filtering. A secondary result displays zero confidence. The overlay combines dots from multiple references on one displayed image. Start with one reference to inspect alignment and the score. See [how to interpret results](../README.md#read-the-results).

## Explore the code

- [select_image.dart](lib/select_image.dart) collects reference paths in selection order.
- [reference_image.dart](lib/reference_image.dart) decodes each selected file.
- [match_image.dart](lib/match_image.dart) registers references, starts the stream, and cleans up. It skips frames during comparisons. The FPS selector remains commented out.
- [marker_dot.dart](lib/marker_dot.dart) and [query_dot.dart](lib/query_dot.dart) draw the two sets of points.

Run `flutter test` from `example/` for decoding and selection-screen checks. Verify camera capture and native matching on a device.
