# Feature matching example

Uses the package in the parent directory; no bundled plugin copy is required. Migrated from [confumbit/sift-flutter](https://github.com/confumbit/sift-flutter).

From this directory, run:

```sh
flutter pub get
flutter run
```

Use an Android device (SDK 24+) or iOS device (12.0+, required by the example's camera/image-picker dependencies). Runner is configured with **Strip Style → Non-Global Symbols** for native FFI symbols.

1. Select one or more reference images using **gallery** or **camera**. JPEG and PNG references are supported.
2. Press **next** to register the references and start live camera matching.
3. View the matched feature dots, displayed reference, confidence score, and processing time. Return to the selection screen to choose more images.

Dot colors distinguish matches from different **reference (train) images**—the selected images against which the camera stream is matched. Each reference's result gets one color, shared by its camera and reference dots. Colors cycle through red, yellow, green, blue, and indigo in result order. Because result order can change between frames, a reference's color is not fixed; colors repeat when there are more than five results.

The source app's overlay calculations and FPS selector are retained. The FPS selection is passed to the matching screen but currently does not throttle processing; frames arriving during a comparison are skipped.

Run `flutter test` for reference decoding and selection-screen checks. Camera capture and native matching require device testing.
