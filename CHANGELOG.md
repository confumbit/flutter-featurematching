## 4.0.2

* Expand the quick start, camera example, and public API documentation.
* Explain reference storage, coordinate mapping, and multi-reference score limitations.
* Update the package description. No runtime changes.

## 4.0.1

* [Update] Add explicit object types to isolate message handlers.

## 4.0.0

* [Breaking] Require Dart 3.12.0 and Flutter 3.44.0 or newer.
* [Update] Upgrade the camera dependency to 0.12.2.

## 3.0.0

* [Breaking] Require Dart 3.4.0 and Flutter 3.19.0 or newer.
* [Update] Upgrade camera, FFI generator, and lint dependencies.
* [Update] Modernize Android Gradle, Java, compile SDK, and NDK configuration.

## 2.0.2

* [Fix] Use publicly accessible GIF and screenshot URLs in the README.

## 2.0.0

* [Breaking] Rename the fork to `flutter_featurematching`; add the `flutter_featurematching.dart` entry point while retaining `flutter_pixelmatching.dart` and the `PixelMatching` class for compatibility.
* [Breaking] Return `List<ObjectMatching>` from `similarity()` and the deprecated `setQuery()` method instead of a scalar score or raw coordinate string.
* [Feature] Register multiple reference images and identify results by their zero-based reference index.
* [Feature] Expose normalized reference/query feature coordinates, match counts, and a similarity score for the best matching reference.
* [Feature] Return RANSAC inlier coordinates for the best matching reference.
* [Fix] Point FFI generation at the YUV-to-RGB header.
* [Update] Document the fork, API, setup requirements, and original creator attribution.
* [Update] Refresh package and iOS pod metadata, and remove the unused `image_picker` runtime dependency.
* [Update] Replace the example with the multi-reference camera app, with JPEG/PNG reference loading and coordinated initialization and cleanup.

## 1.0.0
* [Feature] Add a binding to change the Yuv420_888 image format to RGB format
* [Fix] Fixed return value false on initialize call after initialization
* [Fix] Fixed data loss due to CROP during internal image processing
* [Update] Update plugin interface
* [Update] Update plugin demo application

## 0.1.6
* [Fix] Fixed to not build the x86 version. Flutter Android does not generate x86 release.

## 0.1.5
* [Fix] Fixed Android build .so file merging errors
* [Update] Revised installation method and updated related information

## 0.1.4
* [Fix] Fixed iOS builds failing to call native method due to symbolic link error

## 0.1.3
* [Update] Embed the OpenCV include file directly inside the plugin because it was inconvenient to install the plugin using an existing script
* [Update] Converted internal example text to English

## 0.1.2

* [Fix] Remove unused variables and update preparations for package uploads
## 0.1.1

* [Fix] Fixed a memory leak on some devices

## 0.1.0

* [New] Added plugin basic similarity and marker and query functionality
