import 'dart:io';

import 'package:image/image.dart' as img;

/// Decodes the selected reference without assuming the picker returned JPEG.
Future<img.Image> loadReferenceImage(String path) async {
  final image = img.decodeImage(await File(path).readAsBytes());
  if (image == null) {
    throw FormatException('Could not decode the reference image: $path');
  }
  return image;
}
