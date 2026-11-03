import 'dart:io';

class CameraAspectRatio {
  final _low = {"ios": 352 / 288, "android": 320 / 240};
  final _medium = {"ios": 640 / 480, "android": 720 / 480};
  final _high = {"ios": 1280 / 720, "android": 1280 / 720};

  double get low {
    if (Platform.isAndroid) {
      return _low["android"]!;
    } else if (Platform.isIOS) {
      return _low["ios"]!;
    }
    return 1.0;
  }

  double get medium {
    if (Platform.isAndroid) {
      return _medium["android"]!;
    } else if (Platform.isIOS) {
      return _medium["ios"]!;
    }
    return 1.0;
  }

  double get high {
    if (Platform.isAndroid) {
      return _high["android"]!;
    } else if (Platform.isIOS) {
      return _high["ios"]!;
    }
    return 1.0;
  }
}
