import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:sift_test_app/main.dart';
import 'package:sift_test_app/match_image.dart';
import 'package:sift_test_app/reference_image.dart';

void main() {
  testWidgets('Reference selection keeps the FPS selector', (tester) async {
    await tester.pumpWidget(const MyApp(cameras: []));

    expect(find.text('image not yet selected'), findsOneWidget);
    expect(find.text('gallery'), findsOneWidget);
    expect(find.text('camera'), findsOneWidget);
    expect(
        tester
            .widget<ElevatedButton>(find.widgetWithText(
              ElevatedButton,
              'next',
            ))
            .onPressed,
        isNull);

    final selector = find.byType(DropdownButton<String>);
    expect(tester.widget<DropdownButton<String>>(selector).value, '8');
    await tester.tap(selector);
    await tester.pumpAndSettle();
    await tester.tap(find.text('15').last);
    await tester.pumpAndSettle();
    expect(tester.widget<DropdownButton<String>>(selector).value, '15');
  });

  testWidgets('Missing camera shows an error without starting native matching',
      (tester) async {
    await tester.pumpWidget(const MaterialApp(
      home: MatchImage(
        cameras: [],
        arguments: {'imgUrls': <String>[]},
      ),
    ));
    await tester.pumpAndSettle();

    expect(find.textContaining('No camera is available'), findsOneWidget);
    expect(find.byType(CircularProgressIndicator), findsNothing);
    await tester.pumpWidget(const SizedBox());
    await tester.pump();
    expect(tester.takeException(), isNull);
  });

  group('Reference image loading', () {
    late Directory directory;
    setUp(() async {
      directory = await Directory.systemTemp.createTemp('feature_reference_');
    });
    tearDown(() async {
      await for (final file in directory.list()) {
        await file.delete();
      }
      await directory.delete();
    });

    for (final format in ['png', 'jpg']) {
      test('Accepts $format references', () async {
        final image = img.Image(width: 16, height: 12);
        final bytes =
            format == 'png' ? img.encodePng(image) : img.encodeJpg(image);
        final file = File('${directory.path}/reference.$format');
        await file.writeAsBytes(bytes);

        final decoded = await loadReferenceImage(file.path);
        expect(decoded.width, 16);
        expect(decoded.height, 12);
      });
    }

    test('Rejects invalid reference data', () async {
      final file = File('${directory.path}/invalid.png');
      await file.writeAsString('not an image');
      await expectLater(loadReferenceImage(file.path), throwsFormatException);
    });
  });
}
