import 'dart:io';

import 'package:flutter/material.dart';

class QueryDot extends StatelessWidget {
  const QueryDot(
      {super.key,
      required this.label,
      required this.x,
      required this.y,
      required this.color,
      required this.qryAspectRatio});
  final double x;
  final double y;
  final String label;
  final double qryAspectRatio;
  final Color color;

  @override
  Widget build(BuildContext context) {
    double qryHeight = MediaQuery.of(context).size.width * qryAspectRatio;
    double qryWidth = MediaQuery.of(context).size.width;
    double j = 0;
    double i = 0;
    if (Platform.isAndroid) {
      j = x * qryHeight;
      i = (y * qryHeight) - (qryHeight - qryWidth) / 2;
      i = qryWidth - i;
    } else if (Platform.isIOS) {
      j = y * qryHeight;
      i = (x * qryHeight) - (qryHeight - qryWidth) / 2;
    }
    if (j < 0) {
      j = 0;
    }
    if (i < 0) {
      i = 0;
    }
    return Container(
      margin: EdgeInsets.only(left: i, top: j),
      height: 5,
      width: 5,
      decoration: BoxDecoration(
        shape: BoxShape.circle,
        color: color,
      ),
      child: Center(
        child: Text(
          label,
          style: const TextStyle(color: Colors.white, fontSize: 4),
        ),
      ),
    );
  }
}
