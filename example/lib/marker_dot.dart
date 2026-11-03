import 'package:flutter/material.dart';

class MarkerDot extends StatelessWidget {
  const MarkerDot(
      {super.key,
      required this.label,
      required this.x,
      required this.y,
      required this.color,
      required this.mrkAspectRatio,
      required this.qryAspectRatio});
  final double x;
  final double y;
  final String label;
  final double mrkAspectRatio;
  final double qryAspectRatio;
  final Color color;

  @override
  Widget build(BuildContext context) {
    double qryHeight = MediaQuery.of(context).size.width * qryAspectRatio;
    double mrkHeight = MediaQuery.of(context).size.height - qryHeight;
    double mrkWidth = mrkHeight * (1 / mrkAspectRatio);
    double i = (x * mrkHeight) - (mrkHeight - mrkWidth) / 2;
    if (i < 0) {
      i = 0;
    }
    double j = qryHeight + (y * mrkHeight);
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
