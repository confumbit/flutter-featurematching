import 'dart:ui';

class ObjectMatching {
  int imageIndex;
  double confidenceRate;
  List<Match> matches;

  int get matchesNumber => matches.length;

  ObjectMatching(this.imageIndex, this.confidenceRate, this.matches);
}

class Match {
  // the coord value ranges from 0 to 1
  // the coord value is relative to image width/height
  Offset train;
  Offset query;

  Match({required this.train, required this.query});
}
