import 'dart:ui';

/// The feature pairs and score returned for one registered reference.
class ObjectMatching {
  /// Zero-based position in the reference set, independent of result order.
  int imageIndex;

  /// Nominal 0–1 correlation score for the first result, zero for the others.
  ///
  /// The query is aligned to the winner but scored against the last registered
  /// image. Use a single reference when the score must describe that image.
  double confidenceRate;

  /// RANSAC inliers for the winner or potentially incomplete, geometrically
  /// unverified pairs for another reference.
  List<Match> matches;

  /// Number of pairs currently in [matches].
  int get matchesNumber => matches.length;

  /// Creates a result for [imageIndex] with [confidenceRate] and [matches].
  ObjectMatching(this.imageIndex, this.confidenceRate, this.matches);
}

/// Corresponding points normalized to each image's padded 256 × 256 square.
///
/// Coordinates start at the top left. Undo the centered padding before
/// scaling either point to the original image dimensions.
class Match {
  /// Normalized point in the registered reference.
  Offset train;

  /// Normalized point in the query photo or frame.
  Offset query;

  /// Pairs the reference point [train] with its counterpart [query].
  Match({required this.train, required this.query});
}
