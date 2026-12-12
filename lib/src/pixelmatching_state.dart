/// Processor states reported by `PixelMatching.getStateCode()`.
enum PixelMatchingState {
  /// The worker or native processor is unavailable.
  notInitialized,

  /// The processor is waiting for a reference.
  noMarker,

  /// The processor is ready to accept a query, including after a comparison.
  noQuery,

  /// The processor is handling a reference or query.
  processing,
}
