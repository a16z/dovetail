use super::{ChainShape, BOUNDARIES, FREE_LANES, LAYERS};

/// Positions of the messages in the stream, from the verifier's reading order.
pub(super) struct Offsets(pub(super) ChainShape);

impl Offsets {
    fn layer_len(&self) -> usize {
        47 + 2 * self.0.y_vars() + 3 * 11 + 3
    }
    pub(super) fn top() -> usize {
        FREE_LANES
    }
    /// The first product coefficient of layer `step`: no boundary value comes before a layer.
    pub(super) fn layer(&self, step: usize) -> usize {
        FREE_LANES + 1 + step * self.layer_len()
    }
    pub(super) fn position_terminal(&self, step: usize) -> usize {
        self.layer(step) + 47 + 2 * self.0.y_vars() + 3 * 10
    }
    /// Boundary value `k`: the six follow the last layer.
    pub(super) fn boundary(&self, k: usize) -> usize {
        self.layer(LAYERS) + k
    }
    pub(super) fn closing(&self, q: usize) -> usize {
        FREE_LANES + 1 + LAYERS * self.layer_len() + BOUNDARIES + 9 * q
    }
}
