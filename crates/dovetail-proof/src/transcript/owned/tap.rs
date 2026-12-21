use std::cell::RefCell;

thread_local! {
    static PIECES: RefCell<Option<Vec<Vec<u8>>>> = const { RefCell::new(None) };
}

pub(in crate::transcript) fn record(piece: &[u8]) {
    PIECES.with_borrow_mut(|pieces| {
        if let Some(pieces) = pieces {
            pieces.push(piece.to_vec());
        }
    });
}

/// The result of `run` and the slices passed while it ran, in order.
///
/// Listeners do not nest: one started inside `run` discards what was kept
/// and ends the outer one. If `run` panics, the thread keeps listening
/// until the next call starts again from an empty list.
pub(in crate::transcript) fn listen<T>(run: impl FnOnce() -> T) -> (T, Vec<Vec<u8>>) {
    PIECES.set(Some(Vec::new()));
    let result = run();
    (result, PIECES.take().unwrap_or_default())
}

#[test]
fn a_listener_started_inside_another_ends_the_outer_one() {
    let ((), outer) = listen(|| {
        record(&[1]);
        let ((), inner) = listen(|| record(&[2]));
        assert_eq!(inner, [vec![2_u8]]);
        record(&[3]);
    });
    assert_eq!(outer.len(), 0);
    // Nothing listens afterwards.
    record(&[4]);
    assert_eq!(listen(|| ()).1.len(), 0);
}
