//! Evaluation-only access to the production NPU head decoder.
#![allow(dead_code)]
#[path = "../../pipeline/src/seg.rs"]
mod seg;

#[no_mangle]
pub unsafe extern "C" fn production_heads_to_det(
    data: *const f32, length: usize, offsets: *const usize, confidence: f32,
    output: *mut f32,
) -> usize {
    let data = std::slice::from_raw_parts(data, length);
    let offsets = std::slice::from_raw_parts(offsets, 9);
    let heads = [
        [offsets[0], offsets[1], offsets[2]],
        [offsets[3], offsets[4], offsets[5]],
        [offsets[6], offsets[7], offsets[8]],
    ];
    let mut rows = Vec::new();
    seg::heads_to_det(data, &heads, 32, 640, confidence, &mut rows);
    std::ptr::copy_nonoverlapping(rows.as_ptr(), output, rows.len());
    rows.len() / 38
}
