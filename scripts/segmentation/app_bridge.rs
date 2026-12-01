//! Evaluation-only C interface to the actual application segmentation functions.
//! Build without onnx/dxrt features: inference is performed by Python on the GPU.
#![allow(dead_code)]
#[path = "../../pipeline/src/seg.rs"]
mod seg;

#[no_mangle]
pub unsafe extern "C" fn app_letterbox(
    rgb: *const u8, w: usize, h: usize, output: *mut u8, geometry: *mut f32,
) {
    let source = std::slice::from_raw_parts(rgb, w * h * 3);
    let mut buffer = Vec::new();
    let lb = seg::letterbox(source, w, h, seg::SEG_S, &mut buffer);
    std::ptr::copy_nonoverlapping(buffer.as_ptr(), output, buffer.len());
    let g = std::slice::from_raw_parts_mut(geometry, 3);
    g.copy_from_slice(&[lb.r, lb.px as f32, lb.py as f32]);
}

#[no_mangle]
pub unsafe extern "C" fn app_decode(
    detections: *const f32, count: usize, prototypes: *const f32,
    pc: usize, ph: usize, pw: usize, w: usize, h: usize,
    geometry: *const f32, confidence: f32,
    masks: *mut u8, boxes: *mut i32, scores: *mut f32,
) -> usize {
    let det = std::slice::from_raw_parts(detections, count * (6 + pc));
    let proto = std::slice::from_raw_parts(prototypes, pc * ph * pw);
    let g = std::slice::from_raw_parts(geometry, 3);
    let lb = seg::LbGeom { r: g[0], px: g[1] as usize, py: g[2] as usize };
    let output = seg::decode(det, proto, pc, ph, pw, seg::SEG_S, lb, w, h, confidence);
    let m = std::slice::from_raw_parts_mut(masks, output.len() * w * h);
    m.fill(0);
    for (i, d) in output.iter().enumerate() {
        let [x1, y1, x2, y2] = d.box_;
        let bw = (x2 - x1) as usize;
        for yy in 0..(y2 - y1) as usize {
            for xx in 0..bw {
                m[i * w * h + (y1 as usize + yy) * w + x1 as usize + xx] =
                    d.mask[yy * bw + xx] as u8;
            }
        }
        std::ptr::copy_nonoverlapping(d.box_.as_ptr(), boxes.add(i * 4), 4);
        *scores.add(i) = d.score;
    }
    output.len()
}
