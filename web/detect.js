// Pure helpers shared by the page and the tests (no browser APIs).

export const INPUT = 640;

/** Scale + padding that fit a w x h image into the square model input, keeping its shape. */
export function letterbox(w, h, size = INPUT) {
  const scale = Math.min(size / w, size / h);
  const nw = Math.round(w * scale);
  const nh = Math.round(h * scale);
  return { scale, nw, nh, padX: Math.floor((size - nw) / 2), padY: Math.floor((size - nh) / 2) };
}

/** RGBA pixels (from a canvas) -> Float32 CHW tensor data in 0..1. */
export function toCHW(rgba, n = INPUT * INPUT) {
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[4 * i] / 255;
    out[n + i] = rgba[4 * i + 1] / 255;
    out[2 * n + i] = rgba[4 * i + 2] / 255;
  }
  return out;
}

/**
 * YOLO26 is NMS-free: the exported model already returns its final boxes as rows of
 * [x1, y1, x2, y2, score, class] in model-input pixels. Keep rows above `conf` and
 * map them back to the original image.
 */
export function postprocess(data, rows, box, conf, w, h) {
  const dets = [];
  for (let r = 0; r < rows; r++) {
    const o = r * 6;
    const score = data[o + 4];
    if (score < conf) continue;
    const fx = (v) => Math.min(Math.max((v - box.padX) / box.scale, 0), w);
    const fy = (v) => Math.min(Math.max((v - box.padY) / box.scale, 0), h);
    const b = [fx(data[o]), fy(data[o + 1]), fx(data[o + 2]), fy(data[o + 3])];
    if (b[2] - b[0] < 1 || b[3] - b[1] < 1) continue;
    dets.push({ box: b, score });
  }
  return dets.sort((a, b) => b.score - a.score);
}

export function summarize(dets) {
  if (!dets.length) return "No drones found.";
  const best = Math.round(Math.max(...dets.map((d) => d.score)) * 100);
  return `Found ${dets.length} ${dets.length === 1 ? "drone" : "drones"} (highest confidence ${best}%).`;
}
