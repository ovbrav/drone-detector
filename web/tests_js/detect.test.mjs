import { test } from "node:test";
import assert from "node:assert/strict";
import { letterbox, toCHW, postprocess, summarize } from "../detect.js";

test("letterbox keeps the aspect ratio and centres the image", () => {
  assert.deepEqual(letterbox(1280, 720), { scale: 0.5, nw: 640, nh: 360, padX: 0, padY: 140 });
  assert.deepEqual(letterbox(640, 640), { scale: 1, nw: 640, nh: 640, padX: 0, padY: 0 });
});

test("toCHW splits RGBA into three planes scaled to 0..1", () => {
  const rgba = new Uint8ClampedArray([255, 0, 51, 255, 0, 255, 102, 255]);
  const out = toCHW(rgba, 2); // 2 pixels
  assert.equal(out.length, 6);
  assert.deepEqual(Array.from(out).map((v) => +v.toFixed(2)), [1, 0, 0, 1, 0.2, 0.4]);
});

test("postprocess filters by confidence and maps boxes back to the original image", () => {
  const box = letterbox(1280, 720); // scale .5, padY 140
  const data = new Float32Array([
    100, 240, 200, 340, 0.9, 0, // -> 200,200,400,400
    0, 0, 10, 10, 0.1, 0, // below threshold
    300, 300, 300, 300, 0.8, 0, // zero-size box dropped
  ]);
  const dets = postprocess(data, 3, box, 0.25, 1280, 720);
  assert.equal(dets.length, 1);
  assert.deepEqual(dets[0].box.map(Math.round), [200, 200, 400, 400]);
});

test("postprocess clamps boxes inside the image and sorts by score", () => {
  const box = letterbox(640, 640);
  const data = new Float32Array([-5, -5, 700, 50, 0.5, 0, 10, 10, 20, 20, 0.95, 0]);
  const dets = postprocess(data, 2, box, 0.25, 640, 640);
  assert.equal(dets[0].score.toFixed(2), "0.95");
  assert.deepEqual(dets[1].box, [0, 0, 640, 50]);
});

test("summarize", () => {
  assert.equal(summarize([]), "No drones found.");
  assert.equal(summarize([{ score: 0.91 }]), "Found 1 drone (highest confidence 91%).");
});
