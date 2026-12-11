import * as ort from "./vendor/ort/ort.webgpu.bundle.min.mjs";
import { INPUT, letterbox, toCHW, postprocess, summarize } from "./detect.js";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const video = $("video");
const prep = document.createElement("canvas");
prep.width = prep.height = INPUT;
const pctx = prep.getContext("2d", { willReadFrequently: true });

let session = null;
let backend = "";
let conf = 0.25;
let source = null; // the current image, or the video element
let busy = false;
let fps = null;
let stream = null;
const frame = document.createElement("canvas"); // a still copy of the current video frame

function setStatus(text) {
  $("status").textContent = text;
}

async function loadModel() {
  const model = "model/drone-yolo26n-v3.onnx";
  for (const ep of navigator.gpu ? ["webgpu", "wasm"] : ["wasm"]) {
    try {
      session = await ort.InferenceSession.create(model, { executionProviders: [ep] });
      backend = ep === "webgpu" ? "GPU (WebGPU)" : "CPU (WebAssembly)";
      return;
    } catch (err) {
      console.warn(`could not start ${ep}:`, err);
    }
  }
  throw new Error("This browser could not run the model.");
}

async function detect(src, w, h) {
  const box = letterbox(w, h);
  pctx.fillStyle = "rgb(114,114,114)";
  pctx.fillRect(0, 0, INPUT, INPUT);
  pctx.drawImage(src, box.padX, box.padY, box.nw, box.nh);
  const pixels = pctx.getImageData(0, 0, INPUT, INPUT).data;
  const input = new ort.Tensor("float32", toCHW(pixels), [1, 3, INPUT, INPUT]);
  const t0 = performance.now();
  const out = await session.run({ [session.inputNames[0]]: input });
  const ms = performance.now() - t0;
  const t = out[session.outputNames[0]];
  return { dets: postprocess(t.data, t.dims[1], box, conf, w, h), ms };
}

function draw(src, w, h, dets, label) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.drawImage(src, 0, 0, w, h);
  const lw = Math.max(2, Math.round(Math.min(w, h) / 300));
  const font = Math.max(12, Math.round(Math.min(w, h) / 40));
  ctx.lineWidth = lw;
  ctx.font = `600 ${font}px system-ui, sans-serif`;
  for (const d of dets) {
    const [x1, y1, x2, y2] = d.box;
    ctx.strokeStyle = "#ff4040";
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const text = `drone ${d.score.toFixed(2)}`;
    const tw = ctx.measureText(text).width + 8;
    const ty = y1 - font - 6 > 0 ? y1 - font - 6 : y2;
    ctx.fillStyle = "#ff4040";
    ctx.fillRect(x1, ty, tw, font + 6);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, x1 + 4, ty + font);
  }
  if (label) {
    ctx.font = `700 ${font}px system-ui, sans-serif`;
    const tw = ctx.measureText(label).width + 12;
    ctx.fillStyle = "rgba(0,0,0,.7)";
    ctx.fillRect(8, 8, tw, font + 10);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, 14, 8 + font + 2);
  }
}

async function runImage(img) {
  stopVideo();
  source = img;
  const { dets, ms } = await detect(img, img.naturalWidth, img.naturalHeight);
  draw(img, img.naturalWidth, img.naturalHeight, dets);
  $("summary").textContent = summarize(dets);
  setStatus(`${Math.round(ms)} ms on ${backend}`);
}

async function videoLoop() {
  if (source !== video || video.paused || video.ended) return;
  if (!busy && video.videoWidth) {
    busy = true;
    // Snapshot the frame first, so the boxes are drawn on the exact frame the model saw.
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (frame.width !== w || frame.height !== h) {
      frame.width = w;
      frame.height = h;
    }
    frame.getContext("2d").drawImage(video, 0, 0, w, h);
    const { dets, ms } = await detect(frame, w, h);
    fps = fps == null ? 1000 / ms : 0.9 * fps + 0.1 * (1000 / ms);
    draw(frame, w, h, dets, `${Math.round(fps)} FPS`);
    $("summary").textContent = summarize(dets);
    busy = false;
  }
  requestAnimationFrame(videoLoop);
}

function stopVideo() {
  video.pause();
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
    $("camera").textContent = "Use camera";
  }
  fps = null;
}

async function startVideo() {
  source = video;
  fps = null;
  await video.play();
  setStatus(`running on ${backend}`);
  requestAnimationFrame(videoLoop);
}

$("file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("video/")) {
    stopVideo();
    video.srcObject = null;
    video.src = url;
    video.loop = true;
    await startVideo();
  } else {
    const img = new Image();
    img.onload = () => runImage(img);
    img.src = url;
  }
});

$("camera").addEventListener("click", async () => {
  if (stream) {
    stopVideo();
    return;
  }
  try {
    stopVideo();
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    video.src = "";
    video.srcObject = stream;
    $("camera").textContent = "Stop camera";
    await startVideo();
  } catch (err) {
    $("summary").textContent = "Camera not available: " + err.message;
  }
});

$("conf").addEventListener("input", (e) => {
  conf = Number(e.target.value);
  $("confval").textContent = conf.toFixed(2);
  if (source instanceof HTMLImageElement) runImage(source);
});

function showHeadline() {
  const m = window.METRICS;
  if (!m) return;
  const pct = (x) => `${Math.round(x * 100)}%`;
  $("headline").innerHTML =
    `<strong>On ${m.test_images.toLocaleString()} held-out test images</strong> (confidence 0.25): ` +
    `precision ${pct(m.precision)} (boxes that are real drones), recall ${pct(m.recall)} (drones it finds), ` +
    `recall for small drones ${pct(m.small_recall)}. <strong>On ${m.negatives.toLocaleString()} drone-free photos</strong> ` +
    `of birds, planes and kites it draws a false box on ${pct(m.false_alarm_025)} of them ` +
    `(${pct(m.false_alarm_05)} at confidence 0.5).`;
}

function showExamples() {
  for (const name of window.EXAMPLES || []) {
    const img = document.createElement("img");
    // Large files on Hugging Face are served from a CDN on another origin; with the page's
    // cross-origin isolation (COEP) an image from there only loads as a CORS request.
    img.crossOrigin = "anonymous";
    img.src = `examples/${name}`;
    img.alt = "example image";
    img.addEventListener("click", () => {
      const full = new Image();
      full.crossOrigin = "anonymous";
      full.onload = () => runImage(full);
      full.src = img.src;
    });
    $("examples").appendChild(img);
  }
}

showHeadline();
showExamples();
try {
  await loadModel();
  setStatus(`model ready on ${backend}`);
  const first = document.querySelector("#examples img");
  if (first) first.click();
} catch (err) {
  setStatus("");
  $("summary").textContent = err.message;
}
