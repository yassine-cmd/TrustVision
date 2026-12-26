import * as T from 'three';
import { G, clamp } from './mechanics.js';
import { REAL_DATASET_TEXTURES, TEST_DATASET_PLATES } from './dataset_samples.js';

function makeCanvas(w, h = w) {
  if (typeof document === 'undefined') {
    return [{ width: w, height: h, getContext: () => null }, null];
  }
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  return [canvas, canvas.getContext('2d', { willReadFrequently: true })];
}

export function texture(draw, w = 256, h = w) {
  const [canvas, ctx] = makeCanvas(w, h);
  draw(ctx, w, h);
  const tex = new T.CanvasTexture(canvas);
  tex.colorSpace = T.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

const random = (seed) => () => {
  seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
  return (seed >>> 0) / 4294967296;
};

function grain(ctx, w, h, base, seed, brush = 0, strength = 1, cool = 1) {
  const rand = random(seed), img = ctx.createImageData(w, h);
  const columns = Float32Array.from({ length: w }, () => (rand() - .5) * brush);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      const cloud = 2.8 * Math.cos(x / 21 + y / 27) + 3.2 * Math.sin(x / 29 - y / 35);
      const v = base + (rand() - .5) * 20 * strength + cloud * strength + columns[x];
      img.data[i] = v - 3 * cool;
      img.data[i + 1] = v;
      img.data[i + 2] = v + 4 * cool;
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function sampleSurface(sample) {
  const [canvas, ctx] = makeCanvas(200, 200);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  const signal = new Uint8Array(200 * 200);
  const entry = { map, signal, loaded: typeof Image === 'undefined', failed: false };
  if (typeof Image !== 'undefined') {
    const img = new Image();
    img.onload = () => {
      if (ctx) {
        ctx.drawImage(img, 0, 0, 200, 200);
        signal.set(readSurface(canvas));
      }
      entry.loaded = true;
      map.needsUpdate = true;
    };
    img.onerror = () => {
      entry.failed = true;
      entry.loaded = true;
    };
    img.src = sample.data_uri;
  }
  return entry;
}

export function surfaces() {
  // One surface per image file, so the plate, the camera feed, the decision and
  // the heatmap always refer to the same image.
  const byFile = new Map();
  for (const item of [...TEST_DATASET_PLATES, ...Object.values(REAL_DATASET_TEXTURES).flat()]) {
    if (!byFile.has(item.filename)) byFile.set(item.filename, sampleSurface(item));
  }
  const steel = (plate) => byFile.get(plate.datasetSample.filename);
  const belt = texture((ctx, w, h) => {
    grain(ctx, w, h, 43, 174, 11, .54);
    ctx.fillStyle = '#99a5a235';
    for (const x of [4, 11, 244, 251]) ctx.fillRect(x, 0, 1, h);
    ctx.fillStyle = '#9da8a052';
    ctx.fillRect(12, 1, w - 24, 1);
    ctx.fillStyle = '#97aba339';
    for (const x of [25, 225]) ctx.fillRect(x, h - 12, 6, 8);
  });
  belt.wrapT = T.RepeatWrapping;
  const floor = texture((ctx, w, h) => {
    grain(ctx, w, h, 105, 294, 0, .78);
    ctx.strokeStyle = '#7a8083';
    ctx.lineWidth = 1.3;
    ctx.strokeRect(1, 1, w - 2, h - 2);
    ctx.strokeStyle = '#b4b9ba49';
    ctx.lineWidth = .75;
    ctx.strokeRect(2.5, 2.5, w - 5, h - 5);
  });
  floor.wrapS = floor.wrapT = T.RepeatWrapping;
  floor.repeat.set(11, 11);
  return { steel, belt, floor };
}

function readSurface(canvas) {
  if (!canvas || typeof canvas.getContext !== 'function') return new Uint8Array(200 * 200);
  const ctx = canvas.getContext('2d');
  if (!ctx) return new Uint8Array(200 * 200);
  const { width: n } = canvas;
  const raw = ctx.getImageData(0, 0, n, n).data;
  const out = new Uint8Array(n * n);
  for (let i = 0; i < out.length; i++) out[i] = Math.round(.299 * raw[4 * i] + .587 * raw[4 * i + 1] + .114 * raw[4 * i + 2]);
  return out;
}

const N = 224;

export class ScanRaster {
  constructor(steel) {
    this.steel = steel;
    [this.canvas, this.ctx] = makeCanvas(N);
    this.img = this.ctx ? this.ctx.createImageData(N, N) : { data: new Uint8ClampedArray(N * N * 4) };
    this.id = '';
    this.rows = 0;
  }

  sample(cap) {
    if (this.id !== cap.id) {
      this.id = cap.id;
      this.rows = 0;
      if (this.ctx) this.ctx.clearRect(0, 0, N, N);
    }
    const end = Math.min(N, Math.floor(cap.f * N));
    if (end <= this.rows || !this.ctx) return;
    const entry = this.steel(cap.plate);
    if (!entry?.loaded) return;
    const dim = entry?.map?.image?.width || 200;
    const raw = entry?.signal;
    const d = this.img.data;
    if (raw && raw.length >= dim * dim) {
      for (let y = this.rows; y < end; y++) {
        const v = Math.min(dim - 1, Math.floor((y + .5) * dim / N));
        for (let x = 0; x < N; x++) {
          const u = Math.min(dim - 1, Math.floor((x + .5) * dim / N));
          const lum = raw[v * dim + u];
          const offAxis = ((x + .5) / N - .5) * G.plateW / G.fov;
          const gray = clamp((lum - 106) * 1.16 + 106 - 84 * offAxis * offAxis, 0, 255);
          const i = (y * N + x) * 4;
          d[i] = d[i + 1] = d[i + 2] = gray;
          d[i + 3] = 255;
        }
      }
      this.ctx.putImageData(this.img, 0, 0, 0, this.rows, N, end - this.rows);
    }
    this.rows = end;
  }

  payload(cap) {
    this.sample(cap);
    const [snapCanvas, snapCtx] = makeCanvas(N, N);
    if (snapCtx && this.canvas) snapCtx.drawImage(this.canvas, 0, 0);
    cap.canvas = snapCanvas;
    cap.plate.canvas = snapCanvas;
    // The true label stays in the browser: the model only receives the image.
    return { captureId: cap.id, imageDataUrl: cap.plate.datasetSample.data_uri };
  }
}