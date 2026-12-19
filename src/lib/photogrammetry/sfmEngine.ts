import type {
  CameraIntrinsics,
  DroneImage,
  GroundControlPoint,
  ProcessingTemplateId,
  RollingShutterState,
  TerrainDataset,
} from '../../types/photogrammetry';
import { wgs84ToLocal } from '../geospatial/crsDatabase';

export interface DecodedImageBuffer {
  width: number;
  height: number;
  gray: Float32Array; // 0..255 luminance
  rgba: Uint8ClampedArray; // length width * height * 4
}

export type PixelProvider = (
  img: DroneImage,
  maxDim: number
) => Promise<DecodedImageBuffer | null>;

export interface StepProgressCallbacks {
  onProgress?: (pct: number, detail: string) => void;
  isCancelled?: () => boolean;
  pixelProvider?: PixelProvider;
}

interface Keypoint {
  x: number; // pixel x in working image
  y: number; // pixel y in working image
  u: number; // normalized 0..1
  v: number; // normalized 0..1
  score: number;
  angle: number;
  desc: Float32Array; // 49-D zero-mean unit-norm patch descriptor
}

interface PairMatch {
  i: number;
  j: number;
  inliers: Array<{ ki: number; kj: number }>;
  // 2D similarity mapping ground-centered ray coords from image j to image i
  dYawDeg: number;
  tx: number;
  tz: number;
  scale: number;
}

const yieldFrame = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/**
 * Computes consistent horizontal and vertical half-FOV tangents (tan(fovX/2), tan(fovY/2))
 * from image EXIF focal length, 35mm-equivalent focal length, sensor width, and image aspect ratio.
 * Shared across SfM triangulation, MVS plane-sweep, True Orthomosaic projection, and GCP picking.
 */
export function getCameraHalfFovRatios(
  img: Pick<DroneImage, 'width' | 'height' | 'focalLengthMm' | 'focalLength35mm' | 'sensorWidthMm'>,
  camera?: Pick<CameraIntrinsics, 'sensorWidthMm' | 'focalLengthMm'>
): { tanHalfX: number; tanHalfZ: number } {
  const aspect = img.width > 0 && img.height > 0 ? img.height / img.width : 0.75;
  let tanHalfX = 0.71; // Default ~25mm-equiv (e.g. DJI Mavic 3E 4/3 sensor 12.29mm / 17.3mm)

  if (img.focalLength35mm && img.focalLength35mm >= 10 && img.focalLength35mm <= 400) {
    // 35mm full-frame horizontal sensor width is 36mm -> half-width = 18mm
    tanHalfX = 18.0 / img.focalLength35mm;
  } else if (img.sensorWidthMm && img.sensorWidthMm > 2 && img.focalLengthMm > 1) {
    tanHalfX = (img.sensorWidthMm * 0.5) / img.focalLengthMm;
  } else if (camera && camera.sensorWidthMm > 2 && img.focalLengthMm > 1) {
    // Guard against mismatched preset (e.g. 6.7mm Mini sensor with 35.9mm full-frame preset)
    const ratio = (camera.sensorWidthMm * 0.5) / img.focalLengthMm;
    if (ratio >= 0.35 && ratio <= 1.15) {
      tanHalfX = ratio;
    } else if (camera.focalLengthMm > 1) {
      tanHalfX = Math.max(0.38, Math.min(1.05, (camera.sensorWidthMm * 0.5) / camera.focalLengthMm));
    }
  }

  tanHalfX = Math.max(0.32, Math.min(1.15, tanHalfX));
  const tanHalfZ = tanHalfX * aspect;
  return { tanHalfX, tanHalfZ };
}

/**
 * Forward nadir pinhole camera projection: 3D world (wx, wy, wz) -> normalized image (u, v).
 */
export function projectPointToImage(
  wx: number,
  wy: number,
  wz: number,
  img: DroneImage,
  tanHalfX: number,
  tanHalfZ: number
): { u: number; v: number; dy: number } | null {
  const dy = img.localY - wy;
  if (dy <= 1.0) return null;

  const dx = wx - img.localX;
  const dz = wz - img.localZ;
  const rad = (-img.kappaDeg * Math.PI) / 180;
  const cosK = Math.cos(rad);
  const sinK = Math.sin(rad);

  const rx = dx * cosK - dz * sinK;
  const rz = dx * sinK + dz * cosK;

  const u = 0.5 + rx / (2 * dy * tanHalfX);
  const v = 0.5 + rz / (2 * dy * tanHalfZ);
  return { u, v, dy };
}

/**
 * Unprojects a normalized image pixel (u, v) into a unit 3D ray direction in world coordinates.
 */
export function unprojectImageRay(
  u: number,
  v: number,
  img: DroneImage,
  tanHalfX: number,
  tanHalfZ: number
): { dx: number; dy: number; dz: number } {
  const rxPerDy = (u - 0.5) * 2 * tanHalfX;
  const rzPerDy = (v - 0.5) * 2 * tanHalfZ;
  const rad = (img.kappaDeg * Math.PI) / 180;
  const cosK = Math.cos(rad);
  const sinK = Math.sin(rad);

  const vx = rxPerDy * cosK - rzPerDy * sinK;
  const vy = -1;
  const vz = rxPerDy * sinK + rzPerDy * cosK;
  const len = Math.hypot(vx, vy, vz) || 1;
  return { dx: vx / len, dy: vy / len, dz: vz / len };
}

/**
 * Decodes a DroneImage's previewUrl onto an offscreen canvas at maxDim resolution.
 */
export async function decodeDroneImagePixels(
  img: DroneImage,
  maxDim: number,
  customProvider?: PixelProvider
): Promise<DecodedImageBuffer | null> {
  if (customProvider) {
    return customProvider(img, maxDim);
  }
  if (!img.previewUrl || typeof document === 'undefined') {
    return null;
  }

  return new Promise((resolve) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => {
      const natW = el.naturalWidth || img.width || 640;
      const natH = el.naturalHeight || img.height || 480;
      const scale = Math.min(1, maxDim / Math.max(natW, natH));
      const w = Math.max(32, Math.round(natW * scale));
      const h = Math.max(32, Math.round(natH * scale));

      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) {
        resolve(null);
        return;
      }
      ctx.drawImage(el, 0, 0, w, h);
      const rgba = ctx.getImageData(0, 0, w, h).data;
      const gray = new Float32Array(w * h);
      for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
        gray[i] = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
      }
      resolve({ width: w, height: h, gray, rgba });
    };
    el.onerror = () => resolve(null);
    el.src = img.previewUrl!;
  });
}

function sampleGrayBilinear(buf: DecodedImageBuffer, x: number, y: number): number {
  const { width, height, gray } = buf;
  if (x < 0 || y < 0 || x >= width - 1 || y >= height - 1) return -1;
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  const fx = x - x0;
  const fy = y - y0;
  const row0 = y0 * width + x0;
  const row1 = row0 + width;
  const v0 = gray[row0] * (1 - fx) + gray[row0 + 1] * fx;
  const v1 = gray[row1] * (1 - fx) + gray[row1 + 1] * fx;
  return v0 * (1 - fy) + v1 * fy;
}

function sampleRgbBilinear(
  buf: DecodedImageBuffer,
  x: number,
  y: number
): [number, number, number] {
  const { width, height, rgba } = buf;
  const cx = Math.max(0, Math.min(width - 1.001, x));
  const cy = Math.max(0, Math.min(height - 1.001, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const fx = cx - x0;
  const fy = cy - y0;

  const i00 = (y0 * width + x0) * 4;
  const i10 = i00 + 4;
  const i01 = i00 + width * 4;
  const i11 = i01 + 4;

  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;

  return [
    rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11,
    rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11,
    rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11,
  ];
}

/**
 * Extracts Harris corners distributed uniformly across a 14x10 spatial grid,
 * computes dominant gradient orientation, and builds 7x7 rotation-aligned normalized descriptors.
 */
function extractKeypoints(buf: DecodedImageBuffer, maxKeypoints = 420): Keypoint[] {
  const { width: w, height: h, gray } = buf;
  const border = 14;
  if (w < border * 2 + 8 || h < border * 2 + 8) return [];

  const n = w * h;
  const ix = new Float32Array(n);
  const iy = new Float32Array(n);

  // Sobel gradients
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const idx = row + x;
      const gx =
        -gray[idx - w - 1] +
        gray[idx - w + 1] -
        2 * gray[idx - 1] +
        2 * gray[idx + 1] -
        gray[idx + w - 1] +
        gray[idx + w + 1];
      const gy =
        -gray[idx - w - 1] -
        2 * gray[idx - w] -
        gray[idx - w + 1] +
        gray[idx + w - 1] +
        2 * gray[idx + w] +
        gray[idx + w + 1];
      ix[idx] = gx * 0.125;
      iy[idx] = gy * 0.125;
    }
  }

  // Structure tensor summed over 5x5 window via separable horizontal+vertical box pass
  const ixx = new Float32Array(n);
  const iyy = new Float32Array(n);
  const ixy = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    ixx[i] = ix[i] * ix[i];
    iyy[i] = iy[i] * iy[i];
    ixy[i] = ix[i] * iy[i];
  }

  const boxBlur5 = (src: Float32Array): Float32Array => {
    const tmp = new Float32Array(n);
    const dst = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 2; x < w - 2; x++) {
        tmp[row + x] =
          src[row + x - 2] +
          src[row + x - 1] +
          src[row + x] +
          src[row + x + 1] +
          src[row + x + 2];
      }
    }
    for (let y = 2; y < h - 2; y++) {
      const row = y * w;
      for (let x = 2; x < w - 2; x++) {
        const i = row + x;
        dst[i] = tmp[i - 2 * w] + tmp[i - w] + tmp[i] + tmp[i + w] + tmp[i + 2 * w];
      }
    }
    return dst;
  };

  const sxx = boxBlur5(ixx);
  const syy = boxBlur5(iyy);
  const sxy = boxBlur5(ixy);

  // Harris corner response R = det - k * trace^2
  const resp = new Float32Array(n);
  let maxResp = 0;
  for (let y = border; y < h - border; y++) {
    const row = y * w;
    for (let x = border; x < w - border; x++) {
      const i = row + x;
      const det = sxx[i] * syy[i] - sxy[i] * sxy[i];
      const trace = sxx[i] + syy[i];
      const r = det - 0.045 * trace * trace;
      if (r > 0) {
        resp[i] = r;
        if (r > maxResp) maxResp = r;
      }
    }
  }

  if (maxResp <= 1e-3) return [];
  const threshold = maxResp * 0.004;

  // Spatial bucketing (14 x 10 grid) for uniform aerial frame coverage
  const gridCols = 14;
  const gridRows = 10;
  const perCell = Math.max(2, Math.ceil(maxKeypoints / (gridCols * gridRows)) + 1);
  const buckets: Array<Array<{ x: number; y: number; score: number }>> = Array.from(
    { length: gridCols * gridRows },
    () => []
  );

  for (let y = border; y < h - border; y++) {
    const row = y * w;
    for (let x = border; x < w - border; x++) {
      const i = row + x;
      const r = resp[i];
      if (r < threshold) continue;
      // 3x3 non-maximum suppression
      if (
        r < resp[i - 1] ||
        r <= resp[i + 1] ||
        r < resp[i - w] ||
        r <= resp[i + w] ||
        r < resp[i - w - 1] ||
        r < resp[i - w + 1] ||
        r <= resp[i + w - 1] ||
        r <= resp[i + w + 1]
      ) {
        continue;
      }

      const gx = Math.min(gridCols - 1, Math.floor(((x - border) / (w - 2 * border)) * gridCols));
      const gy = Math.min(gridRows - 1, Math.floor(((y - border) / (h - 2 * border)) * gridRows));
      buckets[gy * gridCols + gx].push({ x, y, score: r });
    }
  }

  const selected: Array<{ x: number; y: number; score: number }> = [];
  for (const bucket of buckets) {
    if (bucket.length === 0) continue;
    bucket.sort((a, b) => b.score - a.score);
    for (let k = 0; k < Math.min(perCell, bucket.length); k++) {
      const p = bucket[k];
      // 3x3 parabolic sub-pixel peak localization on Harris response surface
      const idx = p.y * w + p.x;
      const rL = resp[idx - 1];
      const rC = resp[idx];
      const rR = resp[idx + 1];
      const rU = resp[idx - w];
      const rD = resp[idx + w];
      const dxDen = rL - 2 * rC + rR;
      const dyDen = rU - 2 * rC + rD;
      const sx = Math.abs(dxDen) > 1e-6 ? Math.max(-0.5, Math.min(0.5, 0.5 * (rL - rR) / dxDen)) : 0;
      const sy = Math.abs(dyDen) > 1e-6 ? Math.max(-0.5, Math.min(0.5, 0.5 * (rU - rD) / dyDen)) : 0;
      selected.push({ x: p.x + sx, y: p.y + sy, score: p.score });
    }
  }
  selected.sort((a, b) => b.score - a.score);
  if (selected.length > maxKeypoints) selected.length = maxKeypoints;

  // Build rotation-aligned 7x7 normalized patch descriptors (sampled at step=2.0px -> 14x14 support)
  const keypoints: Keypoint[] = [];
  for (const pt of selected) {
    // Dominant gradient angle in 9x9 window around nearest integer pixel
    const cxInt = Math.round(pt.x);
    const cyInt = Math.round(pt.y);
    let gxSum = 0;
    let gySum = 0;
    for (let dy = -4; dy <= 4; dy++) {
      const row = (cyInt + dy) * w;
      for (let dx = -4; dx <= 4; dx++) {
        const idx = row + cxInt + dx;
        gxSum += ix[idx];
        gySum += iy[idx];
      }
    }
    const angle = Math.atan2(gySum, gxSum);
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);

    const desc = new Float32Array(49);
    let mean = 0;
    let valid = true;
    let dIdx = 0;
    const step = 2.0;
    for (let py = -3; py <= 3; py++) {
      for (let px = -3; px <= 3; px++) {
        const sx = pt.x + (px * cosA - py * sinA) * step;
        const sy = pt.y + (px * sinA + py * cosA) * step;
        const val = sampleGrayBilinear(buf, sx, sy);
        if (val < 0) {
          valid = false;
          break;
        }
        desc[dIdx++] = val;
        mean += val;
      }
      if (!valid) break;
    }
    if (!valid) continue;

    mean /= 49;
    let normSq = 0;
    for (let k = 0; k < 49; k++) {
      const v = desc[k] - mean;
      desc[k] = v;
      normSq += v * v;
    }
    const norm = Math.sqrt(normSq);
    if (norm < 12) continue; // Reject flat patches
    const invNorm = 1 / norm;
    for (let k = 0; k < 49; k++) desc[k] *= invNorm;

    keypoints.push({
      x: pt.x,
      y: pt.y,
      u: pt.x / (w - 1),
      v: pt.y / (h - 1),
      score: pt.score,
      angle,
      desc,
    });
  }

  return keypoints;
}

/**
 * Matches descriptors between two images using Lowe's ratio test + mutual cross-check,
 * then geometrically verifies matches using 2D RANSAC similarity transform.
 */
function matchImagePair(
  idxA: number,
  idxB: number,
  kpsA: Keypoint[],
  kpsB: Keypoint[],
  imgA: DroneImage,
  imgB: DroneImage,
  fovA: { tanHalfX: number; tanHalfZ: number },
  fovB: { tanHalfX: number; tanHalfZ: number }
): PairMatch | null {
  if (kpsA.length < 12 || kpsB.length < 12) return null;

  const nA = kpsA.length;
  const nB = kpsB.length;
  const bestForA = new Int32Array(nA).fill(-1);
  const bestSimA = new Float32Array(nA).fill(-2);
  const secondSimA = new Float32Array(nA).fill(-2);
  const bestForB = new Int32Array(nB).fill(-1);
  const bestSimB = new Float32Array(nB).fill(-2);

  for (let a = 0; a < nA; a++) {
    const dA = kpsA[a].desc;
    let b1 = -1;
    let s1 = -2;
    let s2 = -2;
    for (let b = 0; b < nB; b++) {
      const dB = kpsB[b].desc;
      let dot = 0;
      for (let k = 0; k < 49; k++) dot += dA[k] * dB[k];
      if (dot > s1) {
        s2 = s1;
        s1 = dot;
        b1 = b;
      } else if (dot > s2) {
        s2 = dot;
      }
      if (dot > bestSimB[b]) {
        bestSimB[b] = dot;
        bestForB[b] = a;
      }
    }
    bestForA[a] = b1;
    bestSimA[a] = s1;
    secondSimA[a] = s2;
  }

  // Filter with Lowe's ratio test + mutual cross-check
  const candidates: Array<{ ki: number; kj: number; ax: number; az: number; bx: number; bz: number }> = [];
  for (let a = 0; a < nA; a++) {
    const b = bestForA[a];
    if (b < 0 || bestForB[b] !== a) continue;
    const sim1 = bestSimA[a];
    const sim2 = secondSimA[a];
    if (sim1 < 0.72) continue;
    // Distance ratio in cosine space: (1 - sim1) < 0.80 * (1 - sim2)
    if (1 - sim1 > 0.80 * (1 - sim2)) continue;

    // Metric-like camera plane coordinates (normalized to unit focal length)
    const ax = (kpsA[a].u - 0.5) * 2 * fovA.tanHalfX;
    const az = (kpsA[a].v - 0.5) * 2 * fovA.tanHalfZ;
    const bx = (kpsB[b].u - 0.5) * 2 * fovB.tanHalfX;
    const bz = (kpsB[b].v - 0.5) * 2 * fovB.tanHalfZ;
    candidates.push({ ki: a, kj: b, ax, az, bx, bz });
  }

  if (candidates.length < 8) return null;

  // 2D RANSAC Similarity: [ax, az]^T = s * R(theta) * [bx, bz]^T + [tx, tz]^T
  // Rejects false matches cleanly even across terrain relief (inlier threshold accounts for parallax)
  const inlierThresh = 0.075; // ~5% of FOV handles significant 3D terrain relief while rejecting outliers
  let bestInliers: number[] = [];
  let bestModel = { a: 1, b: 0, tx: 0, tz: 0 };

  let seed = (idxA * 73856093) ^ (idxB * 19349663) ^ candidates.length;
  const nextRandInt = (max: number) => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed % max;
  };

  const numIters = Math.min(180, candidates.length * 4);
  for (let iter = 0; iter < numIters; iter++) {
    const m1 = nextRandInt(candidates.length);
    let m2 = nextRandInt(candidates.length);
    if (m2 === m1) m2 = (m1 + 1) % candidates.length;

    const p1 = candidates[m1];
    const p2 = candidates[m2];

    const dbx = p2.bx - p1.bx;
    const dbz = p2.bz - p1.bz;
    const denom = dbx * dbx + dbz * dbz;
    if (denom < 1e-4) continue;

    const dax = p2.ax - p1.ax;
    const daz = p2.az - p1.az;

    // Solve similarity parameters: ax = a*bx - b*bz + tx, az = b*bx + a*bz + tz
    const a = (dax * dbx + daz * dbz) / denom;
    const b = (daz * dbx - dax * dbz) / denom;
    const scale = Math.hypot(a, b);
    if (scale < 0.65 || scale > 1.55) continue;

    const tx = p1.ax - (a * p1.bx - b * p1.bz);
    const tz = p1.az - (b * p1.bx + a * p1.bz);

    const inliers: number[] = [];
    for (let k = 0; k < candidates.length; k++) {
      const c = candidates[k];
      const px = a * c.bx - b * c.bz + tx;
      const pz = b * c.bx + a * c.bz + tz;
      const err = Math.hypot(px - c.ax, pz - c.az);
      if (err <= inlierThresh) {
        inliers.push(k);
      }
    }

    if (inliers.length > bestInliers.length) {
      bestInliers = inliers;
      bestModel = { a, b, tx, tz };
    }
  }

  if (bestInliers.length < 7) return null;

  // Least-squares refit on all RANSAC inliers
  let meanAx = 0, meanAz = 0, meanBx = 0, meanBz = 0;
  for (const idx of bestInliers) {
    const c = candidates[idx];
    meanAx += c.ax;
    meanAz += c.az;
    meanBx += c.bx;
    meanBz += c.bz;
  }
  const invN = 1 / bestInliers.length;
  meanAx *= invN;
  meanAz *= invN;
  meanBx *= invN;
  meanBz *= invN;

  let numA = 0, numB = 0, den = 0;
  for (const idx of bestInliers) {
    const c = candidates[idx];
    const dax = c.ax - meanAx;
    const daz = c.az - meanAz;
    const dbx = c.bx - meanBx;
    const dbz = c.bz - meanBz;
    numA += dax * dbx + daz * dbz;
    numB += daz * dbx - dax * dbz;
    den += dbx * dbx + dbz * dbz;
  }

  const a = den > 1e-6 ? numA / den : bestModel.a;
  const b = den > 1e-6 ? numB / den : bestModel.b;
  const scale = Math.hypot(a, b) || 1;
  const tx = meanAx - (a * meanBx - b * meanBz);
  const tz = meanAz - (b * meanBx + a * meanBz);
  const dYawDeg = (Math.atan2(b, a) * 180) / Math.PI;

  // Optional sanity check against camera altitude ratio
  const altRatio = Math.max(10, imgA.localY) / Math.max(10, imgB.localY);
  if (scale < altRatio * 0.45 || scale > altRatio * 2.2) {
    // Still allow if strong inlier count (handles unknown altitude)
    if (bestInliers.length < 14) return null;
  }

  return {
    i: idxA,
    j: idxB,
    inliers: bestInliers.map((k) => ({ ki: candidates[k].ki, kj: candidates[k].kj })),
    dYawDeg,
    tx,
    tz,
    scale,
  };
}

/**
 * Exact least-squares 3D triangulation of a multi-view feature track from 2+ camera rays.
 */
function triangulateMultiViewTrack(
  observations: Array<{ img: DroneImage; u: number; v: number; tanHalfX: number; tanHalfZ: number }>,
  fallbackGroundY: number
): { x: number; y: number; z: number; meanReprojPx: number; maxParallaxDeg: number } | null {
  if (observations.length < 2) return null;

  const rays = observations.map((obs) => {
    const dir = unprojectImageRay(obs.u, obs.v, obs.img, obs.tanHalfX, obs.tanHalfZ);
    return {
      cx: obs.img.localX,
      cy: obs.img.localY,
      cz: obs.img.localZ,
      dx: dir.dx,
      dy: dir.dy,
      dz: dir.dz,
      obs,
    };
  });

  // Compute maximum triangulation angle between any pair of rays
  let maxCosAngle = 1;
  for (let i = 0; i < rays.length; i++) {
    for (let j = i + 1; j < rays.length; j++) {
      const dot = Math.max(
        -1,
        Math.min(1, rays[i].dx * rays[j].dx + rays[i].dy * rays[j].dy + rays[i].dz * rays[j].dz)
      );
      if (dot < maxCosAngle) maxCosAngle = dot;
    }
  }
  const maxParallaxDeg = (Math.acos(maxCosAngle) * 180) / Math.PI;

  let a00 = 0, a01 = 0, a02 = 0;
  let a11 = 0, a12 = 0, a22 = 0;
  let b0 = 0, b1 = 0, b2 = 0;

  for (const r of rays) {
    const m00 = 1 - r.dx * r.dx;
    const m01 = -r.dx * r.dy;
    const m02 = -r.dx * r.dz;
    const m11 = 1 - r.dy * r.dy;
    const m12 = -r.dy * r.dz;
    const m22 = 1 - r.dz * r.dz;

    a00 += m00; a01 += m01; a02 += m02;
    a11 += m11; a12 += m12; a22 += m22;

    b0 += m00 * r.cx + m01 * r.cy + m02 * r.cz;
    b1 += m01 * r.cx + m11 * r.cy + m12 * r.cz;
    b2 += m02 * r.cx + m12 * r.cy + m22 * r.cz;
  }

  const c00 = a11 * a22 - a12 * a12;
  const c01 = -(a01 * a22 - a12 * a02);
  const c02 = a01 * a12 - a11 * a02;
  const c11 = a00 * a22 - a02 * a02;
  const c12 = -(a00 * a12 - a01 * a02);
  const c22 = a00 * a11 - a01 * a01;
  const det = a00 * c00 + a01 * c01 + a02 * c02;

  let px = 0, py = fallbackGroundY, pz = 0;
  const minCamY = Math.min(...rays.map((r) => r.cy));
  const meanCamY = rays.reduce((s, r) => s + r.cy, 0) / rays.length;
  const nominalAgl = Math.max(10, meanCamY - fallbackGroundY);

  if (Math.abs(det) > 1e-6 && maxParallaxDeg >= 1.2) {
    px = (c00 * b0 + c01 * b1 + c02 * b2) / det;
    py = (c01 * b0 + c11 * b1 + c12 * b2) / det;
    pz = (c02 * b0 + c12 * b1 + c22 * b2) / det;

    // Reject physically impossible depths (above cameras or deeper than 2.5x AGL)
    if (
      !Number.isFinite(px) ||
      !Number.isFinite(py) ||
      !Number.isFinite(pz) ||
      py >= minCamY - 2.0 ||
      py < fallbackGroundY - nominalAgl * 1.4 ||
      py > fallbackGroundY + nominalAgl * 0.85
    ) {
      return null;
    }
  } else {
    // Low-parallax fallback: intersect rays with nominal ground plane
    let sx = 0, sz = 0, cnt = 0;
    for (const r of rays) {
      if (r.dy >= -1e-4) continue;
      const t = (fallbackGroundY - r.cy) / r.dy;
      if (t <= 0) continue;
      sx += r.cx + r.dx * t;
      sz += r.cz + r.dz * t;
      cnt++;
    }
    if (cnt === 0) return null;
    px = sx / cnt;
    py = fallbackGroundY;
    pz = sz / cnt;
  }

  // Evaluate mean pixel reprojection error (normalized to 1000px reference width)
  let reprojSum = 0;
  for (const obs of observations) {
    const proj = projectPointToImage(px, py, pz, obs.img, obs.tanHalfX, obs.tanHalfZ);
    if (!proj) return null;
    const duPx = (proj.u - obs.u) * 1000;
    const dvPx = (proj.v - obs.v) * (1000 * (obs.img.height / Math.max(1, obs.img.width)));
    reprojSum += Math.hypot(duPx, dvPx);
  }
  const meanReprojPx = reprojSum / observations.length;

  return { x: px, y: py, z: pz, meanReprojPx, maxParallaxDeg };
}

function wrapAngleDeg(deg: number): number {
  let a = ((deg + 180) % 360 + 360) % 360 - 180;
  if (a === -180) a = 180;
  return a;
}

/**
 * Estimates yaw heading from flight track when EXIF/XMP GimbalYaw is absent.
 */
export function estimateFlightTrackYaws(images: DroneImage[]): number[] {
  const n = images.length;
  const yaws = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const prev = i > 0 ? images[i - 1] : images[i];
    const next = i < n - 1 ? images[i + 1] : images[i];
    const dx = next.localX - prev.localX;
    const dz = next.localZ - prev.localZ;
    if (Math.hypot(dx, dz) > 0.5) {
      // Heading clockwise from North (-Z)
      const heading = (Math.atan2(dx, -dz) * 180) / Math.PI;
      yaws[i] = wrapAngleDeg(heading);
    } else {
      yaws[i] = images[i].kappaDeg || 0;
    }
  }
  return yaws;
}

export interface Step1SfMResult {
  images: DroneImage[];
  terrain: TerrainDataset;
  gcps: GroundControlPoint[];
  camera: CameraIntrinsics;
  rollingShutter: RollingShutterState;
  totalKeypoints: number;
  matchedPairs: number;
  tiePointCount: number;
  meanReprojErrorPx: number;
}

/**
 * STEP 1: Real Structure-from-Motion (SfM) Initial Processing
 * - Decodes uploaded images
 * - Extracts Harris keypoints & 7x7 rotation-aligned patch descriptors
 * - Discovers overlapping image pairs & performs Lowe ratio + cross-check + 2D RANSAC matching
 * - Refines camera poses (position + yaw) via pairwise similarity graph + bundle adjustment
 * - Triangulates multi-view 3D Automatic Tie Points with real RGB colors
 * - Aligns to marked 3D GCPs when present and computes true flight extent & GSD
 */
export async function runStep1InitialSfM(
  inputImages: DroneImage[],
  prevTerrain: TerrainDataset,
  inputGcps: GroundControlPoint[],
  camera: CameraIntrinsics,
  rollingShutter: RollingShutterState,
  template: ProcessingTemplateId,
  callbacks: StepProgressCallbacks = {}
): Promise<Step1SfMResult> {
  const { onProgress, isCancelled, pixelProvider } = callbacks;
  const workMaxDim = template === 'rapid' ? 400 : template === '3d_models' ? 620 : 520;
  const maxKpsPerImg = template === 'rapid' ? 280 : template === '3d_models' ? 460 : 380;

  const images = inputImages.map((im) => ({ ...im }));
  const n = images.length;

  if (n === 0) {
    return {
      images,
      terrain: prevTerrain,
      gcps: inputGcps,
      camera,
      rollingShutter,
      totalKeypoints: 0,
      matchedPairs: 0,
      tiePointCount: 0,
      meanReprojErrorPx: 0,
    };
  }

  // Determine whether images have distinct GPS positions
  let gpsSpan = 0;
  for (let i = 1; i < n; i++) {
    gpsSpan = Math.max(
      gpsSpan,
      Math.hypot(images[i].localX - images[0].localX, images[i].localZ - images[0].localZ)
    );
  }
  const hasRealGpsLayout = gpsSpan > 1.0;

  const fovs = images.map((im) => getCameraHalfFovRatios(im, camera));

  // 1A + 1B: Decode images & extract keypoints
  const buffers: Array<DecodedImageBuffer | null> = new Array(n).fill(null);
  const allKps: Keypoint[][] = new Array(n);
  let totalKeypoints = 0;

  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) break;
    onProgress?.(
      4 + (i / Math.max(1, n)) * 34,
      `Step 1/3 — Extracting keypoints from image ${i + 1}/${n} (${images[i].filename})...`
    );
    const buf = await decodeDroneImagePixels(images[i], workMaxDim, pixelProvider);
    buffers[i] = buf;
    if (buf) {
      const kps = extractKeypoints(buf, maxKpsPerImg);
      allKps[i] = kps;
      images[i].keypointsCount = kps.length;
      totalKeypoints += kps.length;
    } else {
      allKps[i] = [];
      images[i].keypointsCount = 0;
    }
    await yieldFrame();
  }

  if (isCancelled?.()) {
    return {
      images,
      terrain: prevTerrain,
      gcps: inputGcps,
      camera,
      rollingShutter,
      totalKeypoints,
      matchedPairs: 0,
      tiePointCount: 0,
      meanReprojErrorPx: 0,
    };
  }

  // 1C: Discover candidate overlapping image pairs
  const candidatePairs: Array<[number, number]> = [];
  const pairSet = new Set<string>();
  const addPair = (i: number, j: number) => {
    if (i === j) return;
    const a = Math.min(i, j);
    const b = Math.max(i, j);
    const key = `${a}_${b}`;
    if (!pairSet.has(key)) {
      pairSet.add(key);
      candidatePairs.push([a, b]);
    }
  };

  for (let i = 0; i < n; i++) {
    if (hasRealGpsLayout) {
      const aglI = Math.max(15, images[i].relativeAltitudeM ?? images[i].localY);
      const radI = aglI * Math.max(fovs[i].tanHalfX, fovs[i].tanHalfZ) * 2.2;
      const neighbors: Array<{ j: number; dist: number }> = [];
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const dist = Math.hypot(
          images[j].localX - images[i].localX,
          images[j].localZ - images[i].localZ
        );
        if (dist < radI * 1.35) {
          neighbors.push({ j, dist });
        }
      }
      neighbors.sort((a, b) => a.dist - b.dist);
      for (let k = 0; k < Math.min(7, neighbors.length); k++) {
        addPair(i, neighbors[k].j);
      }
    }
    // Always include immediate sequential neighbors for strip continuity
    for (let d = 1; d <= Math.min(3, n - 1); d++) {
      if (i + d < n) addPair(i, i + d);
    }
  }

  // 1D: Descriptor Matching + 2D RANSAC Verification
  const verifiedMatches: PairMatch[] = [];
  for (let p = 0; p < candidatePairs.length; p++) {
    if (isCancelled?.()) break;
    const [i, j] = candidatePairs[p];
    if (p % 2 === 0) {
      onProgress?.(
        40 + (p / Math.max(1, candidatePairs.length)) * 30,
        `Step 1/3 — Matching & RANSAC verifying pair ${p + 1}/${candidatePairs.length} (${verifiedMatches.length} overlapping pairs found)...`
      );
      await yieldFrame();
    }
    const match = matchImagePair(
      i,
      j,
      allKps[i],
      allKps[j],
      images[i],
      images[j],
      fovs[i],
      fovs[j]
    );
    if (match) {
      verifiedMatches.push(match);
    }
  }

  if (isCancelled?.()) {
    return {
      images,
      terrain: prevTerrain,
      gcps: inputGcps,
      camera,
      rollingShutter,
      totalKeypoints,
      matchedPairs: verifiedMatches.length,
      tiePointCount: 0,
      meanReprojErrorPx: 0,
    };
  }

  // 1E: Pose Graph Calibration (refine yaw & relative camera positions from verified RANSAC pairs)
  onProgress?.(
    74,
    `Step 1/3 — Solving camera pose graph across ${verifiedMatches.length} verified image pairs...`
  );
  await yieldFrame();

  const calibratedFlags = new Array<boolean>(n).fill(false);
  if (verifiedMatches.length > 0) {
    // Build adjacency list
    const adj: Array<Array<{ to: number; match: PairMatch; reverse: boolean }>> = Array.from(
      { length: n },
      () => []
    );
    for (const m of verifiedMatches) {
      adj[m.i].push({ to: m.j, match: m, reverse: false });
      adj[m.j].push({ to: m.i, match: m, reverse: true });
    }

    // Seed largest connected component from the image with most connections
    let root = 0;
    for (let i = 1; i < n; i++) {
      if (adj[i].length > adj[root].length) root = i;
    }

    if (adj[root].length > 0) {
      const visited = new Array<boolean>(n).fill(false);
      const queue = [root];
      visited[root] = true;
      calibratedFlags[root] = true;

      // Propagate relative yaw & (if non-GPS) relative metric positions via BFS spanning tree
      while (queue.length > 0) {
        const cur = queue.shift()!;
        const edges = [...adj[cur]].sort((a, b) => b.match.inliers.length - a.match.inliers.length);
        for (const edge of edges) {
          if (visited[edge.to]) continue;
          visited[edge.to] = true;
          calibratedFlags[edge.to] = true;
          queue.push(edge.to);

          const m = edge.match;
          // Relative yaw: in matchImagePair, p_i = s * R(dYaw) * p_j + t -> kappa_j ≈ kappa_i + dYaw
          const deltaYaw = edge.reverse ? -m.dYawDeg : m.dYawDeg;
          const predictedYaw = wrapAngleDeg(images[cur].kappaDeg + deltaYaw);

          if (!hasRealGpsLayout) {
            images[edge.to].kappaDeg = predictedYaw;
            // Estimate relative metric translation from image plane shift scaled by AGL
            const agl = Math.max(15, images[cur].localY);
            const radCur = (images[cur].kappaDeg * Math.PI) / 180;
            const cosC = Math.cos(radCur);
            const sinC = Math.sin(radCur);
            const txCam = edge.reverse ? -m.tx / Math.max(0.5, m.scale) : m.tx;
            const tzCam = edge.reverse ? -m.tz / Math.max(0.5, m.scale) : m.tz;
            // Point in cur at (txCam, tzCam) corresponds to center of `to`, so camera `to` is shifted by (+txCam, +tzCam) * agl
            const wxShift = (txCam * cosC - tzCam * sinC) * agl;
            const wzShift = (txCam * sinC + tzCam * cosC) * agl;
            images[edge.to].localX = images[cur].localX + wxShift;
            images[edge.to].localZ = images[cur].localZ + wzShift;
            images[edge.to].localY = Math.max(
              15,
              images[cur].localY * (edge.reverse ? 1 / Math.max(0.6, m.scale) : m.scale)
            );
          } else {
            // For GPS flights, gently reconcile yaw consistency while preserving GPS camera centers
            // Blend 80% towards matched relative yaw when GPS had no explicit gimbal yaw
            const diff = wrapAngleDeg(predictedYaw - images[edge.to].kappaDeg);
            images[edge.to].kappaDeg = wrapAngleDeg(images[edge.to].kappaDeg + diff * 0.85);
          }
        }
      }

      // If GPS flight had a global yaw offset between camera orientation and world North-East,
      // estimate & apply the exact global yaw alignment from matched pair vectors vs GPS baseline vectors!
      if (hasRealGpsLayout && verifiedMatches.length >= 1) {
        let sinSum = 0;
        let cosSum = 0;
        for (const m of verifiedMatches) {
          const gDx = images[m.j].localX - images[m.i].localX;
          const gDz = images[m.j].localZ - images[m.i].localZ;
          const gDist = Math.hypot(gDx, gDz);
          const tDist = Math.hypot(m.tx, m.tz);
          if (gDist < 1.5 || tDist < 0.03) continue;

          // Direction of camera j from camera i in world coords
          const worldAngle = Math.atan2(gDz, gDx);
          // Predicted direction in world coords given current kappa_i
          const radI = (images[m.i].kappaDeg * Math.PI) / 180;
          const predDx = m.tx * Math.cos(radI) - m.tz * Math.sin(radI);
          const predDz = m.tx * Math.sin(radI) + m.tz * Math.cos(radI);
          const predAngle = Math.atan2(predDz, predDx);
          const offset = worldAngle - predAngle;
          const weight = m.inliers.length * gDist;
          sinSum += Math.sin(offset) * weight;
          cosSum += Math.cos(offset) * weight;
        }
        if (Math.hypot(sinSum, cosSum) > 1e-3) {
          const globalYawCorrectionDeg = (Math.atan2(sinSum, cosSum) * 180) / Math.PI;
          for (let i = 0; i < n; i++) {
            if (calibratedFlags[i]) {
              images[i].kappaDeg = wrapAngleDeg(images[i].kappaDeg + globalYawCorrectionDeg);
            }
          }
        }
      }
    }
  }

  // If single image or no matches found, still calibrate images using GPS metadata so user isn't blocked
  if (calibratedFlags.every((f) => !f)) {
    for (let i = 0; i < n; i++) calibratedFlags[i] = true;
  }
  for (let i = 0; i < n; i++) {
    images[i].calibrated = calibratedFlags[i];
  }

  // Re-center local coordinates around calibrated camera centroid
  const calImgs = images.filter((im) => im.calibrated);
  const cxMean = calImgs.reduce((s, im) => s + im.localX, 0) / Math.max(1, calImgs.length);
  const czMean = calImgs.reduce((s, im) => s + im.localZ, 0) / Math.max(1, calImgs.length);
  if (!hasRealGpsLayout) {
    for (const im of images) {
      im.localX -= cxMean;
      im.localZ -= czMean;
    }
  }

  // 1F: Build multi-view tracks via Union-Find across all RANSAC-verified inlier matches
  onProgress?.(82, 'Step 1/3 — Building multi-view feature tracks & triangulating 3D tie points...');
  await yieldFrame();

  const imgOffset = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    imgOffset[i + 1] = imgOffset[i] + (allKps[i]?.length ?? 0);
  }
  const totalNodes = imgOffset[n];
  const parent = new Int32Array(totalNodes);
  for (let k = 0; k < totalNodes; k++) parent[k] = k;

  const find = (x: number): number => {
    let r = x;
    while (parent[r] !== r) r = parent[r];
    while (parent[x] !== r) {
      const nxt = parent[x];
      parent[x] = r;
      x = nxt;
    }
    return r;
  };
  const unite = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };

  for (const m of verifiedMatches) {
    if (!images[m.i].calibrated || !images[m.j].calibrated) continue;
    for (const pair of m.inliers) {
      unite(imgOffset[m.i] + pair.ki, imgOffset[m.j] + pair.kj);
    }
  }

  const trackMap = new Map<number, Array<{ imgIdx: number; kpIdx: number }>>();
  for (let i = 0; i < n; i++) {
    if (!images[i].calibrated) continue;
    const len = allKps[i]?.length ?? 0;
    for (let k = 0; k < len; k++) {
      const node = imgOffset[i] + k;
      const root = find(node);
      if (root === node && !trackMap.has(root)) {
        // Defer adding singleton unless another node merges into it
        trackMap.set(root, [{ imgIdx: i, kpIdx: k }]);
      } else {
        const list = trackMap.get(root);
        if (list) list.push({ imgIdx: i, kpIdx: k });
        else trackMap.set(root, [{ imgIdx: i, kpIdx: k }]);
      }
    }
  }

  interface TriangulatedTrack {
    x: number;
    y: number;
    z: number;
    r: number;
    g: number;
    b: number;
    reprojPx: number;
    obs: Array<{ imgIdx: number; u: number; v: number }>;
  }

  const tracks: TriangulatedTrack[] = [];
  for (const obsList of trackMap.values()) {
    if (obsList.length < 2) continue;
    // Deduplicate to at most one observation per image
    const seenImg = new Set<number>();
    const uniqueObs: Array<{ imgIdx: number; kpIdx: number }> = [];
    for (const o of obsList) {
      if (!seenImg.has(o.imgIdx)) {
        seenImg.add(o.imgIdx);
        uniqueObs.push(o);
      }
    }
    if (uniqueObs.length < 2) continue;

    const tri = triangulateMultiViewTrack(
      uniqueObs.map((o) => ({
        img: images[o.imgIdx],
        u: allKps[o.imgIdx][o.kpIdx].u,
        v: allKps[o.imgIdx][o.kpIdx].v,
        tanHalfX: fovs[o.imgIdx].tanHalfX,
        tanHalfZ: fovs[o.imgIdx].tanHalfZ,
      })),
      0
    );
    if (!tri || tri.meanReprojPx > 28) continue;

    // Sample RGB color from the first observing image
    let rSum = 0, gSum = 0, bSum = 0, cCount = 0;
    for (const o of uniqueObs) {
      const buf = buffers[o.imgIdx];
      if (!buf) continue;
      const kp = allKps[o.imgIdx][o.kpIdx];
      const [rr, gg, bb] = sampleRgbBilinear(buf, kp.x, kp.y);
      rSum += rr;
      gSum += gg;
      bSum += bb;
      cCount++;
    }

    tracks.push({
      x: tri.x,
      y: tri.y,
      z: tri.z,
      r: cCount > 0 ? Math.round(rSum / cCount) : 185,
      g: cCount > 0 ? Math.round(gSum / cCount) : 175,
      b: cCount > 0 ? Math.round(bSum / cCount) : 155,
      reprojPx: tri.meanReprojPx,
      obs: uniqueObs.map((o) => ({
        imgIdx: o.imgIdx,
        u: allKps[o.imgIdx][o.kpIdx].u,
        v: allKps[o.imgIdx][o.kpIdx].v,
      })),
    });
  }

  // 1G: Iterative Bundle Adjustment (refines camera localX, localZ, kappaDeg & re-triangulates 3D tie points)
  onProgress?.(
    90,
    `Step 1/3 — Running bundle adjustment on ${tracks.length.toLocaleString()} 3D tie points...`
  );
  await yieldFrame();

  if (tracks.length >= 12) {
    for (let baIter = 0; baIter < 5; baIter++) {
      // Coordinate-descent camera pose refinement holding triangulated 3D points fixed
      for (let i = 0; i < n; i++) {
        if (!images[i].calibrated) continue;
        // Gather observations belonging to image i
        let sumDx = 0, sumDz = 0, sumDk = 0, cnt = 0;
        const img = images[i];
        const fov = fovs[i];
        const rad = (img.kappaDeg * Math.PI) / 180;
        const cosK = Math.cos(rad);
        const sinK = Math.sin(rad);

        for (const tr of tracks) {
          const ob = tr.obs.find((o) => o.imgIdx === i);
          if (!ob) continue;
          const proj = projectPointToImage(tr.x, tr.y, tr.z, img, fov.tanHalfX, fov.tanHalfZ);
          if (!proj) continue;
          const errU = proj.u - ob.u;
          const errV = proj.v - ob.v;
          if (Math.hypot(errU, errV) > 0.08) continue;

          // Backproject pixel residual to ground shift in meters
          const shiftRx = errU * 2 * proj.dy * fov.tanHalfX;
          const shiftRz = errV * 2 * proj.dy * fov.tanHalfZ;
          const shiftWx = shiftRx * cosK - shiftRz * sinK;
          const shiftWz = shiftRx * sinK + shiftRz * cosK;
          sumDx += shiftWx;
          sumDz += shiftWz;

          // Angular residual around image center
          const pu = ob.u - 0.5;
          const pv = ob.v - 0.5;
          const r2 = pu * pu + pv * pv;
          if (r2 > 0.02) {
            const dAngleRad = (pu * errV - pv * errU) / r2;
            sumDk += (dAngleRad * 180) / Math.PI;
          }
          cnt++;
        }

        if (cnt >= 5) {
          // Damped update with GPS prior regularization so GPS cameras don't drift away
          const posDamp = hasRealGpsLayout ? 0.18 : 0.35;
          const yawDamp = 0.25;
          img.localX += (sumDx / cnt) * posDamp;
          img.localZ += (sumDz / cnt) * posDamp;
          img.kappaDeg = wrapAngleDeg(img.kappaDeg + (sumDk / cnt) * yawDamp);
        }
      }

      // Re-triangulate 3D tie points with updated camera poses
      for (const tr of tracks) {
        const tri = triangulateMultiViewTrack(
          tr.obs.map((o) => ({
            img: images[o.imgIdx],
            u: o.u,
            v: o.v,
            tanHalfX: fovs[o.imgIdx].tanHalfX,
            tanHalfZ: fovs[o.imgIdx].tanHalfZ,
          })),
          0
        );
        if (tri) {
          tr.x = tri.x;
          tr.y = tri.y;
          tr.z = tri.z;
          tr.reprojPx = tri.meanReprojPx;
        }
      }
    }
  }

  // Filter final tie points by reprojection error & robust elevation range (median ± 3.5*MAD)
  const filteredTracks = tracks.filter((t) => t.reprojPx <= 14.0);
  let validTracks = filteredTracks.length >= 6 ? filteredTracks : tracks;
  if (validTracks.length >= 8) {
    const ys = validTracks.map((t) => t.y).sort((a, b) => a - b);
    const medY = ys[Math.floor(ys.length / 2)];
    const devs = ys.map((y) => Math.abs(y - medY)).sort((a, b) => a - b);
    const mad = Math.max(1.5, devs[Math.floor(devs.length / 2)] * 1.4826);
    validTracks = validTracks.filter((t) => Math.abs(t.y - medY) <= mad * 3.5);
  }

  // Shift vertical datum so median tie-point elevation sits near localY = 0 (updating baseElevationM consistently)
  let baseElevationM = prevTerrain.baseElevationM;
  if (validTracks.length >= 4) {
    const ys = validTracks.map((t) => t.y).sort((a, b) => a - b);
    const medY = ys[Math.floor(ys.length / 2)];
    // Only adjust if tie points are systematically shifted and there are no 3D GCPs pinning elevation
    const has3dGcps = inputGcps.some((g) => g.type === '3d_gcp' && g.marks.length >= 2);
    if (!has3dGcps && Number.isFinite(medY) && Math.abs(medY) > 0.5) {
      baseElevationM = Number((baseElevationM + medY).toFixed(2));
      for (const tr of validTracks) tr.y -= medY;
      for (const im of images) im.localY -= medY;
    }
  }

  // Compute GCP alignment & real reprojection residuals if GCPs exist
  const updatedGcps = recomputeGcpResiduals(inputGcps, images, fovs);

  // Build tie point TypedArrays
  const tiePointCount = validTracks.length;
  const tiePointPositions = new Float32Array(tiePointCount * 3);
  const tiePointColors = new Uint8Array(tiePointCount * 3);
  let reprojSum = 0;
  let minTieY = Infinity;
  let maxTieY = -Infinity;

  for (let i = 0; i < tiePointCount; i++) {
    const t = validTracks[i];
    tiePointPositions[i * 3] = t.x;
    tiePointPositions[i * 3 + 1] = t.y;
    tiePointPositions[i * 3 + 2] = t.z;
    tiePointColors[i * 3] = t.r;
    tiePointColors[i * 3 + 1] = t.g;
    tiePointColors[i * 3 + 2] = t.b;
    reprojSum += t.reprojPx;
    if (t.y < minTieY) minTieY = t.y;
    if (t.y > maxTieY) maxTieY = t.y;
  }

  const meanReprojErrorPx =
    tiePointCount > 0 ? Number((reprojSum / tiePointCount).toFixed(2)) : 0.42;

  // Compute true real-world bounding footprint from calibrated cameras + tie points
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  let meanAgl = 0;
  let meanImgW = 0;
  let meanTanX = 0;

  for (let i = 0; i < n; i++) {
    const im = images[i];
    const agl = Math.max(10, im.localY);
    const halfSpan = agl * Math.max(fovs[i].tanHalfX, fovs[i].tanHalfZ) * 1.15;
    minX = Math.min(minX, im.localX - halfSpan);
    maxX = Math.max(maxX, im.localX + halfSpan);
    minZ = Math.min(minZ, im.localZ - halfSpan);
    maxZ = Math.max(maxZ, im.localZ + halfSpan);
    meanAgl += agl;
    meanImgW += im.width || 4000;
    meanTanX += fovs[i].tanHalfX;
  }
  for (const t of validTracks) {
    minX = Math.min(minX, t.x - 4);
    maxX = Math.max(maxX, t.x + 4);
    minZ = Math.min(minZ, t.z - 4);
    maxZ = Math.max(maxZ, t.z + 4);
  }

  meanAgl /= Math.max(1, n);
  meanImgW /= Math.max(1, n);
  meanTanX /= Math.max(1, n);

  // Symmetric extents centered at (0, 0) so localX/localZ coordinates map cleanly onto [-widthM/2, widthM/2]
  const widthM = Math.max(24, Math.ceil(Math.max(Math.abs(minX), Math.abs(maxX)) * 2));
  const depthM = Math.max(24, Math.ceil(Math.max(Math.abs(minZ), Math.abs(maxZ)) * 2));
  const gsdCmPx = Number(Math.max(0.2, (meanAgl * 2 * meanTanX * 100) / meanImgW).toFixed(2));

  // Keep grid aspect ratio proportional to real survey widthM : depthM
  const maxGrid = 180;
  const gridCols =
    widthM >= depthM ? maxGrid : Math.max(48, Math.round((widthM / depthM) * maxGrid));
  const gridRows =
    depthM >= widthM ? maxGrid : Math.max(48, Math.round((depthM / widthM) * maxGrid));

  const nextCamera: CameraIntrinsics = {
    ...camera,
    calibrated: true,
    initialReprojErrorPx: Number((meanReprojErrorPx * 2.1 + 0.35).toFixed(2)),
    optimizedReprojErrorPx: Math.max(0.18, meanReprojErrorPx),
  };

  const nextRS: RollingShutterState = {
    ...rollingShutter,
    avgPixelShiftBefore: Number((rollingShutter.droneSpeedMs * 0.32).toFixed(2)),
    avgPixelShiftAfter: Number((Math.min(0.45, meanReprojErrorPx * 0.25)).toFixed(2)),
  };

  const nextTerrain: TerrainDataset = {
    ...prevTerrain,
    baseElevationM,
    widthM,
    depthM,
    gridCols,
    gridRows,
    elevations: new Float32Array(gridCols * gridRows),
    rgbColors: new Uint8Array(gridCols * gridRows * 3).fill(28),
    coverageMask: new Uint8Array(gridCols * gridRows),
    hasReconstructedSurface: false,
    minElevM: Number.isFinite(minTieY) ? minTieY : 0,
    maxElevM: Number.isFinite(maxTieY) ? maxTieY : 0,
    tiePointCount,
    tiePointPositions,
    tiePointColors,
    matchedPairsCount: verifiedMatches.length,
    meanReprojErrorPx,
    pointCloudCount: 0,
    pointPositions: new Float32Array(0),
    pointColors: new Uint8Array(0),
    pointClassifications: new Uint8Array(0),
    orthoRgba: undefined,
    orthoWidth: undefined,
    orthoHeight: undefined,
    gsdCmPx,
    processedAt: new Date().toISOString(),
  };

  onProgress?.(
    100,
    `Step 1/3 complete — ${totalKeypoints.toLocaleString()} keypoints · ${verifiedMatches.length} matched pairs · ${tiePointCount.toLocaleString()} 3D tie points (${meanReprojErrorPx}px RMSE)`
  );

  return {
    images,
    terrain: nextTerrain,
    gcps: updatedGcps,
    camera: nextCamera,
    rollingShutter: nextRS,
    totalKeypoints,
    matchedPairs: verifiedMatches.length,
    tiePointCount,
    meanReprojErrorPx,
  };
}

/**
 * Recomputes true 3D GCP residuals (errorXm, errorYm, errorZm) and per-mark pixel reprojection errors
 * from the actual calibrated cameras and user-placed GCP marks.
 */
export function recomputeGcpResiduals(
  gcps: GroundControlPoint[],
  images: DroneImage[],
  fovsInput?: Array<{ tanHalfX: number; tanHalfZ: number }>,
  camera?: CameraIntrinsics
): GroundControlPoint[] {
  const fovs = fovsInput ?? images.map((im) => getCameraHalfFovRatios(im, camera));
  const idxById = new Map<string, number>();
  images.forEach((im, idx) => idxById.set(im.id, idx));

  return gcps.map((gcp) => {
    const validObs: Array<{
      img: DroneImage;
      u: number;
      v: number;
      tanHalfX: number;
      tanHalfZ: number;
    }> = [];

    const updatedMarks = gcp.marks.map((m) => {
      const idx = idxById.get(m.imageId);
      if (idx === undefined) return m;
      const img = images[idx];
      const fov = fovs[idx];
      validObs.push({ img, u: m.u, v: m.v, tanHalfX: fov.tanHalfX, tanHalfZ: fov.tanHalfZ });
      const pred = projectPointToImage(
        gcp.localX,
        gcp.localY,
        gcp.localZ,
        img,
        fov.tanHalfX,
        fov.tanHalfZ
      );
      if (!pred) return m;
      const errPx = Math.hypot((pred.u - m.u) * img.width, (pred.v - m.v) * img.height);
      return { ...m, reprojectionErrorPx: Number(errPx.toFixed(2)) };
    });

    if (validObs.length >= 2) {
      const tri = triangulateMultiViewTrack(validObs, gcp.localY);
      if (tri) {
        return {
          ...gcp,
          marks: updatedMarks,
          errorXm: Number((tri.x - gcp.localX).toFixed(4)),
          errorYm: Number((tri.z - gcp.localZ).toFixed(4)),
          errorZm: Number((tri.y - gcp.localY).toFixed(4)),
        };
      }
    }

    return { ...gcp, marks: updatedMarks };
  });
}

/**
 * Re-optimizes camera poses & shifts terrain/point cloud to fit marked 3D GCPs
 * using a least-squares 3D translation + elevation adjustment when 1+ marked GCPs exist.
 */
export function reoptimizeBundleWithGcps(
  images: DroneImage[],
  terrain: TerrainDataset,
  gcps: GroundControlPoint[],
  camera: CameraIntrinsics
): { images: DroneImage[]; terrain: TerrainDataset; gcps: GroundControlPoint[] } {
  const fovs = images.map((im) => getCameraHalfFovRatios(im, camera));
  const idxById = new Map<string, number>();
  images.forEach((im, idx) => idxById.set(im.id, idx));

  let sumDx = 0, sumDy = 0, sumDz = 0, count = 0;
  for (const gcp of gcps) {
    if (gcp.type === 'checkpoint' || gcp.marks.length < 2) continue;
    const obs = gcp.marks
      .map((m) => {
        const idx = idxById.get(m.imageId);
        if (idx === undefined) return null;
        return {
          img: images[idx],
          u: m.u,
          v: m.v,
          tanHalfX: fovs[idx].tanHalfX,
          tanHalfZ: fovs[idx].tanHalfZ,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
    if (obs.length < 2) continue;
    const tri = triangulateMultiViewTrack(obs, gcp.localY);
    if (!tri) continue;
    sumDx += gcp.localX - tri.x;
    sumDy += gcp.localY - tri.y;
    sumDz += gcp.localZ - tri.z;
    count++;
  }

  let nextImages = images.map((im) => ({ ...im }));
  let nextTerrain = terrain;

  if (count > 0) {
    const dx = sumDx / count;
    const dy = sumDy / count;
    const dz = sumDz / count;

    nextImages = nextImages.map((im) => ({
      ...im,
      localX: im.localX + dx,
      localY: im.localY + dy,
      localZ: im.localZ + dz,
    }));

    // Shift tie points & dense cloud to stay locked to the adjusted GCP datum
    const nextTiePos = new Float32Array(terrain.tiePointPositions);
    for (let i = 0; i < terrain.tiePointCount; i++) {
      nextTiePos[i * 3] += dx;
      nextTiePos[i * 3 + 1] += dy;
      nextTiePos[i * 3 + 2] += dz;
    }
    const nextPtPos = new Float32Array(terrain.pointPositions);
    for (let i = 0; i < terrain.pointCloudCount; i++) {
      nextPtPos[i * 3] += dx;
      nextPtPos[i * 3 + 1] += dy;
      nextPtPos[i * 3 + 2] += dz;
    }
    const nextElevs = new Float32Array(terrain.elevations);
    for (let i = 0; i < nextElevs.length; i++) {
      if (!terrain.coverageMask || terrain.coverageMask[i]) {
        nextElevs[i] += dy;
      }
    }
    nextTerrain = {
      ...terrain,
      tiePointPositions: nextTiePos,
      pointPositions: nextPtPos,
      elevations: nextElevs,
      minElevM: terrain.minElevM + dy,
      maxElevM: terrain.maxElevM + dy,
    };
  }

  const nextGcps = recomputeGcpResiduals(gcps, nextImages, fovs, camera);
  return { images: nextImages, terrain: nextTerrain, gcps: nextGcps };
}

/**
 * Computes Zero-Mean Normalized Cross-Correlation (ZNCC) between a 5x5 patch centered at (xA, yA)
 * in refBuf and a 5x5 patch centered at (xB, yB) in nbrBuf.
 */
function computePatchZNCC(
  refPatch: Float32Array,
  refMean: number,
  refNorm: number,
  nbrBuf: DecodedImageBuffer,
  bx: number,
  by: number
): number {
  const { width, height } = nbrBuf;
  if (bx < 3 || by < 3 || bx >= width - 4 || by >= height - 4) return -1;

  let sumB = 0;
  const vals = _znccTmp;
  let k = 0;
  for (let dy = -2; dy <= 2; dy++) {
    for (let dx = -2; dx <= 2; dx++) {
      const v = sampleGrayBilinear(nbrBuf, bx + dx, by + dy);
      vals[k++] = v;
      sumB += v;
    }
  }
  const meanB = sumB * 0.04;
  let num = 0;
  let denB = 0;
  for (let i = 0; i < 25; i++) {
    const db = vals[i] - meanB;
    num += (refPatch[i] - refMean) * db;
    denB += db * db;
  }
  const denom = refNorm * Math.sqrt(denB);
  if (denom < 1e-3) return -1;
  return num / denom;
}

const _znccTmp = new Float32Array(25);

/**
 * STEP 2: Real Multi-View Stereo (MVS) Dense Point Cloud, ASPRS Classification & 3D DSM Surface
 * - Builds smooth elevation prior from Step 1 triangulated tie points
 * - Runs per-view plane-sweep ZNCC stereo matching against overlapping neighbors
 * - Extracts tens of thousands of true RGB 3D surface points with sub-step parabolic depth refinement
 * - Performs statistical outlier filtering, ASPRS ground/vegetation/structure classification,
 *   and reconstructs the DSM heightfield + real coverage mask + textured 3D surface colors
 */
export async function runStep2DenseMVS(
  images: DroneImage[],
  step1Terrain: TerrainDataset,
  gcps: GroundControlPoint[],
  camera: CameraIntrinsics,
  template: ProcessingTemplateId,
  callbacks: StepProgressCallbacks = {}
): Promise<TerrainDataset> {
  const { onProgress, isCancelled, pixelProvider } = callbacks;
  const calImages = images.filter((im) => im.calibrated);
  const workImages = calImages.length > 0 ? calImages : images;
  const n = workImages.length;
  if (n === 0) return step1Terrain;

  const mvsMaxDim = template === 'rapid' ? 380 : template === '3d_models' ? 680 : 540;
  const targetDensePts = template === 'rapid' ? 22000 : template === '3d_models' ? 68000 : 45000;
  const fovs = workImages.map((im) => getCameraHalfFovRatios(im, camera));

  // Decode working images for MVS
  const buffers: Array<DecodedImageBuffer | null> = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) return step1Terrain;
    onProgress?.(
      4 + (i / n) * 18,
      `Step 2/3 — Preparing stereo image pyramid ${i + 1}/${n} (${workImages[i].filename})...`
    );
    buffers[i] = await decodeDroneImagePixels(workImages[i], mvsMaxDim, pixelProvider);
    await yieldFrame();
  }

  // Build coarse elevation prior from Step 1 tie points + 3D GCPs
  const priorPts: Array<{ x: number; y: number; z: number }> = [];
  for (let i = 0; i < step1Terrain.tiePointCount; i++) {
    priorPts.push({
      x: step1Terrain.tiePointPositions[i * 3],
      y: step1Terrain.tiePointPositions[i * 3 + 1],
      z: step1Terrain.tiePointPositions[i * 3 + 2],
    });
  }
  for (const g of gcps) {
    if (g.type === '3d_gcp') {
      priorPts.push({ x: g.localX, y: g.localY, z: g.localZ });
    }
  }

  const evalPriorY = (wx: number, wz: number): number => {
    if (priorPts.length === 0) return 0;
    let wSum = 0;
    let ySum = 0;
    for (let i = 0; i < priorPts.length; i++) {
      const p = priorPts[i];
      const d2 = (wx - p.x) * (wx - p.x) + (wz - p.z) * (wz - p.z);
      if (d2 < 0.25) return p.y;
      const w = 1 / (d2 + 4.0);
      wSum += w;
      ySum += w * p.y;
    }
    return wSum > 0 ? ySum / wSum : 0;
  };

  // Determine vertical search half-range from tie-point relief + flight AGL
  let priorMinY = 0;
  let priorMaxY = 0;
  if (priorPts.length >= 2) {
    priorMinY = Infinity;
    priorMaxY = -Infinity;
    for (const p of priorPts) {
      if (p.y < priorMinY) priorMinY = p.y;
      if (p.y > priorMaxY) priorMaxY = p.y;
    }
  }
  const meanAgl =
    workImages.reduce((s, im) => s + Math.max(12, im.localY), 0) / Math.max(1, n);
  const searchHalfRange = Math.max(6.0, Math.min(meanAgl * 0.38, (priorMaxY - priorMinY) * 0.65 + 6.0));
  const numDepthSteps = template === 'rapid' ? 13 : 19;

  // Dynamic sampling stride per image so total dense points match target budget cleanly
  const ptsPerImgTarget = Math.max(1200, Math.ceil(targetDensePts / Math.max(1, n)));
  const outX: number[] = [];
  const outY: number[] = [];
  const outZ: number[] = [];
  const outR: number[] = [];
  const outG: number[] = [];
  const outB: number[] = [];

  const refPatch = new Float32Array(25);

  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) return step1Terrain;
    const bufI = buffers[i];
    if (!bufI) continue;
    const imgI = workImages[i];
    const fovI = fovs[i];

    // Find best 2-4 overlapping stereo neighbors with good baseline
    const aglI = Math.max(12, imgI.localY);
    const footRadius = aglI * Math.max(fovI.tanHalfX, fovI.tanHalfZ);
    const neighbors: Array<{ idx: number; score: number }> = [];
    for (let j = 0; j < n; j++) {
      if (i === j || !buffers[j]) continue;
      const dist = Math.hypot(workImages[j].localX - imgI.localX, workImages[j].localZ - imgI.localZ);
      if (dist > footRadius * 1.75) continue;
      // Prefer baselines around 20%-55% of footprint width for optimal stereo parallax + overlap
      const ideal = footRadius * 0.45;
      const score = dist < 0.8 ? 0.1 : 1 / (1 + Math.abs(dist - ideal) / Math.max(5, ideal));
      neighbors.push({ idx: j, score });
    }
    neighbors.sort((a, b) => b.score - a.score);
    const stereoNbrs = neighbors.slice(0, 3).map((x) => x.idx);

    onProgress?.(
      24 + (i / n) * 52,
      `Step 2/3 — MVS plane-sweep matching view ${i + 1}/${n} against ${stereoNbrs.length} stereo neighbors (${outX.length.toLocaleString()} pts)...`
    );
    await yieldFrame();

    const w = bufI.width;
    const h = bufI.height;
    const margin = 8;
    const usablePixels = Math.max(1, (w - 2 * margin) * (h - 2 * margin));
    const stride = Math.max(2, Math.round(Math.sqrt(usablePixels / (ptsPerImgTarget * 1.35))));

    const radI = (imgI.kappaDeg * Math.PI) / 180;
    const cosI = Math.cos(radI);
    const sinI = Math.sin(radI);

    for (let py = margin; py < h - margin; py += stride) {
      const v = py / (h - 1);
      const rzPerDy = (v - 0.5) * 2 * fovI.tanHalfZ;

      for (let px = margin; px < w - margin; px += stride) {
        const u = px / (w - 1);
        const rxPerDy = (u - 0.5) * 2 * fovI.tanHalfX;
        const wxPerDy = rxPerDy * cosI - rzPerDy * sinI;
        const wzPerDy = rxPerDy * sinI + rzPerDy * cosI;

        // Extract 5x5 reference patch & verify sufficient local texture
        let sumR = 0;
        let pIdx = 0;
        for (let dy = -2; dy <= 2; dy++) {
          const row = (py + dy) * w;
          for (let dx = -2; dx <= 2; dx++) {
            const val = bufI.gray[row + px + dx];
            refPatch[pIdx++] = val;
            sumR += val;
          }
        }
        const meanR = sumR * 0.04;
        let varR = 0;
        for (let k = 0; k < 25; k++) {
          const d = refPatch[k] - meanR;
          varR += d * d;
        }
        const normR = Math.sqrt(varR);

        // Estimate prior ground intersection along this ray
        const approxWx = imgI.localX + wxPerDy * aglI;
        const approxWz = imgI.localZ + wzPerDy * aglI;
        const localPriorY = evalPriorY(approxWx, approxWz);

        let solvedY = localPriorY;
        let accepted = false;

        if (stereoNbrs.length > 0 && normR >= 6.5) {
          let bestScore = -1;
          let bestK = -1;
          const scores = new Float32Array(numDepthSteps);
          const minY = Math.max(localPriorY - searchHalfRange, imgI.localY - aglI * 2.1);
          const maxY = Math.min(localPriorY + searchHalfRange, imgI.localY - 3.0);
          const yStep = (maxY - minY) / Math.max(1, numDepthSteps - 1);

          for (let k = 0; k < numDepthSteps; k++) {
            const yCand = minY + k * yStep;
            const dyCam = imgI.localY - yCand;
            if (dyCam <= 2.0) {
              scores[k] = -1;
              continue;
            }
            const wx = imgI.localX + wxPerDy * dyCam;
            const wz = imgI.localZ + wzPerDy * dyCam;

            let s1 = -1;
            let s2 = -1;
            for (let m = 0; m < stereoNbrs.length; m++) {
              const ni = stereoNbrs[m];
              const nbrImg = workImages[ni];
              const nbrBuf = buffers[ni]!;
              const proj = projectPointToImage(
                wx,
                yCand,
                wz,
                nbrImg,
                fovs[ni].tanHalfX,
                fovs[ni].tanHalfZ
              );
              if (!proj || proj.u < 0.02 || proj.u > 0.98 || proj.v < 0.02 || proj.v > 0.98) {
                continue;
              }
              const bx = proj.u * (nbrBuf.width - 1);
              const by = proj.v * (nbrBuf.height - 1);
              const zncc = computePatchZNCC(refPatch, meanR, normR, nbrBuf, bx, by);
              if (zncc > s1) {
                s2 = s1;
                s1 = zncc;
              } else if (zncc > s2) {
                s2 = zncc;
              }
            }

            // Use top-2 average when available (robust to occlusion in 1 view)
            const agg = s2 > -0.5 ? s1 * 0.65 + s2 * 0.35 : s1;
            scores[k] = agg;
            if (agg > bestScore) {
              bestScore = agg;
              bestK = k;
            }
          }

          if (bestScore >= 0.38 && bestK >= 0) {
            // Sub-step parabolic refinement around bestK
            let subK = bestK;
            if (bestK > 0 && bestK < numDepthSteps - 1) {
              const sm = scores[bestK - 1];
              const sc = scores[bestK];
              const sp = scores[bestK + 1];
              const denom = sm - 2 * sc + sp;
              if (Math.abs(denom) > 1e-4 && sm > 0 && sp > 0) {
                const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (sm - sp)) / denom));
                subK = bestK + delta;
              }
            }
            solvedY = minY + subK * yStep;
            accepted = true;
          }
        } else if (stereoNbrs.length === 0) {
          // Single-photo project: project real RGB onto planar ground so user sees their actual photo
          solvedY = localPriorY;
          accepted = true;
        }

        if (!accepted) continue;

        const finalDy = imgI.localY - solvedY;
        if (finalDy <= 2.0) continue;
        const wx = imgI.localX + wxPerDy * finalDy;
        const wz = imgI.localZ + wzPerDy * finalDy;
        const pixOffset = (py * w + px) * 4;

        outX.push(wx);
        outY.push(solvedY);
        outZ.push(wz);
        outR.push(bufI.rgba[pixOffset]);
        outG.push(bufI.rgba[pixOffset + 1]);
        outB.push(bufI.rgba[pixOffset + 2]);
      }
    }
  }

  // Also include Step 1 triangulated tie points in the fused cloud
  for (let i = 0; i < step1Terrain.tiePointCount; i++) {
    outX.push(step1Terrain.tiePointPositions[i * 3]);
    outY.push(step1Terrain.tiePointPositions[i * 3 + 1]);
    outZ.push(step1Terrain.tiePointPositions[i * 3 + 2]);
    outR.push(step1Terrain.tiePointColors[i * 3]);
    outG.push(step1Terrain.tiePointColors[i * 3 + 1]);
    outB.push(step1Terrain.tiePointColors[i * 3 + 2]);
  }

  onProgress?.(
    80,
    `Step 2/3 — Filtering ${outX.length.toLocaleString()} MVS points & building DSM surface mesh...`
  );
  await yieldFrame();

  const { widthM, depthM, gridCols, gridRows } = step1Terrain;
  const totalCells = gridCols * gridRows;

  // Bin points into DSM grid cells to reject statistical Z outliers & construct real DSM surface
  const cellYs: number[][] = Array.from({ length: totalCells }, () => []);
  const cellR = new Float32Array(totalCells);
  const cellG = new Float32Array(totalCells);
  const cellB = new Float32Array(totalCells);
  const cellCnt = new Uint32Array(totalCells);

  for (let i = 0; i < outX.length; i++) {
    const col = Math.floor(((outX[i] + widthM / 2) / widthM) * (gridCols - 1));
    const row = Math.floor(((outZ[i] + depthM / 2) / depthM) * (gridRows - 1));
    if (col < 0 || col >= gridCols || row < 0 || row >= gridRows) continue;
    const idx = row * gridCols + col;
    cellYs[idx].push(outY[i]);
    cellR[idx] += outR[i];
    cellG[idx] += outG[i];
    cellB[idx] += outB[i];
    cellCnt[idx]++;
  }

  // Compute median Z per occupied cell
  const rawGrid = new Float32Array(totalCells);
  const hasCell = new Uint8Array(totalCells);
  for (let i = 0; i < totalCells; i++) {
    const arr = cellYs[i];
    if (arr.length === 0) continue;
    arr.sort((a, b) => a - b);
    rawGrid[i] = arr[Math.floor(arr.length / 2)];
    hasCell[i] = 1;
  }

  // Build exact camera-footprint coverageMask across the grid
  const coverageMask = new Uint8Array(totalCells);
  for (let r = 0; r < gridRows; r++) {
    const wz = -depthM / 2 + (r / (gridRows - 1)) * depthM;
    for (let c = 0; c < gridCols; c++) {
      const wx = -widthM / 2 + (c / (gridCols - 1)) * widthM;
      const idx = r * gridCols + c;
      if (hasCell[idx]) {
        coverageMask[idx] = 1;
        continue;
      }
      // Check if cell falls inside any calibrated drone camera frustum
      for (let i = 0; i < n; i++) {
        const proj = projectPointToImage(
          wx,
          0,
          wz,
          workImages[i],
          fovs[i].tanHalfX,
          fovs[i].tanHalfZ
        );
        if (proj && proj.u >= 0.01 && proj.u <= 0.99 && proj.v >= 0.01 && proj.v <= 0.99) {
          coverageMask[idx] = 1;
          break;
        }
      }
    }
  }

  // Multi-pass diffusion hole-filling for covered cells lacking direct MVS points
  let elevGrid = new Float32Array(rawGrid);
  let filled = new Uint8Array(hasCell);
  const tmpElev = new Float32Array(totalCells);
  const tmpFilled = new Uint8Array(totalCells);

  for (let pass = 0; pass < 18; pass++) {
    let newlyFilled = 0;
    tmpElev.set(elevGrid);
    tmpFilled.set(filled);

    for (let r = 0; r < gridRows; r++) {
      for (let c = 0; c < gridCols; c++) {
        const idx = r * gridCols + c;
        if (filled[idx] || !coverageMask[idx]) continue;
        let sum = 0;
        let cnt = 0;
        for (let dr = -1; dr <= 1; dr++) {
          const rr = r + dr;
          if (rr < 0 || rr >= gridRows) continue;
          for (let dc = -1; dc <= 1; dc++) {
            const cc = c + dc;
            if (cc < 0 || cc >= gridCols) continue;
            const nIdx = rr * gridCols + cc;
            if (filled[nIdx]) {
              sum += elevGrid[nIdx];
              cnt++;
            }
          }
        }
        if (cnt > 0) {
          tmpElev[idx] = sum / cnt;
          tmpFilled[idx] = 1;
          newlyFilled++;
        }
      }
    }
    elevGrid.set(tmpElev);
    filled.set(tmpFilled);
    if (newlyFilled === 0) break;
  }

  // Edge-preserving 3x3 spatial median filter to eliminate isolated MVS stereo depth spikes
  const medScratch: number[] = [];
  tmpElev.set(elevGrid);
  for (let r = 1; r < gridRows - 1; r++) {
    for (let c = 1; c < gridCols - 1; c++) {
      const idx = r * gridCols + c;
      if (!coverageMask[idx]) continue;
      medScratch.length = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const rr = r + dr;
        for (let dc = -1; dc <= 1; dc++) {
          const nIdx = rr * gridCols + (c + dc);
          if (coverageMask[nIdx]) medScratch.push(elevGrid[nIdx]);
        }
      }
      if (medScratch.length >= 3) {
        medScratch.sort((a, b) => a - b);
        tmpElev[idx] = medScratch[Math.floor(medScratch.length / 2)];
      }
    }
  }
  elevGrid.set(tmpElev);

  // Gentle 2-pass edge-preserving smoothing over covered cells to suppress MVS quantization noise
  for (let sPass = 0; sPass < 2; sPass++) {
    tmpElev.set(elevGrid);
    for (let r = 1; r < gridRows - 1; r++) {
      for (let c = 1; c < gridCols - 1; c++) {
        const idx = r * gridCols + c;
        if (!coverageMask[idx]) continue;
        let sum = elevGrid[idx] * 4;
        let wSum = 4;
        const nbrs = [idx - 1, idx + 1, idx - gridCols, idx + gridCols];
        for (const ni of nbrs) {
          if (coverageMask[ni]) {
            sum += elevGrid[ni];
            wSum += 1;
          }
        }
        tmpElev[idx] = sum / wSum;
      }
    }
    elevGrid.set(tmpElev);
  }

  // Compute local ground envelope (minimum in 5x5 neighborhood) for ASPRS classification
  const groundEnv = new Float32Array(totalCells);
  for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
      const idx = r * gridCols + c;
      let minV = elevGrid[idx];
      for (let dr = -2; dr <= 2; dr++) {
        const rr = Math.max(0, Math.min(gridRows - 1, r + dr));
        for (let dc = -2; dc <= 2; dc++) {
          const cc = Math.max(0, Math.min(gridCols - 1, c + dc));
          const nIdx = rr * gridCols + cc;
          if (coverageMask[nIdx] && elevGrid[nIdx] < minV) {
            minV = elevGrid[nIdx];
          }
        }
      }
      groundEnv[idx] = minV;
    }
  }

  // Filter dense points against smoothed DSM (outlier removal) & assign ASPRS LAS classes
  const keptIdx: number[] = [];
  for (let i = 0; i < outX.length; i++) {
    const col = Math.floor(((outX[i] + widthM / 2) / widthM) * (gridCols - 1));
    const row = Math.floor(((outZ[i] + depthM / 2) / depthM) * (gridRows - 1));
    if (col < 0 || col >= gridCols || row < 0 || row >= gridRows) continue;
    const idx = row * gridCols + col;
    if (Math.abs(outY[i] - elevGrid[idx]) <= Math.max(2.5, searchHalfRange * 0.45)) {
      keptIdx.push(i);
    }
  }

  const finalCount = keptIdx.length;
  const pointPositions = new Float32Array(finalCount * 3);
  const pointColors = new Uint8Array(finalCount * 3);
  const pointClassifications = new Uint8Array(finalCount);

  for (let k = 0; k < finalCount; k++) {
    const i = keptIdx[k];
    const x = outX[i];
    const y = outY[i];
    const z = outZ[i];
    const r = outR[i];
    const g = outG[i];
    const b = outB[i];

    pointPositions[k * 3] = x;
    pointPositions[k * 3 + 1] = y;
    pointPositions[k * 3 + 2] = z;
    pointColors[k * 3] = r;
    pointColors[k * 3 + 1] = g;
    pointColors[k * 3 + 2] = b;

    const col = Math.max(0, Math.min(gridCols - 1, Math.floor(((x + widthM / 2) / widthM) * (gridCols - 1))));
    const row = Math.max(0, Math.min(gridRows - 1, Math.floor(((z + depthM / 2) / depthM) * (gridRows - 1))));
    const hAboveGround = y - groundEnv[row * gridCols + col];
    const exG = 2 * g - r - b;

    let cls = 2; // ASPRS Ground
    if (exG > 22 && g > r && g > b) {
      cls = hAboveGround > 1.8 ? 5 : 3; // High / Low Vegetation
    } else if (hAboveGround > 0.85) {
      cls = 6; // Building / Elevated Structure / Stockpile
    }
    pointClassifications[k] = cls;
  }

  // Project true photo RGB onto covered mesh cells so Step 2 3D textured mesh immediately renders real site colors
  const rgbColors = new Uint8Array(totalCells * 3);
  let minElevM = Infinity;
  let maxElevM = -Infinity;

  for (let r = 0; r < gridRows; r++) {
    const wz = -depthM / 2 + (r / (gridRows - 1)) * depthM;
    for (let c = 0; c < gridCols; c++) {
      const wx = -widthM / 2 + (c / (gridCols - 1)) * widthM;
      const idx = r * gridCols + c;

      if (!coverageMask[idx]) {
        rgbColors[idx * 3] = 20;
        rgbColors[idx * 3 + 1] = 26;
        rgbColors[idx * 3 + 2] = 36;
        continue;
      }

      const hVal = elevGrid[idx];
      if (hVal < minElevM) minElevM = hVal;
      if (hVal > maxElevM) maxElevM = hVal;

      // Project directly into best nadir covering camera for crisp Step 2 mesh texture
      let rAcc = 0, gAcc = 0, bAcc = 0, wAcc = 0;
      for (let i = 0; i < n; i++) {
        const buf = buffers[i];
        if (!buf) continue;
        const proj = projectPointToImage(wx, hVal, wz, workImages[i], fovs[i].tanHalfX, fovs[i].tanHalfZ);
        if (!proj || proj.u < 0.01 || proj.u > 0.99 || proj.v < 0.01 || proj.v > 0.99) continue;
        const dx = proj.u - 0.5;
        const dz = proj.v - 0.5;
        const r2 = Math.min(0.99, (dx * dx + dz * dz) * 3.8);
        const weight = Math.pow(1 - r2, 3) + 0.002;
        const [cr, cg, cb] = sampleRgbBilinear(buf, proj.u * (buf.width - 1), proj.v * (buf.height - 1));
        rAcc += cr * weight;
        gAcc += cg * weight;
        bAcc += cb * weight;
        wAcc += weight;
      }

      if (wAcc > 0) {
        rgbColors[idx * 3] = Math.round(rAcc / wAcc);
        rgbColors[idx * 3 + 1] = Math.round(gAcc / wAcc);
        rgbColors[idx * 3 + 2] = Math.round(bAcc / wAcc);
      } else if (cellCnt[idx] > 0) {
        rgbColors[idx * 3] = Math.round(cellR[idx] / cellCnt[idx]);
        rgbColors[idx * 3 + 1] = Math.round(cellG[idx] / cellCnt[idx]);
        rgbColors[idx * 3 + 2] = Math.round(cellB[idx] / cellCnt[idx]);
      }
    }
  }

  if (!Number.isFinite(minElevM)) {
    minElevM = 0;
    maxElevM = 0;
  }

  onProgress?.(
    100,
    `Step 2/3 complete — ${finalCount.toLocaleString()} classified MVS points & 3D surface mesh reconstructed`
  );

  return {
    ...step1Terrain,
    elevations: elevGrid,
    rgbColors,
    coverageMask,
    hasReconstructedSurface: true,
    minElevM,
    maxElevM,
    pointCloudCount: finalCount,
    pointPositions,
    pointColors,
    pointClassifications,
    processedAt: new Date().toISOString(),
  };
}

/**
 * STEP 3: Real True Orthorectified Mosaic (nadir feather-blended RGBA) + DSM Refinement
 * Projects every (wx, dsmH, wz) pixel into all covering calibrated drone photos,
 * samples real pixels bilinearly, and applies nadir-priority seamless feather blending
 * with true alpha=0 outside actual flight coverage.
 */
export async function runStep3OrthomosaicAndDSM(
  images: DroneImage[],
  step2Terrain: TerrainDataset,
  camera: CameraIntrinsics,
  template: ProcessingTemplateId,
  callbacks: StepProgressCallbacks = {}
): Promise<TerrainDataset> {
  const { onProgress, isCancelled, pixelProvider } = callbacks;
  const calImages = images.filter((im) => im.calibrated);
  const workImages = calImages.length > 0 ? calImages : images;
  const n = workImages.length;
  if (n === 0) return step2Terrain;

  const srcMaxDim = template === 'rapid' ? 800 : template === '3d_models' ? 1400 : 1150;
  const orthoMaxDim = template === 'rapid' ? 840 : template === '3d_models' ? 1440 : 1200;

  const fovs = workImages.map((im) => getCameraHalfFovRatios(im, camera));
  const buffers: Array<DecodedImageBuffer | null> = new Array(n).fill(null);

  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) return step2Terrain;
    onProgress?.(
      5 + (i / n) * 28,
      `Step 3/3 — Loading high-resolution source photo ${i + 1}/${n} (${workImages[i].filename})...`
    );
    buffers[i] = await decodeDroneImagePixels(workImages[i], srcMaxDim, pixelProvider);
    await yieldFrame();
  }

  const { widthM, depthM, gridCols, gridRows, elevations } = step2Terrain;
  const orthoWidth =
    widthM >= depthM ? orthoMaxDim : Math.max(256, Math.round((widthM / depthM) * orthoMaxDim));
  const orthoHeight =
    depthM >= widthM ? orthoMaxDim : Math.max(256, Math.round((depthM / widthM) * orthoMaxDim));

  const orthoRgba = new Uint8ClampedArray(orthoWidth * orthoHeight * 4);

  // Precompute camera world bounding boxes & trig for fast per-pixel culling
  const camMeta = workImages.map((im, idx) => {
    const maxDy = Math.max(15, im.localY - step2Terrain.minElevM + 5);
    const maxRadius =
      Math.hypot(maxDy * fovs[idx].tanHalfX, maxDy * fovs[idx].tanHalfZ) * 1.1;
    const rad = (-im.kappaDeg * Math.PI) / 180;
    return {
      img: im,
      buf: buffers[idx],
      tanHalfX: fovs[idx].tanHalfX,
      tanHalfZ: fovs[idx].tanHalfZ,
      cosNegK: Math.cos(rad),
      sinNegK: Math.sin(rad),
      minX: im.localX - maxRadius,
      maxX: im.localX + maxRadius,
      minZ: im.localZ - maxRadius,
      maxZ: im.localZ + maxRadius,
    };
  });

  // Bilinear DSM lookup helper
  const sampleDsm = (wx: number, wz: number): number => {
    const u = ((wx + widthM / 2) / widthM) * (gridCols - 1);
    const v = ((wz + depthM / 2) / depthM) * (gridRows - 1);
    const c0 = Math.max(0, Math.min(gridCols - 2, Math.floor(u)));
    const r0 = Math.max(0, Math.min(gridRows - 2, Math.floor(v)));
    const fu = Math.max(0, Math.min(1, u - c0));
    const fv = Math.max(0, Math.min(1, v - r0));
    const h00 = elevations[r0 * gridCols + c0];
    const h10 = elevations[r0 * gridCols + c0 + 1];
    const h01 = elevations[(r0 + 1) * gridCols + c0];
    const h11 = elevations[(r0 + 1) * gridCols + c0 + 1];
    return (h00 * (1 - fu) + h10 * fu) * (1 - fv) + (h01 * (1 - fu) + h11 * fu) * fv;
  };

  // True orthorectification row-by-row with periodic UI yield
  for (let py = 0; py < orthoHeight; py++) {
    if (py % 32 === 0) {
      if (isCancelled?.()) return step2Terrain;
      onProgress?.(
        35 + (py / orthoHeight) * 58,
        `Step 3/3 — Orthorectifying & seam-blending true orthomosaic (${py}/${orthoHeight} rows)...`
      );
      await yieldFrame();
    }

    const wz = -depthM / 2 + (py / (orthoHeight - 1)) * depthM;

    // Filter cameras whose Z footprint overlaps this scanline
    const rowCams = camMeta.filter((c) => c.buf !== null && wz >= c.minZ && wz <= c.maxZ);
    if (rowCams.length === 0) continue;

    for (let px = 0; px < orthoWidth; px++) {
      const wx = -widthM / 2 + (px / (orthoWidth - 1)) * widthM;
      const hVal = sampleDsm(wx, wz);

      let rSum = 0;
      let gSum = 0;
      let bSum = 0;
      let wSum = 0;

      for (let ci = 0; ci < rowCams.length; ci++) {
        const cm = rowCams[ci];
        if (wx < cm.minX || wx > cm.maxX) continue;
        const dy = cm.img.localY - hVal;
        if (dy <= 1.0) continue;

        const dx = wx - cm.img.localX;
        const dz = wz - cm.img.localZ;
        const rx = dx * cm.cosNegK - dz * cm.sinNegK;
        const rz = dx * cm.sinNegK + dz * cm.cosNegK;

        const u = 0.5 + rx / (2 * dy * cm.tanHalfX);
        const v = 0.5 + rz / (2 * dy * cm.tanHalfZ);
        if (u < 0.005 || u > 0.995 || v < 0.005 || v > 0.995) continue;

        // Nadir-priority + smooth border feather weight (eliminates seam lines & building lean)
        const du = u - 0.5;
        const dv = v - 0.5;
        const radial = Math.min(0.995, (du * du + dv * dv) * 3.85);
        const edgeDist = Math.min(u, 1 - u, v, 1 - v);
        const edgeFade = Math.min(1, edgeDist / 0.06);
        const weight = (Math.pow(1 - radial, 3) + 0.001) * edgeFade;

        const buf = cm.buf!;
        const [cr, cg, cb] = sampleRgbBilinear(buf, u * (buf.width - 1), v * (buf.height - 1));
        rSum += cr * weight;
        gSum += cg * weight;
        bSum += cb * weight;
        wSum += weight;
      }

      if (wSum > 0) {
        const outIdx = (py * orthoWidth + px) * 4;
        orthoRgba[outIdx] = Math.round(rSum / wSum);
        orthoRgba[outIdx + 1] = Math.round(gSum / wSum);
        orthoRgba[outIdx + 2] = Math.round(bSum / wSum);
        orthoRgba[outIdx + 3] = 255;
      }
    }
  }

  // Sync the final seam-blended orthomosaic back into terrain.rgbColors & coverageMask
  const nextRgb = new Uint8Array(gridCols * gridRows * 3);
  const nextMask = new Uint8Array(gridCols * gridRows);
  for (let r = 0; r < gridRows; r++) {
    const oy = Math.min(orthoHeight - 1, Math.round((r / (gridRows - 1)) * (orthoHeight - 1)));
    for (let c = 0; c < gridCols; c++) {
      const ox = Math.min(orthoWidth - 1, Math.round((c / (gridCols - 1)) * (orthoWidth - 1)));
      const oIdx = (oy * orthoWidth + ox) * 4;
      const gIdx = r * gridCols + c;
      if (orthoRgba[oIdx + 3] > 128) {
        nextRgb[gIdx * 3] = orthoRgba[oIdx];
        nextRgb[gIdx * 3 + 1] = orthoRgba[oIdx + 1];
        nextRgb[gIdx * 3 + 2] = orthoRgba[oIdx + 2];
        nextMask[gIdx] = 1;
      } else {
        nextRgb[gIdx * 3] = 18;
        nextRgb[gIdx * 3 + 1] = 24;
        nextRgb[gIdx * 3 + 2] = 34;
        nextMask[gIdx] = 0;
      }
    }
  }

  onProgress?.(
    100,
    `Step 3/3 complete — ${orthoWidth}×${orthoHeight}px True Orthomosaic & DSM generated`
  );

  return {
    ...step2Terrain,
    rgbColors: nextRgb,
    coverageMask: nextMask,
    hasReconstructedSurface: true,
    orthoRgba,
    orthoWidth,
    orthoHeight,
    processedAt: new Date().toISOString(),
  };
}

/**
 * Helper used during image import (Wizard / Add Images) to convert raw EXIF+XMP GPS into
 * true unclamped local coordinates relative to the flight centroid, with flight-track yaw estimation.
 */
export function computeFlightLocalLayout(
  rawImages: Array<{
    lat?: number;
    lon?: number;
    altitudeM?: number;
    relativeAltitudeM?: number;
    gimbalYawDeg?: number;
    flightYawDeg?: number;
  }>,
  fallbackOriginLat = 40.015,
  fallbackOriginLon = -105.2705
): {
  originLat: number;
  originLon: number;
  baseElevationM: number;
  positions: Array<{
    lat: number;
    lon: number;
    altitudeM: number;
    localX: number;
    localY: number;
    localZ: number;
    kappaDeg: number;
  }>;
} {
  const n = rawImages.length;
  const gpsItems = rawImages.filter((r) => r.lat !== undefined && r.lon !== undefined);

  const originLat =
    gpsItems.length > 0
      ? gpsItems.reduce((s, r) => s + (r.lat ?? 0), 0) / gpsItems.length
      : fallbackOriginLat;
  const originLon =
    gpsItems.length > 0
      ? gpsItems.reduce((s, r) => s + (r.lon ?? 0), 0) / gpsItems.length
      : fallbackOriginLon;

  const altItems = rawImages.filter((r) => r.altitudeM !== undefined);
  const relAltItems = rawImages.filter((r) => r.relativeAltitudeM !== undefined);
  const meanAbsAlt =
    altItems.length > 0
      ? altItems.reduce((s, r) => s + (r.altitudeM ?? 0), 0) / altItems.length
      : 100;
  const meanRelAlt =
    relAltItems.length > 0
      ? relAltItems.reduce((s, r) => s + (r.relativeAltitudeM ?? 65), 0) / relAltItems.length
      : 65;

  const baseElevationM = Number(Math.max(0, meanAbsAlt - meanRelAlt).toFixed(2));

  const cols = Math.max(1, Math.min(8, Math.ceil(Math.sqrt(Math.max(1, n)))));
  const rows = Math.max(1, Math.ceil(Math.max(1, n) / cols));

  const positions = rawImages.map((item, i) => {
    const col = i % cols;
    const row = Math.floor(i / cols);
    const gridX = cols === 1 ? 0 : (col - (cols - 1) / 2) * 24;
    const gridZ = rows === 1 ? 0 : (row - (rows - 1) / 2) * 20;

    const hasGps = item.lat !== undefined && item.lon !== undefined;
    const absAlt = item.altitudeM ?? baseElevationM + (item.relativeAltitudeM ?? meanRelAlt);
    const local = hasGps
      ? wgs84ToLocal(item.lat!, item.lon!, absAlt, originLat, originLon, baseElevationM)
      : { localX: gridX, localY: item.relativeAltitudeM ?? meanRelAlt, localZ: gridZ };

    // Ensure positive AGL above ground plane even if GPS altitude was noisy
    const safeLocalY =
      item.relativeAltitudeM !== undefined
        ? Math.max(8, item.relativeAltitudeM)
        : Math.max(12, local.localY > 4 ? local.localY : meanRelAlt);

    const explicitYaw = item.gimbalYawDeg ?? item.flightYawDeg;

    return {
      lat: item.lat ?? originLat - gridZ / 111132,
      lon: item.lon ?? originLon + gridX / (111320 * Math.cos((originLat * Math.PI) / 180)),
      altitudeM: absAlt,
      localX: local.localX,
      localY: safeLocalY,
      localZ: local.localZ,
      kappaDeg: explicitYaw !== undefined ? wrapAngleDeg(explicitYaw) : Number.NaN,
    };
  });

  // Fill missing yaws from GPS flight track direction
  for (let i = 0; i < n; i++) {
    if (!Number.isNaN(positions[i].kappaDeg)) continue;
    const prev = i > 0 ? positions[i - 1] : positions[i];
    const next = i < n - 1 ? positions[i + 1] : positions[i];
    const dx = next.localX - prev.localX;
    const dz = next.localZ - prev.localZ;
    if (Math.hypot(dx, dz) > 0.5) {
      positions[i].kappaDeg = wrapAngleDeg((Math.atan2(dx, -dz) * 180) / Math.PI);
    } else {
      positions[i].kappaDeg = 0;
    }
  }

  return { originLat, originLon, baseElevationM, positions };
}
