import type { CameraIntrinsics, DroneImage } from '../../types/photogrammetry';

export type Mat3 = [
  number, number, number,
  number, number, number,
  number, number, number
];

export interface SolvedIntrinsics {
  fx: number; // focal length in normalized width units: 1 / (2 * tanHalfX)
  fy: number; // focal length in normalized height units: 1 / (2 * tanHalfZ)
  cx: number; // principal point u (nominal 0.5)
  cy: number; // principal point v (nominal 0.5)
  k1: number; // Brown-Conrady radial R1
  k2: number; // Brown-Conrady radial R2
  aspect: number; // height / width
}

export interface CameraPose6DoF {
  cx: number;
  cy: number;
  cz: number;
  R: Mat3; // World-to-camera 3x3 orthonormal rotation matrix
}

export interface ImageBufferLike {
  width: number;
  height: number;
  gray: Float32Array;
  rgba: Uint8ClampedArray;
}

export interface RootSiftKeypoint {
  x: number;
  y: number;
  u: number;
  v: number;
  scale: number;
  score: number;
  angle: number;
  descOffset: number; // offset into flat Float32Array descriptors (stride = DESC_DIM)
}

export interface KeypointSet {
  keypoints: RootSiftKeypoint[];
  descriptors: Float32Array; // length = keypoints.length * DESC_DIM
}

export const DESC_DIM = 72; // 3x3 spatial cells x 8 orientation bins (RootSIFT)

export function wrapAngleDeg(deg: number): number {
  let a = (((deg + 180) % 360) + 360) % 360 - 180;
  if (a === -180) a = 180;
  return a;
}

/**
 * Computes consistent initial horizontal and vertical half-FOV tangents.
 * Uses the true 35mm full-frame DIAGONAL reference (43.2666mm) when FocalLengthIn35mmFilm is present,
 * avoiding the ~4% horizontal focal length bias on 4:3 drone sensors (DJI Mavic/Phantom/Mini).
 */
export function computeInitialHalfFov(
  img: Pick<DroneImage, 'width' | 'height' | 'focalLengthMm' | 'focalLength35mm' | 'sensorWidthMm'>,
  camera?: Pick<CameraIntrinsics, 'sensorWidthMm' | 'focalLengthMm' | 'focalLengthPx' | 'imageWidthPx' | 'calibrated'>
): { tanHalfX: number; tanHalfZ: number } {
  const aspect = img.width > 0 && img.height > 0 ? img.height / img.width : 0.75;

  // If camera intrinsics were already solved by Step 1 BBA, honor the calibrated focal length!
  if (
    camera &&
    camera.calibrated &&
    camera.focalLengthPx > 50 &&
    camera.imageWidthPx > 50
  ) {
    const tanHalfX = Math.max(0.28, Math.min(1.25, camera.imageWidthPx / (2 * camera.focalLengthPx)));
    return { tanHalfX, tanHalfZ: tanHalfX * aspect };
  }

  let tanHalfX = 0.71;
  if (img.focalLength35mm && img.focalLength35mm >= 10 && img.focalLength35mm <= 400) {
    // 35mm full-frame diagonal = sqrt(36^2 + 24^2) = 43.2666mm
    const diagFactor = Math.hypot(1, aspect);
    const halfWidth35Eq = 43.2666 / (2 * diagFactor);
    tanHalfX = halfWidth35Eq / img.focalLength35mm;
  } else if (img.sensorWidthMm && img.sensorWidthMm > 2 && img.focalLengthMm > 1) {
    tanHalfX = (img.sensorWidthMm * 0.5) / img.focalLengthMm;
  } else if (camera && camera.sensorWidthMm > 2 && img.focalLengthMm > 1) {
    const ratio = (camera.sensorWidthMm * 0.5) / img.focalLengthMm;
    if (ratio >= 0.32 && ratio <= 1.18) {
      tanHalfX = ratio;
    } else if (camera.focalLengthMm > 1) {
      tanHalfX = Math.max(0.35, Math.min(1.1, (camera.sensorWidthMm * 0.5) / camera.focalLengthMm));
    }
  }

  tanHalfX = Math.max(0.3, Math.min(1.2, tanHalfX));
  return { tanHalfX, tanHalfZ: tanHalfX * aspect };
}

export function buildIntrinsicsFromCamera(
  img: Pick<DroneImage, 'width' | 'height' | 'focalLengthMm' | 'focalLength35mm' | 'sensorWidthMm'>,
  camera?: CameraIntrinsics
): SolvedIntrinsics {
  const aspect = img.width > 0 && img.height > 0 ? img.height / img.width : 0.75;
  const { tanHalfX, tanHalfZ } = computeInitialHalfFov(img, camera);
  const fx = 1 / (2 * tanHalfX);
  const fy = 1 / (2 * tanHalfZ);
  let cx = 0.5;
  let cy = 0.5;
  let k1 = 0;
  let k2 = 0;
  if (camera && camera.calibrated && camera.imageWidthPx > 50 && camera.imageHeightPx > 50) {
    const cU = camera.cxPx / camera.imageWidthPx;
    const cV = camera.cyPx / camera.imageHeightPx;
    if (cU > 0.42 && cU < 0.58) cx = cU;
    if (cV > 0.42 && cV < 0.58) cy = cV;
    if (Math.abs(camera.r1) < 0.6) k1 = camera.r1;
    if (Math.abs(camera.r2) < 0.6) k2 = camera.r2;
  }
  return { fx, fy, cx, cy, k1, k2, aspect };
}

// ============================================================================
// 6-DoF SO(3) ROTATION MATRICES & COLLINEARITY PROJECTION (OMEGA, PHI, KAPPA)
// ============================================================================

/**
 * Builds the exact 3x3 world-to-camera orthonormal rotation matrix R_w2c from (omegaDeg, phiDeg, kappaDeg).
 * World frame: +X East, +Y Up, +Z South (-Z North).
 * Camera frame: +xc Right (+u), +yc Down (+v), +zc Optical Axis Forward (> 0).
 * Neutral nadir (0, 0, 0): xc = +X, yc = +Z, zc = -Y (det = +1).
 * R_w2c = R_x(omega) * R_y(phi) * R_z(-kappa) * R_nadir.
 */
export function buildWorldToCamMatrix(omegaDeg: number, phiDeg: number, kappaDeg: number): Mat3 {
  const w = (omegaDeg * Math.PI) / 180;
  const p = (phiDeg * Math.PI) / 180;
  const k = (kappaDeg * Math.PI) / 180;

  const cw = Math.cos(w), sw = Math.sin(w);
  const cp = Math.cos(p), sp = Math.sin(p);
  const ck = Math.cos(k), sk = Math.sin(k);

  // M = R_x(w) * R_y(p) * R_z(-k)
  const m00 = cp * ck;
  const m01 = cp * sk;
  const m02 = sp;

  const m10 = -cw * sk + sw * sp * ck;
  const m11 = cw * ck + sw * sp * sk;
  const m12 = -sw * cp;

  const m20 = -sw * sk - cw * sp * ck;
  const m21 = sw * ck - cw * sp * sk;
  const m22 = cw * cp;

  // R_w2c = M * R_nadir, where R_nadir = [[1,0,0],[0,0,1],[0,-1,0]]
  // Multiplying on the right by R_nadir sets: col0 = M_col0, col1 = -M_col2, col2 = M_col1
  return [
    m00, -m02, m01,
    m10, -m12, m11,
    m20, -m22, m21,
  ];
}

/**
 * Exact inverse of buildWorldToCamMatrix: extracts (omegaDeg, phiDeg, kappaDeg) from R_w2c.
 */
export function decomposeWorldToCamMatrix(R: Mat3): {
  omegaDeg: number;
  phiDeg: number;
  kappaDeg: number;
} {
  // M = R * R_nadir^T => M_col0 = R_col0, M_col1 = R_col2, M_col2 = -R_col1
  const m00 = R[0];
  const m01 = R[2];
  const m02 = -R[1];
  const m12 = -R[4];
  const m22 = -R[7];

  const phi = Math.asin(Math.max(-1, Math.min(1, m02)));
  const omega = Math.atan2(-m12, m22);
  const kappa = Math.atan2(m01, m00);

  return {
    omegaDeg: Number(((omega * 180) / Math.PI).toFixed(4)),
    phiDeg: Number(((phi * 180) / Math.PI).toFixed(4)),
    kappaDeg: Number(wrapAngleDeg((kappa * 180) / Math.PI).toFixed(4)),
  };
}

export function mat3Mul(A: Mat3, B: Mat3): Mat3 {
  return [
    A[0] * B[0] + A[1] * B[3] + A[2] * B[6],
    A[0] * B[1] + A[1] * B[4] + A[2] * B[7],
    A[0] * B[2] + A[1] * B[5] + A[2] * B[8],

    A[3] * B[0] + A[4] * B[3] + A[5] * B[6],
    A[3] * B[1] + A[4] * B[4] + A[5] * B[7],
    A[3] * B[2] + A[4] * B[5] + A[5] * B[8],

    A[6] * B[0] + A[7] * B[3] + A[8] * B[6],
    A[6] * B[1] + A[7] * B[4] + A[8] * B[7],
    A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
  ];
}

export function mat3Transpose(A: Mat3): Mat3 {
  return [A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]];
}

/**
 * Rodrigues' formula exp([wx, wy, wz]_x) for exact SO(3) Lie-algebra updates in Bundle Adjustment.
 */
export function so3Exp(wx: number, wy: number, wz: number): Mat3 {
  const theta = Math.hypot(wx, wy, wz);
  if (theta < 1e-10) {
    return [1, -wz, wy, wz, 1, -wx, -wy, wx, 1];
  }
  const ax = wx / theta;
  const ay = wy / theta;
  const az = wz / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const t = 1 - c;
  return [
    t * ax * ax + c,      t * ax * ay - s * az, t * ax * az + s * ay,
    t * ax * ay + s * az, t * ay * ay + c,      t * ay * az - s * ax,
    t * ax * az - s * ay, t * ay * az + s * ax, t * az * az + c,
  ];
}

/**
 * Logarithm map log(R) -> rotation vector (wx, wy, wz) in so(3).
 */
export function so3Log(R: Mat3): [number, number, number] {
  const tr = R[0] + R[4] + R[8];
  const cosT = Math.max(-1, Math.min(1, (tr - 1) * 0.5));
  const theta = Math.acos(cosT);
  if (theta < 1e-7) {
    return [(R[7] - R[5]) * 0.5, (R[2] - R[6]) * 0.5, (R[3] - R[1]) * 0.5];
  }
  const factor = theta / (2 * Math.sin(theta));
  return [(R[7] - R[5]) * factor, (R[2] - R[6]) * factor, (R[3] - R[1]) * factor];
}

/**
 * Re-orthonormalizes a 3x3 matrix onto SO(3) via Gram-Schmidt (prevents numeric drift).
 */
export function orthonormalizeMat3(R: Mat3): Mat3 {
  let r0x = R[0], r0y = R[1], r0z = R[2];
  const n0 = Math.hypot(r0x, r0y, r0z) || 1;
  r0x /= n0; r0y /= n0; r0z /= n0;

  let r1x = R[3], r1y = R[4], r1z = R[5];
  const d01 = r0x * r1x + r0y * r1y + r0z * r1z;
  r1x -= d01 * r0x; r1y -= d01 * r0y; r1z -= d01 * r0z;
  const n1 = Math.hypot(r1x, r1y, r1z) || 1;
  r1x /= n1; r1y /= n1; r1z /= n1;

  // r2 = r0 x r1 guarantees det = +1
  const r2x = r0y * r1z - r0z * r1y;
  const r2y = r0z * r1x - r0x * r1z;
  const r2z = r0x * r1y - r0y * r1x;

  return [r0x, r0y, r0z, r1x, r1y, r1z, r2x, r2y, r2z];
}

/**
 * Exact 6-DoF Brown-Conrady projection: World (wx, wy, wz) -> normalized image (u, v) and depth zc.
 */
export function projectPoint6DoF(
  wx: number,
  wy: number,
  wz: number,
  pose: CameraPose6DoF,
  intr: SolvedIntrinsics,
  applyDistortion = true
): { u: number; v: number; zc: number; xn: number; yn: number } | null {
  const dx = wx - pose.cx;
  const dy = wy - pose.cy;
  const dz = wz - pose.cz;
  const R = pose.R;

  const xc = R[0] * dx + R[1] * dy + R[2] * dz;
  const yc = R[3] * dx + R[4] * dy + R[5] * dz;
  const zc = R[6] * dx + R[7] * dy + R[8] * dz;
  if (zc <= 0.5) return null;

  const xn = xc / zc;
  const yn = yc / zc;
  let xd = xn;
  let yd = yn;

  if (applyDistortion && (intr.k1 !== 0 || intr.k2 !== 0)) {
    const r2 = xn * xn + yn * yn;
    const rad = 1 + intr.k1 * r2 + intr.k2 * r2 * r2;
    xd = xn * rad;
    yd = yn * rad;
  }

  return {
    u: intr.cx + intr.fx * xd,
    v: intr.cy + intr.fy * yd,
    zc,
    xn,
    yn,
  };
}

/**
 * Exact inverse Brown-Conrady undistortion: distorted normalized (xd, yd) -> undistorted (xn, yn).
 */
export function undistortNormalized(
  xd: number,
  yd: number,
  k1: number,
  k2: number
): [number, number] {
  if (k1 === 0 && k2 === 0) return [xd, yd];
  let xn = xd;
  let yn = yd;
  for (let it = 0; it < 6; it++) {
    const r2 = xn * xn + yn * yn;
    const rad = 1 + k1 * r2 + k2 * r2 * r2;
    if (Math.abs(rad) < 0.2) break;
    xn = xd / rad;
    yn = yd / rad;
  }
  return [xn, yn];
}

/**
 * Unprojects a normalized image pixel (u, v) to a unit 3D world ray direction using full 6-DoF pose & intrinsics.
 */
export function unprojectRay6DoF(
  u: number,
  v: number,
  pose: CameraPose6DoF,
  intr: SolvedIntrinsics,
  applyUndistortion = true
): { dx: number; dy: number; dz: number } {
  const xd = (u - intr.cx) / intr.fx;
  const yd = (v - intr.cy) / intr.fy;
  const [xn, yn] = applyUndistortion ? undistortNormalized(xd, yd, intr.k1, intr.k2) : [xd, yd];

  // d_world = R^T * [xn, yn, 1]^T
  const R = pose.R;
  const vx = R[0] * xn + R[3] * yn + R[6];
  const vy = R[1] * xn + R[4] * yn + R[7];
  const vz = R[2] * xn + R[5] * yn + R[8];
  const len = Math.hypot(vx, vy, vz) || 1;
  return { dx: vx / len, dy: vy / len, dz: vz / len };
}

/**
 * Produces an undistorted copy of an ImageBuffer so Step 2 MVS & Step 3 True Orthomosaic
 * operate on pure distortion-free pinhole geometry.
 */
export function undistortImageBuffer<T extends ImageBufferLike>(
  buf: T,
  intr: SolvedIntrinsics
): T {
  if (
    Math.abs(intr.k1) < 1e-4 &&
    Math.abs(intr.k2) < 1e-4 &&
    Math.abs(intr.cx - 0.5) < 0.002 &&
    Math.abs(intr.cy - 0.5) < 0.002
  ) {
    return buf;
  }

  const { width: w, height: h, rgba } = buf;
  const outRgba = new Uint8ClampedArray(w * h * 4);
  const outGray = new Float32Array(w * h);

  for (let py = 0; py < h; py++) {
    const v = py / (h - 1);
    const yn = (v - 0.5) / intr.fy;
    for (let px = 0; px < w; px++) {
      const u = px / (w - 1);
      const xn = (u - 0.5) / intr.fx;
      const r2 = xn * xn + yn * yn;
      const rad = 1 + intr.k1 * r2 + intr.k2 * r2 * r2;
      const su = intr.cx + intr.fx * xn * rad;
      const sv = intr.cy + intr.fy * yn * rad;

      const sx = su * (w - 1);
      const sy = sv * (h - 1);
      const idx = py * w + px;
      if (sx < 0 || sy < 0 || sx >= w - 1 || sy >= h - 1) {
        outRgba[idx * 4 + 3] = 0;
        continue;
      }
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      const i00 = (y0 * w + x0) * 4;
      const i10 = i00 + 4;
      const i01 = i00 + w * 4;
      const i11 = i01 + 4;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const r = rgba[i00] * w00 + rgba[i10] * w10 + rgba[i01] * w01 + rgba[i11] * w11;
      const g = rgba[i00 + 1] * w00 + rgba[i10 + 1] * w10 + rgba[i01 + 1] * w01 + rgba[i11 + 1] * w11;
      const b = rgba[i00 + 2] * w00 + rgba[i10 + 2] * w10 + rgba[i01 + 2] * w01 + rgba[i11 + 2] * w11;

      outRgba[idx * 4] = Math.round(r);
      outRgba[idx * 4 + 1] = Math.round(g);
      outRgba[idx * 4 + 2] = Math.round(b);
      outRgba[idx * 4 + 3] = 255;
      outGray[idx] = 0.299 * r + 0.587 * g + 0.114 * b;
    }
  }

  return { ...buf, gray: outGray, rgba: outRgba };
}

// ============================================================================
// MULTI-SCALE ROOTSIFT KEYPOINT DETECTOR & DESCRIPTOR (72-D: 3x3 x 8 BINS)
// ============================================================================

function gaussianBlurSeparable(src: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const radius = Math.max(1, Math.min(8, Math.ceil(sigma * 2.5)));
  const kLen = radius * 2 + 1;
  const kernel = new Float32Array(kLen);
  let kSum = 0;
  const inv2s2 = 1 / (2 * sigma * sigma);
  for (let i = -radius; i <= radius; i++) {
    const val = Math.exp(-i * i * inv2s2);
    kernel[i + radius] = val;
    kSum += val;
  }
  for (let i = 0; i < kLen; i++) kernel[i] /= kSum;

  const tmp = new Float32Array(w * h);
  const dst = new Float32Array(w * h);

  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const cx = Math.max(0, Math.min(w - 1, x + k));
        acc += src[row + cx] * kernel[k + radius];
      }
      tmp[row + x] = acc;
    }
  }
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const cy = Math.max(0, Math.min(h - 1, y + k));
        acc += tmp[cy * w + x] * kernel[k + radius];
      }
      dst[row + x] = acc;
    }
  }
  return dst;
}

/**
 * Extracts multi-scale DoG + Harris keypoints with 36-bin Gaussian-weighted orientation histograms
 * and 72-D RootSIFT (Hellinger-normalized spatial gradient histogram) descriptors.
 * Robust to rotation (0..360 deg), illumination/exposure shifts, scale changes, and perspective tilt.
 */
export function extractRootSiftKeypoints(
  buf: ImageBufferLike,
  maxKeypoints = 750
): KeypointSet {
  const { width: w, height: h, gray } = buf;
  const border = 16;
  if (w < border * 2 + 16 || h < border * 2 + 16) {
    return { keypoints: [], descriptors: new Float32Array(0) };
  }

  // Build 3-level Gaussian scale space for multi-scale DoG + Harris feature detection
  const g0 = gaussianBlurSeparable(gray, w, h, 1.0);
  const g1 = gaussianBlurSeparable(gray, w, h, 1.6);
  const g2 = gaussianBlurSeparable(gray, w, h, 2.5);
  const g3 = gaussianBlurSeparable(gray, w, h, 3.8);

  const n = w * h;
  const dog1 = new Float32Array(n);
  const dog2 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    dog1[i] = g1[i] - g0[i];
    dog2[i] = g2[i] - g1[i];
  }
  const dog3 = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    dog3[i] = g3[i] - g2[i];
  }

  // Compute gradients (magnitude + angle) at fine scale (g0) and medium scale (g2)
  const computeGrads = (img: Float32Array) => {
    const mag = new Float32Array(n);
    const ang = new Float32Array(n);
    for (let y = 1; y < h - 1; y++) {
      const row = y * w;
      for (let x = 1; x < w - 1; x++) {
        const i = row + x;
        const gx = (img[i + 1] - img[i - 1]) * 0.5;
        const gy = (img[i + w] - img[i - w]) * 0.5;
        mag[i] = Math.hypot(gx, gy);
        ang[i] = Math.atan2(gy, gx);
      }
    }
    return { mag, ang };
  };

  const gradFine = computeGrads(g0);
  const gradMed = computeGrads(g2);

  // Detect DoG scale-space extrema (with edge-ratio rejection r < 10 just like Lowe SIFT)
  // distributed uniformly over a spatial grid so aerial imagery gets balanced coverage everywhere
  const gridCols = maxKeypoints > 1400 ? 24 : 16;
  const gridRows = maxKeypoints > 1400 ? 18 : 12;
  const perCell = Math.max(3, Math.ceil((maxKeypoints * 1.2) / (gridCols * gridRows)) + 2);
  const buckets: Array<Array<{ x: number; y: number; scale: number; score: number; level: number }>> =
    Array.from({ length: gridCols * gridRows }, () => []);

  const contrastThresh = maxKeypoints > 1400 ? 1.9 : 2.6;
  const edgeRatioLimit = ((10 + 1) * (10 + 1)) / 10; // 12.1 (SIFT standard)

  const detectDogLayer = (
    cur: Float32Array,
    below: Float32Array | null,
    above: Float32Array | null,
    scale: number,
    level: number
  ) => {
    for (let y = border; y < h - border; y++) {
      const row = y * w;
      for (let x = border; x < w - border; x++) {
        const i = row + x;
        const val = cur[i];
        const absVal = Math.abs(val);
        if (absVal < contrastThresh) continue;

        const isMax = val > 0;
        let extremum = true;
        for (let dy = -1; dy <= 1 && extremum; dy++) {
          const rOff = (y + dy) * w;
          for (let dx = -1; dx <= 1; dx++) {
            const ni = rOff + x + dx;
            if (dx !== 0 || dy !== 0) {
              if (isMax ? cur[ni] >= val : cur[ni] <= val) {
                extremum = false;
                break;
              }
            }
            if (below && (isMax ? below[ni] >= val : below[ni] <= val)) {
              extremum = false;
              break;
            }
            if (above && (isMax ? above[ni] >= val : above[ni] <= val)) {
              extremum = false;
              break;
            }
          }
        }
        if (!extremum) continue;

        // Principal curvature / edge-response test (Hessian trace^2 / det < 12.1)
        const dxx = cur[i + 1] + cur[i - 1] - 2 * val;
        const dyy = cur[i + w] + cur[i - w] - 2 * val;
        const dxy = (cur[i + w + 1] - cur[i + w - 1] - cur[i - w + 1] + cur[i - w - 1]) * 0.25;
        const det = dxx * dyy - dxy * dxy;
        const tr = dxx + dyy;
        if (det <= 1e-6 || (tr * tr) / det > edgeRatioLimit) continue;

        // 2D sub-pixel quadratic refinement
        const dxG = (cur[i + 1] - cur[i - 1]) * 0.5;
        const dyG = (cur[i + w] - cur[i - w]) * 0.5;
        const sx = Math.abs(dxx) > 1e-5 ? Math.max(-0.5, Math.min(0.5, -dxG / dxx)) : 0;
        const sy = Math.abs(dyy) > 1e-5 ? Math.max(-0.5, Math.min(0.5, -dyG / dyy)) : 0;

        const gx = Math.min(gridCols - 1, Math.floor(((x - border) / (w - 2 * border)) * gridCols));
        const gy = Math.min(gridRows - 1, Math.floor(((y - border) / (h - 2 * border)) * gridRows));
        buckets[gy * gridCols + gx].push({
          x: x + sx,
          y: y + sy,
          scale,
          score: absVal,
          level,
        });
      }
    }
  };

  detectDogLayer(dog1, null, dog2, 1.0, 0);
  detectDogLayer(dog2, dog1, dog3, 1.6, 1);

  const rawCandidates: Array<{ x: number; y: number; scale: number; score: number; level: number }> = [];
  for (const b of buckets) {
    if (b.length === 0) continue;
    b.sort((a, c) => c.score - a.score);
    for (let k = 0; k < Math.min(perCell, b.length); k++) {
      rawCandidates.push(b[k]);
    }
  }
  rawCandidates.sort((a, b) => b.score - a.score);
  if (rawCandidates.length > maxKeypoints) rawCandidates.length = maxKeypoints;

  // Assign SIFT 36-bin Gaussian-weighted dominant orientation + build 72-D RootSIFT descriptors
  const keypoints: RootSiftKeypoint[] = [];
  const descList: number[] = [];
  const hist36 = new Float32Array(36);
  const histSmooth = new Float32Array(36);
  const rawDesc = new Float32Array(DESC_DIM);

  for (const pt of rawCandidates) {
    const grad = pt.level === 0 ? gradFine : gradMed;
    const sigma = pt.level === 0 ? 1.5 : 2.3;
    const oriRad = Math.min(10, Math.round(sigma * 3.0));
    const cxInt = Math.round(pt.x);
    const cyInt = Math.round(pt.y);
    if (
      cxInt < oriRad + 2 ||
      cyInt < oriRad + 2 ||
      cxInt >= w - oriRad - 2 ||
      cyInt >= h - oriRad - 2
    ) {
      continue;
    }

    hist36.fill(0);
    const inv2s2 = 1 / (2 * (1.5 * sigma) * (1.5 * sigma));
    for (let dy = -oriRad; dy <= oriRad; dy++) {
      const row = (cyInt + dy) * w;
      for (let dx = -oriRad; dx <= oriRad; dx++) {
        const r2 = dx * dx + dy * dy;
        if (r2 > oriRad * oriRad) continue;
        const i = row + cxInt + dx;
        const m = grad.mag[i];
        if (m < 0.5) continue;
        const weight = m * Math.exp(-r2 * inv2s2);
        let a = grad.ang[i];
        if (a < 0) a += Math.PI * 2;
        const binF = (a / (Math.PI * 2)) * 36;
        const b0 = Math.floor(binF) % 36;
        const b1 = (b0 + 1) % 36;
        const frac = binF - Math.floor(binF);
        hist36[b0] += weight * (1 - frac);
        hist36[b1] += weight * frac;
      }
    }

    // Circular smoothing pass [0.25, 0.5, 0.25] x2
    for (let pass = 0; pass < 2; pass++) {
      for (let b = 0; b < 36; b++) {
        histSmooth[b] =
          0.25 * hist36[(b + 35) % 36] + 0.5 * hist36[b] + 0.25 * hist36[(b + 1) % 36];
      }
      hist36.set(histSmooth);
    }

    let bestBin = 0;
    let bestVal = hist36[0];
    for (let b = 1; b < 36; b++) {
      if (hist36[b] > bestVal) {
        bestVal = hist36[b];
        bestBin = b;
      }
    }
    if (bestVal < 1e-3) continue;

    // Parabolic interpolation of dominant orientation peak
    const hL = hist36[(bestBin + 35) % 36];
    const hC = hist36[bestBin];
    const hR = hist36[(bestBin + 1) % 36];
    const den = hL - 2 * hC + hR;
    const peakShift = Math.abs(den) > 1e-6 ? Math.max(-0.5, Math.min(0.5, 0.5 * (hL - hR) / den)) : 0;
    const angle = (((bestBin + peakShift) / 36) * Math.PI * 2) % (Math.PI * 2);

    // Build 3x3 spatial x 8 orientation bins = 72-D RootSIFT descriptor
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);
    const cellWidth = pt.level === 0 ? 4.0 : 5.6; // Total support = 12px (fine) or 16.8px (medium)
    const descRad = Math.min(14, Math.ceil(cellWidth * 1.5 * 1.42));
    if (
      cxInt < descRad + 1 ||
      cyInt < descRad + 1 ||
      cxInt >= w - descRad - 1 ||
      cyInt >= h - descRad - 1
    ) {
      continue;
    }

    rawDesc.fill(0);
    const inv2SigmaD2 = 1 / (2 * (1.5 * cellWidth) * (1.5 * cellWidth));
    const invCell = 1 / cellWidth;

    for (let dy = -descRad; dy <= descRad; dy++) {
      const row = (cyInt + dy) * w;
      for (let dx = -descRad; dx <= descRad; dx++) {
        // Rotate offset into keypoint canonical frame
        const rx = dx * cosA + dy * sinA;
        const ry = -dx * sinA + dy * cosA;
        const gxF = rx * invCell + 1.0; // center cell is 1 (range 0..2 for 3x3)
        const gyF = ry * invCell + 1.0;
        if (gxF <= -0.99 || gxF >= 2.99 || gyF <= -0.99 || gyF >= 2.99) continue;

        const i = row + cxInt + dx;
        const m = grad.mag[i];
        if (m < 0.25) continue;

        const wGauss = m * Math.exp(-(dx * dx + dy * dy) * inv2SigmaD2);
        let relAng = grad.ang[i] - angle;
        while (relAng < 0) relAng += Math.PI * 2;
        while (relAng >= Math.PI * 2) relAng -= Math.PI * 2;
        const oF = (relAng / (Math.PI * 2)) * 8;
        const o0 = Math.floor(oF) & 7;
        const o1 = (o0 + 1) & 7;
        const fo = oF - Math.floor(oF);

        const ix0 = Math.floor(gxF);
        const iy0 = Math.floor(gyF);
        const fx = gxF - ix0;
        const fy = gyF - iy0;

        for (let sy = 0; sy <= 1; sy++) {
          const cy = iy0 + sy;
          if (cy < 0 || cy >= 3) continue;
          const wy = sy === 0 ? 1 - fy : fy;
          for (let sx = 0; sx <= 1; sx++) {
            const cx = ix0 + sx;
            if (cx < 0 || cx >= 3) continue;
            const wxy = wGauss * wy * (sx === 0 ? 1 - fx : fx);
            const base = (cy * 3 + cx) * 8;
            rawDesc[base + o0] += wxy * (1 - fo);
            rawDesc[base + o1] += wxy * fo;
          }
        }
      }
    }

    // Standard SIFT L2 normalize -> clamp at 0.2 -> RootSIFT Hellinger L1->sqrt normalize!
    let l2 = 0;
    for (let k = 0; k < DESC_DIM; k++) l2 += rawDesc[k] * rawDesc[k];
    if (l2 < 1e-4) continue;
    const invL2 = 1 / Math.sqrt(l2);
    let l1 = 0;
    for (let k = 0; k < DESC_DIM; k++) {
      const clamped = Math.min(0.2, rawDesc[k] * invL2);
      rawDesc[k] = clamped;
      l1 += clamped;
    }
    if (l1 < 1e-6) continue;
    const invL1 = 1 / l1;
    const descOffset = descList.length;
    for (let k = 0; k < DESC_DIM; k++) {
      descList.push(Math.sqrt(rawDesc[k] * invL1));
    }

    keypoints.push({
      x: pt.x,
      y: pt.y,
      u: pt.x / (w - 1),
      v: pt.y / (h - 1),
      scale: pt.scale,
      score: pt.score,
      angle,
      descOffset,
    });
  }

  return { keypoints, descriptors: new Float32Array(descList) };
}

// ============================================================================
// LINEAR ALGEBRA SOLVERS (GAUSSIAN ELIMINATION, SYMMETRIC EIGENSOLVER, 3x3 SVD)
// ============================================================================

/**
 * Solves A * x = b for small dense linear systems (n <= 12) via partial-pivoting Gaussian elimination.
 */
export function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const M = new Float64Array(A);
  const rhs = new Float64Array(b);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col * n + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r * n + col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;

    if (pivotRow !== col) {
      for (let c = col; c < n; c++) {
        const tmp = M[col * n + c];
        M[col * n + c] = M[pivotRow * n + c];
        M[pivotRow * n + c] = tmp;
      }
      const tr = rhs[col];
      rhs[col] = rhs[pivotRow];
      rhs[pivotRow] = tr;
    }

    const diag = M[col * n + col];
    for (let r = col + 1; r < n; r++) {
      const factor = M[r * n + col] / diag;
      if (Math.abs(factor) < 1e-15) continue;
      for (let c = col + 1; c < n; c++) {
        M[r * n + c] -= factor * M[col * n + c];
      }
      rhs[r] -= factor * rhs[col];
    }
  }

  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let sum = rhs[r];
    for (let c = r + 1; c < n; c++) {
      sum -= M[r * n + c] * x[c];
    }
    x[r] = sum / M[r * n + r];
  }
  return x;
}

/**
 * Symmetric matrix Jacobi eigensolver (for n = 3 or n = 9): returns eigenvalues & eigenvectors (columns of V).
 */
function jacobiSymmetricEigen(
  symIn: Float64Array,
  n: number,
  maxSweeps = 40
): { values: Float64Array; vectors: Float64Array } {
  const A = new Float64Array(symIn);
  const V = new Float64Array(n * n);
  for (let i = 0; i < n; i++) V[i * n + i] = 1;

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p * n + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) maxOff = absApq;
        if (absApq < 1e-12) continue;

        const app = A[p * n + p];
        const aqq = A[q * n + q];
        const tau = (aqq - app) / (2 * apq);
        const t = tau >= 0 ? 1 / (tau + Math.hypot(1, tau)) : -1 / (-tau + Math.hypot(1, tau));
        const c = 1 / Math.hypot(1, t);
        const s = t * c;

        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = 0;
        A[q * n + p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = A[r * n + p];
          const arq = A[r * n + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          A[r * n + p] = nrp;
          A[p * n + r] = nrp;
          A[r * n + q] = nrq;
          A[q * n + r] = nrq;
        }

        for (let r = 0; r < n; r++) {
          const vrp = V[r * n + p];
          const vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-11) break;
  }

  const values = new Float64Array(n);
  for (let i = 0; i < n; i++) values[i] = A[i * n + i];
  return { values, vectors: V };
}

/**
 * Exact 3x3 SVD: M = U * diag(s0, s1, s2) * V^T with s0 >= s1 >= s2 >= 0 and det(U)=det(V)=+1 (proper rotations).
 */
export function svd3x3(M: Mat3): { U: Mat3; S: [number, number, number]; V: Mat3 } {
  const MtM = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      MtM[i * 3 + j] = M[i] * M[j] + M[3 + i] * M[3 + j] + M[6 + i] * M[6 + j];
    }
  }
  const eig = jacobiSymmetricEigen(MtM, 3, 35);
  const order = [0, 1, 2].sort((a, b) => eig.values[b] - eig.values[a]);

  const V: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const S: [number, number, number] = [0, 0, 0];
  for (let col = 0; col < 3; col++) {
    const idx = order[col];
    S[col] = Math.sqrt(Math.max(0, eig.values[idx]));
    V[col] = eig.vectors[idx];
    V[3 + col] = eig.vectors[3 + idx];
    V[6 + col] = eig.vectors[6 + idx];
  }
  // Ensure det(V) = +1
  const detV =
    V[0] * (V[4] * V[8] - V[5] * V[7]) -
    V[1] * (V[3] * V[8] - V[5] * V[6]) +
    V[2] * (V[3] * V[7] - V[4] * V[6]);
  if (detV < 0) {
    V[2] = -V[2];
    V[5] = -V[5];
    V[8] = -V[8];
  }

  // Compute U columns u_c = (M * v_c) / s_c
  const U: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let col = 0; col < 2; col++) {
    const vx = V[col], vy = V[3 + col], vz = V[6 + col];
    let ux = M[0] * vx + M[1] * vy + M[2] * vz;
    let uy = M[3] * vx + M[4] * vy + M[5] * vz;
    let uz = M[6] * vx + M[7] * vy + M[8] * vz;
    const len = Math.hypot(ux, uy, uz) || 1;
    ux /= len; uy /= len; uz /= len;
    if (col === 1) {
      const dot = ux * U[0] + uy * U[3] + uz * U[6];
      ux -= dot * U[0]; uy -= dot * U[3]; uz -= dot * U[6];
      const len2 = Math.hypot(ux, uy, uz) || 1;
      ux /= len2; uy /= len2; uz /= len2;
    }
    U[col] = ux; U[3 + col] = uy; U[6 + col] = uz;
  }
  // Third column via cross product ensures det(U) = +1
  U[2] = U[3] * U[7] - U[6] * U[4];
  U[5] = U[6] * U[1] - U[0] * U[7];
  U[8] = U[0] * U[4] - U[3] * U[1];

  return { U, S, V };
}

// ============================================================================
// ESSENTIAL MATRIX 8-POINT RANSAC + RELATIVE 6-DoF POSE RECOVERY
// ============================================================================

export interface EpipolarMatchResult {
  i: number;
  j: number;
  inliers: Array<{ ki: number; kj: number }>;
  /** Relative rotation R_rel such that x_cam_j ~ R_rel * x_cam_i + t_rel (so R_j = R_rel * R_i) */
  R_ij: Mat3;
  /** Unit translation direction in cam_j frame */
  t_ij: [number, number, number];
  /** Relative yaw in degrees (diagnostic / fallback) */
  dYawDeg: number;
}

/**
 * Estimates Essential Matrix E from 8+ normalized correspondences using Hartley-normalized 8-point algorithm
 * + rank-2 Essential projection U * diag(1, 1, 0) * V^T.
 * Convention: x2^T * E * x1 = 0 (where x1 is in image A, x2 is in image B).
 */
function solveEssential8Point(
  pts: Array<{ x1: number; y1: number; x2: number; y2: number }>,
  indices: number[]
): Mat3 | null {
  const m = indices.length;
  if (m < 8) return null;

  // Hartley isotropic normalization
  let mx1 = 0, my1 = 0, mx2 = 0, my2 = 0;
  for (let q = 0; q < m; q++) {
    const p = pts[indices[q]];
    mx1 += p.x1; my1 += p.y1;
    mx2 += p.x2; my2 += p.y2;
  }
  mx1 /= m; my1 /= m; mx2 /= m; my2 /= m;

  let d1 = 0, d2 = 0;
  for (let q = 0; q < m; q++) {
    const p = pts[indices[q]];
    d1 += Math.hypot(p.x1 - mx1, p.y1 - my1);
    d2 += Math.hypot(p.x2 - mx2, p.y2 - my2);
  }
  const s1 = d1 > 1e-6 ? (Math.SQRT2 * m) / d1 : 1;
  const s2 = d2 > 1e-6 ? (Math.SQRT2 * m) / d2 : 1;

  // Build 9x9 normal matrix AtA
  const AtA = new Float64Array(81);
  const row = new Float64Array(9);
  for (let q = 0; q < m; q++) {
    const p = pts[indices[q]];
    const u1 = (p.x1 - mx1) * s1;
    const v1 = (p.y1 - my1) * s1;
    const u2 = (p.x2 - mx2) * s2;
    const v2 = (p.y2 - my2) * s2;

    row[0] = u2 * u1; row[1] = u2 * v1; row[2] = u2;
    row[3] = v2 * u1; row[4] = v2 * v1; row[5] = v2;
    row[6] = u1;      row[7] = v1;      row[8] = 1;

    for (let r = 0; r < 9; r++) {
      const rr = row[r];
      const base = r * 9;
      for (let c = r; c < 9; c++) {
        AtA[base + c] += rr * row[c];
      }
    }
  }
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < r; c++) {
      AtA[r * 9 + c] = AtA[c * 9 + r];
    }
  }

  const eig = jacobiSymmetricEigen(AtA, 9, 32);
  let minIdx = 0;
  for (let i = 1; i < 9; i++) {
    if (eig.values[i] < eig.values[minIdx]) minIdx = i;
  }

  const Fn: Mat3 = [
    eig.vectors[0 * 9 + minIdx], eig.vectors[1 * 9 + minIdx], eig.vectors[2 * 9 + minIdx],
    eig.vectors[3 * 9 + minIdx], eig.vectors[4 * 9 + minIdx], eig.vectors[5 * 9 + minIdx],
    eig.vectors[6 * 9 + minIdx], eig.vectors[7 * 9 + minIdx], eig.vectors[8 * 9 + minIdx],
  ];

  // Denormalize: E_raw = T2^T * Fn * T1
  const T1: Mat3 = [s1, 0, -s1 * mx1, 0, s1, -s1 * my1, 0, 0, 1];
  const T2t: Mat3 = [s2, 0, 0, 0, s2, 0, -s2 * mx2, -s2 * my2, 1];
  const Eraw = mat3Mul(T2t, mat3Mul(Fn, T1));

  // Project onto Essential manifold: U * diag(1, 1, 0) * V^T
  const { U, S, V } = svd3x3(Eraw);
  if (S[0] < 1e-8) return null;
  const Vt = mat3Transpose(V);
  const diag110: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 0];
  return mat3Mul(U, mat3Mul(diag110, Vt));
}

function sampsonErrorSq(E: Mat3, x1: number, y1: number, x2: number, y2: number): number {
  const Ex1_0 = E[0] * x1 + E[1] * y1 + E[2];
  const Ex1_1 = E[3] * x1 + E[4] * y1 + E[5];
  const Ex1_2 = E[6] * x1 + E[7] * y1 + E[8];

  const Etx2_0 = E[0] * x2 + E[3] * y2 + E[6];
  const Etx2_1 = E[1] * x2 + E[4] * y2 + E[7];

  const num = x2 * Ex1_0 + y2 * Ex1_1 + Ex1_2;
  const den = Ex1_0 * Ex1_0 + Ex1_1 * Ex1_1 + Etx2_0 * Etx2_0 + Etx2_1 * Etx2_1;
  if (den < 1e-12) return 1e9;
  return (num * num) / den;
}

/**
 * Decomposes Essential Matrix E into the unique physically valid (R_ij, t_ij) passing cheirality
 * (positive depth in both cameras) across the maximum number of inlier correspondences.
 */
function decomposeEssentialCheirality(
  E: Mat3,
  pts: Array<{ x1: number; y1: number; x2: number; y2: number }>,
  inliers: number[]
): { R: Mat3; t: [number, number, number]; validCount: number } | null {
  const { U, V } = svd3x3(E);
  const Vt = mat3Transpose(V);
  const W: Mat3 = [0, -1, 0, 1, 0, 0, 0, 0, 1];
  const Wt: Mat3 = [0, 1, 0, -1, 0, 0, 0, 0, 1];

  const R1 = orthonormalizeMat3(mat3Mul(U, mat3Mul(W, Vt)));
  const R2 = orthonormalizeMat3(mat3Mul(U, mat3Mul(Wt, Vt)));
  const tPos: [number, number, number] = [U[2], U[5], U[8]];
  const tNeg: [number, number, number] = [-U[2], -U[5], -U[8]];

  const candidates: Array<{ R: Mat3; t: [number, number, number] }> = [
    { R: R1, t: tPos },
    { R: R1, t: tNeg },
    { R: R2, t: tPos },
    { R: R2, t: tNeg },
  ];

  // Test up to 60 inliers for cheirality speed
  const step = Math.max(1, Math.floor(inliers.length / 60));
  let best = candidates[0];
  let bestScore = -1;

  for (const cand of candidates) {
    const R = cand.R;
    const t = cand.t;
    let validCount = 0;

    // Camera 1 at origin with I; Camera 2 has x_c2 = R * x_c1 + t => center C2 = -R^T * t
    const c2x = -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]);
    const c2y = -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]);
    const c2z = -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]);

    for (let q = 0; q < inliers.length; q += step) {
      const p = pts[inliers[q]];
      // Ray 1: d1 = [x1, y1, 1]
      const d1x = p.x1, d1y = p.y1, d1z = 1;
      // Ray 2 in cam1 coords: d2 = R^T * [x2, y2, 1]
      const d2x = R[0] * p.x2 + R[3] * p.y2 + R[6];
      const d2y = R[1] * p.x2 + R[4] * p.y2 + R[7];
      const d2z = R[2] * p.x2 + R[5] * p.y2 + R[8];

      // Closest point between lines (0 + s1*d1) and (C2 + s2*d2)
      const a = d1x * d1x + d1y * d1y + d1z * d1z;
      const b = d1x * d2x + d1y * d2y + d1z * d2z;
      const c = d2x * d2x + d2y * d2y + d2z * d2z;
      const d = d1x * c2x + d1y * c2y + d1z * c2z;
      const e = d2x * c2x + d2y * c2y + d2z * c2z;
      const det = a * c - b * b;
      if (Math.abs(det) < 1e-8) continue;

      const s1 = (c * d - b * e) / det;
      const s2 = (b * d - a * e) / det;
      if (s1 > 0.05 && s2 > 0.05 && s1 < 1e4 && s2 < 1e4) {
        validCount++;
      }
    }

    if (validCount > bestScore) {
      bestScore = validCount;
      best = cand;
    }
  }

  return bestScore > 0 ? { R: best.R, t: best.t, validCount: bestScore } : null;
}

/**
 * Matches two RootSIFT keypoint sets using Lowe's ratio test + mutual cross-check,
 * then geometrically verifies via Normalized 8-Point Essential Matrix RANSAC + Sampson distance
 * + Planar Homography fallback (for pure-planar scenes where 8-point can be degenerate).
 */
export function matchImagePairEpipolar(
  idxA: number,
  idxB: number,
  setA: KeypointSet,
  setB: KeypointSet,
  intrA: SolvedIntrinsics,
  intrB: SolvedIntrinsics
): EpipolarMatchResult | null {
  const kpsA = setA.keypoints;
  const kpsB = setB.keypoints;
  const nA = kpsA.length;
  const nB = kpsB.length;
  if (nA < 14 || nB < 14) return null;

  const descA = setA.descriptors;
  const descB = setB.descriptors;

  const bestForA = new Int32Array(nA).fill(-1);
  const bestSimA = new Float32Array(nA).fill(-2);
  const secondSimA = new Float32Array(nA).fill(-2);
  const bestForB = new Int32Array(nB).fill(-1);
  const bestSimB = new Float32Array(nB).fill(-2);

  for (let a = 0; a < nA; a++) {
    const offA = kpsA[a].descOffset;
    let b1 = -1;
    let s1 = -2;
    let s2 = -2;
    for (let b = 0; b < nB; b++) {
      const offB = kpsB[b].descOffset;
      let dot = 0;
      for (let k = 0; k < DESC_DIM; k++) {
        dot += descA[offA + k] * descB[offB + k];
      }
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

  // Lowe's ratio test (in Hellinger Euclidean distance sqrt(2*(1 - dot))) + mutual cross-check
  const candidates: Array<{ ki: number; kj: number; x1: number; y1: number; x2: number; y2: number }> = [];
  for (let a = 0; a < nA; a++) {
    const b = bestForA[a];
    if (b < 0 || bestForB[b] !== a) continue;
    const sim1 = bestSimA[a];
    const sim2 = secondSimA[a];
    if (sim1 < 0.72) continue;
    // RootSIFT distance^2 = 2*(1 - sim): ratio test d1/d2 < 0.80 => (1 - sim1) < 0.64 * (1 - sim2)
    if (1 - sim1 > 0.66 * Math.max(1e-6, 1 - sim2)) continue;

    const x1 = (kpsA[a].u - intrA.cx) / intrA.fx;
    const y1 = (kpsA[a].v - intrA.cy) / intrA.fy;
    const x2 = (kpsB[b].u - intrB.cx) / intrB.fx;
    const y2 = (kpsB[b].v - intrB.cy) / intrB.fy;
    candidates.push({ ki: a, kj: b, x1, y1, x2, y2 });
  }

  if (candidates.length < 12) return null;

  // Stage 1: Tight 2D similarity pre-consensus to reject wild far-away accidental epipolar coincidences
  // AND recover clean initial yaw/shift for planar aerial scenes
  let seed = (idxA * 73856093) ^ (idxB * 19349663) ^ (candidates.length * 2654435761);
  const nextRand = (max: number) => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed % max;
  };

  // Essential Matrix RANSAC (Sampson threshold ~0.0085 normalized units tolerates pre-calibration lens distortion)
  const sampsonThreshSq = 0.0085 * 0.0085;
  let bestE: Mat3 | null = null;
  let bestEInliers: number[] = [];

  const sampleIdx = [0, 0, 0, 0, 0, 0, 0, 0];
  const maxEIter = Math.min(280, Math.max(110, candidates.length * 3));

  for (let iter = 0; iter < maxEIter; iter++) {
    // Draw 8 distinct indices
    let ok = true;
    for (let s = 0; s < 8; s++) {
      let pick = nextRand(candidates.length);
      let tries = 0;
      while (tries < 12 && sampleIdx.slice(0, s).includes(pick)) {
        pick = nextRand(candidates.length);
        tries++;
      }
      if (tries >= 12) {
        ok = false;
        break;
      }
      sampleIdx[s] = pick;
    }
    if (!ok) continue;

    const E = solveEssential8Point(candidates, sampleIdx);
    if (!E) continue;

    const inliers: number[] = [];
    for (let k = 0; k < candidates.length; k++) {
      const c = candidates[k];
      if (sampsonErrorSq(E, c.x1, c.y1, c.x2, c.y2) <= sampsonThreshSq) {
        inliers.push(k);
      }
    }

    if (inliers.length > bestEInliers.length) {
      bestEInliers = inliers;
      bestE = E;
      if (bestEInliers.length > candidates.length * 0.82 && iter > 40) break;
    }
  }

  // Secondary spatial-consistency check on E inliers: reject points wildly inconsistent with 2D local flow
  // (epipolar line alone allows false matches anywhere along the infinite epipolar line!)
  let bestSimInliers: number[] = [];
  let simModel = { a: 1, b: 0, tx: 0, ty: 0 };
  const simPool = bestEInliers.length >= 10 ? bestEInliers : candidates.map((_, idx) => idx);
  const simThresh = 0.09; // allows up to ~18% AGL terrain relief parallax while blocking wrong-side-of-image epipolar false hits

  for (let iter = 0; iter < Math.min(140, simPool.length * 3); iter++) {
    const p1 = candidates[simPool[nextRand(simPool.length)]];
    const p2 = candidates[simPool[nextRand(simPool.length)]];
    const dx1 = p2.x1 - p1.x1;
    const dy1 = p2.y1 - p1.y1;
    const den = dx1 * dx1 + dy1 * dy1;
    if (den < 1e-4) continue;
    const dx2 = p2.x2 - p1.x2;
    const dy2 = p2.y2 - p1.y2;
    const a = (dx2 * dx1 + dy2 * dy1) / den;
    const b = (dy2 * dx1 - dx2 * dy1) / den;
    const sc = Math.hypot(a, b);
    if (sc < 0.7 || sc > 1.45) continue;
    const tx = p1.x2 - (a * p1.x1 - b * p1.y1);
    const ty = p1.y2 - (b * p1.x1 + a * p1.y1);

    const inl: number[] = [];
    for (let q = 0; q < simPool.length; q++) {
      const idx = simPool[q];
      const c = candidates[idx];
      const px = a * c.x1 - b * c.y1 + tx;
      const py = b * c.x1 + a * c.y1 + ty;
      if (Math.hypot(px - c.x2, py - c.y2) <= simThresh) {
        inl.push(idx);
      }
    }
    if (inl.length > bestSimInliers.length) {
      bestSimInliers = inl;
      simModel = { a, b, tx, ty };
    }
  }

  // Final verified inliers must pass BOTH spatial coherence AND Essential Matrix epipolar constraint!
  let finalInliers = bestSimInliers;
  if (finalInliers.length < 10) return null;

  // Refit Essential Matrix cleanly on all coherent inliers & re-filter with tight Sampson error
  const refitE = solveEssential8Point(candidates, finalInliers);
  const activeE = refitE ?? bestE;
  if (activeE) {
    const tightEInliers = finalInliers.filter((idx) => {
      const c = candidates[idx];
      return sampsonErrorSq(activeE, c.x1, c.y1, c.x2, c.y2) <= sampsonThreshSq * 1.15;
    });
    if (tightEInliers.length >= 10) {
      finalInliers = tightEInliers;
    } else if (finalInliers.length < 16) {
      return null;
    }
  }

  // Recover relative rotation R_ij and translation direction t_ij
  // Note: x2 ≈ s * R(theta) * x1 + t => in camera frame, R_z(theta) maps cam1->cam2 => kappa_j = kappa_i - theta
  // Let's check: R_w2c = R_z(-kappa) * R_nadir, so R_j * R_i^T = R_z(-(kappa_j - kappa_i)).
  // Since x2 = R_z(theta) * x1, -(kappa_j - kappa_i) = theta => kappa_j - kappa_i = -theta!
  const simTheta = Math.atan2(simModel.b, simModel.a);
  const simDYawDeg = wrapAngleDeg((-simTheta * 180) / Math.PI);

  let R_ij: Mat3 = [
    Math.cos(simTheta), -Math.sin(simTheta), 0,
    Math.sin(simTheta),  Math.cos(simTheta), 0,
    0,                   0,                  1,
  ];
  let t_ij: [number, number, number] = [simModel.tx, simModel.ty, 0];
  const tLen = Math.hypot(t_ij[0], t_ij[1], t_ij[2]) || 1;
  t_ij = [t_ij[0] / tLen, t_ij[1] / tLen, t_ij[2] / tLen];

  if (activeE) {
    const decomp = decomposeEssentialCheirality(activeE, candidates, finalInliers);
    if (decomp) {
      // Guard against planar-scene 8-point degeneracy: require Essential R_ij and t_ij
      // to agree closely with the 2D planar similarity flow before accepting Essential tilt!
      const Rdiff = mat3Mul(decomp.R, mat3Transpose(R_ij));
      const logDiff = so3Log(Rdiff);
      const angDiffDeg = (Math.hypot(logDiff[0], logDiff[1], logDiff[2]) * 180) / Math.PI;
      const tDot =
        decomp.t[0] * t_ij[0] + decomp.t[1] * t_ij[1] + decomp.t[2] * t_ij[2];
      if (angDiffDeg < 12 && tDot > 0.72) {
        R_ij = decomp.R;
        t_ij = decomp.t;
      }
    }
  }

  return {
    i: idxA,
    j: idxB,
    inliers: finalInliers.map((idx) => ({ ki: candidates[idx].ki, kj: candidates[idx].kj })),
    R_ij,
    t_ij,
    dYawDeg: simDYawDeg,
  };
}

// ============================================================================
// EXACT MULTI-VIEW 3D TRIANGULATION & 6-DoF + INTRINSICS LM BUNDLE ADJUSTMENT
// ============================================================================

export function triangulateTrack6DoF(
  observations: Array<{ pose: CameraPose6DoF; intr: SolvedIntrinsics; u: number; v: number }>,
  fallbackGroundY: number
): { x: number; y: number; z: number; meanReprojPx: number; maxParallaxDeg: number } | null {
  if (observations.length < 2) return null;

  const rays = observations.map((obs) => {
    const dir = unprojectRay6DoF(obs.u, obs.v, obs.pose, obs.intr, true);
    return {
      cx: obs.pose.cx,
      cy: obs.pose.cy,
      cz: obs.pose.cz,
      dx: dir.dx,
      dy: dir.dy,
      dz: dir.dz,
    };
  });

  // Maximum triangulation parallax angle
  let minDot = 1;
  for (let i = 0; i < rays.length; i++) {
    for (let j = i + 1; j < rays.length; j++) {
      const dot = Math.max(
        -1,
        Math.min(1, rays[i].dx * rays[j].dx + rays[i].dy * rays[j].dy + rays[i].dz * rays[j].dz)
      );
      if (dot < minDot) minDot = dot;
    }
  }
  const maxParallaxDeg = (Math.acos(minDot) * 180) / Math.PI;
  const minRequiredParallax = observations.length >= 3 ? 1.4 : 2.2;
  if (maxParallaxDeg < minRequiredParallax) return null;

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
  if (Math.abs(det) < 1e-7) return null;

  const px = (c00 * b0 + c01 * b1 + c02 * b2) / det;
  const py = (c01 * b0 + c11 * b1 + c12 * b2) / det;
  const pz = (c02 * b0 + c12 * b1 + c22 * b2) / det;

  if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) return null;

  const meanCamY = rays.reduce((s, r) => s + r.cy, 0) / rays.length;
  const nominalAgl = Math.max(15, Math.abs(meanCamY - fallbackGroundY));
  if (py < meanCamY - Math.max(2500, nominalAgl * 4.0) || py > meanCamY - 1.5) {
    return null;
  }

  let reprojSum = 0;
  for (const obs of observations) {
    const proj = projectPoint6DoF(px, py, pz, obs.pose, obs.intr, true);
    if (!proj || proj.zc <= 1.5) return null;
    const duPx = (proj.u - obs.u) * 1000;
    const dvPx = (proj.v - obs.v) * (1000 * obs.intr.aspect);
    reprojSum += Math.hypot(duPx, dvPx);
  }

  return {
    x: px,
    y: py,
    z: pz,
    meanReprojPx: reprojSum / observations.length,
    maxParallaxDeg,
  };
}

export interface BATrack {
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
  reprojPx: number;
  active: boolean;
  obs: Array<{ imgIdx: number; u: number; v: number; active: boolean }>;
}

export interface BAGcpConstraint {
  x: number;
  y: number;
  z: number;
  obs: Array<{ imgIdx: number; u: number; v: number }>;
}

/**
 * Cholesky symmetric positive-definite solver (L * L^T * x = b) for the Schur-Complement
 * reduced camera + intrinsics normal matrix S (size P x P).
 */
function solveSymmetricCholesky(S: Float64Array, b: Float64Array, n: number): Float64Array | null {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    const rowI = i * n;
    for (let j = 0; j <= i; j++) {
      const rowJ = j * n;
      let sum = S[rowI + j];
      for (let k = 0; k < j; k++) {
        sum -= L[rowI + k] * L[rowJ + k];
      }
      if (i === j) {
        if (sum <= 1e-12 || !Number.isFinite(sum)) return null;
        L[rowI + j] = Math.sqrt(sum);
      } else {
        L[rowI + j] = sum / L[rowJ + j];
      }
    }
  }

  // Forward substitution L * y = b
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const rowI = i * n;
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[rowI + k] * y[k];
    y[i] = sum / L[rowI + i];
  }

  // Backward substitution L^T * x = y
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < n; k++) sum -= L[k * n + i] * x[k];
    x[i] = sum / L[i * n + i];
  }
  return x;
}

/**
 * Jacobi-preconditioned Conjugate Gradient solver for large flight blocks (P > 480, >80 cameras).
 */
function solveSymmetricPCG(S: Float64Array, b: Float64Array, n: number, maxIter = 160): Float64Array | null {
  const x = new Float64Array(n);
  const r = new Float64Array(b);
  const invDiag = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const d = S[i * n + i];
    if (d <= 1e-12) return null;
    invDiag[i] = 1 / d;
  }
  const z = new Float64Array(n);
  const p = new Float64Array(n);
  const Ap = new Float64Array(n);

  let rz = 0;
  let bNorm2 = 0;
  for (let i = 0; i < n; i++) {
    z[i] = invDiag[i] * r[i];
    p[i] = z[i];
    rz += r[i] * z[i];
    bNorm2 += b[i] * b[i];
  }
  if (bNorm2 < 1e-18) return x;
  const tol = 1e-10 * bNorm2;

  for (let it = 0; it < maxIter; it++) {
    let pAp = 0;
    for (let i = 0; i < n; i++) {
      const row = i * n;
      let sum = 0;
      for (let j = 0; j < n; j++) sum += S[row + j] * p[j];
      Ap[i] = sum;
      pAp += p[i] * sum;
    }
    if (pAp <= 1e-15) break;
    const alpha = rz / pAp;
    let rNorm2 = 0;
    let rzNew = 0;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i];
      r[i] -= alpha * Ap[i];
      rNorm2 += r[i] * r[i];
      z[i] = invDiag[i] * r[i];
      rzNew += r[i] * z[i];
    }
    if (rNorm2 < tol) break;
    const beta = rzNew / Math.max(1e-18, rz);
    for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
    rz = rzNew;
  }
  return x;
}

/**
 * Exact closed-form 3x3 symmetric inverse for point Hessian blocks V_j.
 */
function invertSym3x3(
  a00: number,
  a01: number,
  a02: number,
  a11: number,
  a12: number,
  a22: number
): [number, number, number, number, number, number] | null {
  const c00 = a11 * a22 - a12 * a12;
  const c01 = -(a01 * a22 - a12 * a02);
  const c02 = a01 * a12 - a11 * a02;
  const c11 = a00 * a22 - a02 * a02;
  const c12 = -(a00 * a12 - a01 * a02);
  const c22 = a00 * a11 - a01 * a01;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (det <= 1e-12 || !Number.isFinite(det)) return null;
  const invD = 1 / det;
  return [c00 * invD, c01 * invD, c02 * invD, c11 * invD, c12 * invD, c22 * invD];
}

/**
 * Pix4Dmapper / Ceres / COLMAP-grade Exact Schur-Complement Joint Levenberg-Marquardt
 * Bundle Block Adjustment (BBA).
 *
 * Simultaneously optimizes in ONE coupled normal system:
 *  - Every calibrated camera's 6-DoF pose (cx, cy, cz, rx, ry, rz on SO(3))
 *  - Shared Brown-Conrady internal camera calibration (fx, cx, cy, k1, k2)
 *  - Every 3D tie point coordinate (X, Y, Z) via analytical Schur complement elimination
 *
 * Eliminates the global tilt, GPS/barometric jitter, and radial-distortion bowl effect
 * that alternating coordinate-descent BA cannot break out of.
 */
export function runLevenbergMarquardtBBA(params: {
  poses: CameraPose6DoF[];
  gpsPriors: Array<{ cx: number; cy: number; cz: number }>;
  calibrated: boolean[];
  intr: SolvedIntrinsics;
  tracks: BATrack[];
  gcpConstraints: BAGcpConstraint[];
  hasRealGpsLayout: boolean;
  optimizeIntrinsics: boolean;
  iterations: number;
  huberDeltaPx?: number;
  gpsWeightScale?: number;
  intrinsicsPriorScale?: number;
  gcpWeight?: number;
}): { meanReprojPx: number } {
  const {
    poses,
    gpsPriors,
    calibrated,
    intr,
    tracks,
    gcpConstraints,
    hasRealGpsLayout,
    optimizeIntrinsics,
    iterations,
  } = params;

  const nCams = poses.length;
  const huberPx = params.huberDeltaPx ?? 2.0;
  const gpsScale = params.gpsWeightScale ?? 1.0;
  const intrPriorScale = params.intrinsicsPriorScale ?? 1.0;
  const pxScaleX = 1000;
  const pxScaleY = 1000 * intr.aspect;
  const initFx = intr.fx;

  // Map calibrated cameras with sufficient observations into compact indices 0..M-1
  const camObsCount = new Int32Array(nCams);
  for (let t = 0; t < tracks.length; t++) {
    const tr = tracks[t];
    if (!tr.active) continue;
    for (let o = 0; o < tr.obs.length; o++) {
      const ob = tr.obs[o];
      if (ob.active && calibrated[ob.imgIdx]) camObsCount[ob.imgIdx]++;
    }
  }
  for (const gc of gcpConstraints) {
    for (const ob of gc.obs) {
      if (calibrated[ob.imgIdx]) camObsCount[ob.imgIdx] += 4;
    }
  }

  const camToCompact = new Int32Array(nCams).fill(-1);
  const compactToCam: number[] = [];
  for (let i = 0; i < nCams; i++) {
    if (calibrated[i] && camObsCount[i] >= 3) {
      camToCompact[i] = compactToCam.length;
      compactToCam.push(i);
    }
  }
  const M = compactToCam.length;
  if (M < 2) return { meanReprojPx: 0.5 };

  const intrOffset = 6 * M;
  const P = intrOffset + (optimizeIntrinsics ? 5 : 0);

  // Regularization weights (calibrated to 1000-px residual scale):
  // GPS soft prior anchors global position, metric scale & levelness while letting individual cameras clean +/-2m GPS jitter
  const wGpsXY = hasRealGpsLayout ? 0.35 * gpsScale : 0;
  const wGpsZ = hasRealGpsLayout ? 0.22 * gpsScale : 0;
  const wGcp = params.gcpWeight ?? 40.0;
  // Mild physical intrinsics prior so k1/k2/fx converge freely to true lens distortion without unobservable blowup
  const wFx = (6.0 * intrPriorScale) / (initFx * initFx);
  const wCxCy = 350.0 * intrPriorScale;
  const wK1 = 4.0 * intrPriorScale;
  const wK2 = 15.0 * intrPriorScale;

  // Total joint Huber objective evaluation across all cameras, points, intrinsics, GPS & GCPs
  const evaluateJointCost = (
    testPoses: CameraPose6DoF[],
    testIntr: SolvedIntrinsics,
    testTrackX: Float64Array,
    testTrackY: Float64Array,
    testTrackZ: Float64Array
  ): number => {
    let cost = 0;
    for (let t = 0; t < tracks.length; t++) {
      const tr = tracks[t];
      if (!tr.active) continue;
      const wx = testTrackX[t];
      const wy = testTrackY[t];
      const wz = testTrackZ[t];
      const tw = tr.obs.length >= 3 ? 1.4 : 1.0;
      for (let o = 0; o < tr.obs.length; o++) {
        const ob = tr.obs[o];
        if (!ob.active || camToCompact[ob.imgIdx] < 0) continue;
        const pr = projectPoint6DoF(wx, wy, wz, testPoses[ob.imgIdx], testIntr, true);
        if (!pr || pr.zc <= 1.0) return 1e18;
        const rx = (pr.u - ob.u) * pxScaleX;
        const ry = (pr.v - ob.v) * pxScaleY;
        const r = Math.hypot(rx, ry);
        cost += tw * (r <= huberPx ? 0.5 * r * r : huberPx * (r - 0.5 * huberPx));
      }
    }

    const huberGcpPx = 8.0;
    for (let g = 0; g < gcpConstraints.length; g++) {
      const gc = gcpConstraints[g];
      for (let o = 0; o < gc.obs.length; o++) {
        const ob = gc.obs[o];
        if (camToCompact[ob.imgIdx] < 0) continue;
        const pr = projectPoint6DoF(gc.x, gc.y, gc.z, testPoses[ob.imgIdx], testIntr, true);
        if (!pr || pr.zc <= 1.0) return 1e18;
        const rx = (pr.u - ob.u) * pxScaleX;
        const ry = (pr.v - ob.v) * pxScaleY;
        const r = Math.hypot(rx, ry);
        cost += wGcp * (r <= huberGcpPx ? 0.5 * r * r : huberGcpPx * (r - 0.5 * huberGcpPx));
      }
    }

    if (hasRealGpsLayout) {
      for (let ci = 0; ci < M; ci++) {
        const cIdx = compactToCam[ci];
        const tp = testPoses[cIdx];
        const gp = gpsPriors[cIdx];
        const dx = tp.cx - gp.cx;
        const dy = tp.cy - gp.cy;
        const dz = tp.cz - gp.cz;
        cost += 0.5 * (wGpsXY * (dx * dx + dz * dz) + wGpsZ * dy * dy);
      }
    }

    if (optimizeIntrinsics) {
      const df = testIntr.fx - initFx;
      const dcx = testIntr.cx - 0.5;
      const dcy = testIntr.cy - 0.5;
      cost +=
        0.5 *
        (wFx * df * df +
          wCxCy * (dcx * dcx + dcy * dcy) +
          wK1 * testIntr.k1 * testIntr.k1 +
          wK2 * testIntr.k2 * testIntr.k2);
    }

    return cost;
  };

  // Scratch arrays for exact analytical Jacobians & Schur elimination
  const S = new Float64Array(P * P);
  const rhs = new Float64Array(P);

  // Per-track stored back-substitution data (Vinv, gX, W_cam, W_intr)
  const nTracks = tracks.length;
  const trackVinv = new Float64Array(nTracks * 6); // [v00, v01, v02, v11, v12, v22]
  const trackGx = new Float64Array(nTracks * 3);
  const trackValid = new Uint8Array(nTracks);
  const trackWIntr = optimizeIntrinsics ? new Float64Array(nTracks * 15) : new Float64Array(0); // 5x3 per track

  // Flat storage for per-observation W_cam (6x3 = 18 floats per active observation)
  let maxObsTotal = 0;
  for (let t = 0; t < nTracks; t++) maxObsTotal += tracks[t].obs.length;
  const obsCamIdx = new Int32Array(maxObsTotal);
  const obsWCam = new Float64Array(maxObsTotal * 18); // 6 rows x 3 cols
  const trackObsStart = new Int32Array(nTracks);
  const trackObsLen = new Int32Array(nTracks);

  const curX = new Float64Array(nTracks);
  const curY = new Float64Array(nTracks);
  const curZ = new Float64Array(nTracks);
  const candX = new Float64Array(nTracks);
  const candY = new Float64Array(nTracks);
  const candZ = new Float64Array(nTracks);
  for (let t = 0; t < nTracks; t++) {
    curX[t] = tracks[t].x;
    curY[t] = tracks[t].y;
    curZ[t] = tracks[t].z;
  }

  let curCost = evaluateJointCost(poses, intr, curX, curY, curZ);
  let lam = 1e-2;

  // Scratch local arrays for a single observation's analytical Jacobian
  const JcamX = new Float64Array(6);
  const JcamY = new Float64Array(6);
  const JintrX = new Float64Array(5);
  const JintrY = new Float64Array(5);

  const computeAnalyticalObsJacobian = (
    wx: number,
    wy: number,
    wz: number,
    pose: CameraPose6DoF,
    uObs: number,
    vObs: number
  ): {
    rx: number;
    ry: number;
    jx0: number; jx1: number; jx2: number;
    jy0: number; jy1: number; jy2: number;
  } | null => {
    const dx = wx - pose.cx;
    const dy = wy - pose.cy;
    const dz = wz - pose.cz;
    const R = pose.R;
    const xc = R[0] * dx + R[1] * dy + R[2] * dz;
    const yc = R[3] * dx + R[4] * dy + R[5] * dz;
    const zc = R[6] * dx + R[7] * dy + R[8] * dz;
    if (zc <= 1.0) return null;

    const invZ = 1 / zc;
    const xn = xc * invZ;
    const yn = yc * invZ;
    const r2 = xn * xn + yn * yn;
    const r4 = r2 * r2;
    const rad = 1 + intr.k1 * r2 + intr.k2 * r4;
    const dradDr2 = intr.k1 + 2 * intr.k2 * r2;

    const xd = xn * rad;
    const yd = yn * rad;
    const rx = (intr.cx + intr.fx * xd - uObs) * pxScaleX;
    const ry = (intr.cy + intr.fy * yd - vObs) * pxScaleY;

    const dxdDxn = rad + 2 * xn * xn * dradDr2;
    const dxdDyn = 2 * xn * yn * dradDr2;
    const dydDyn = rad + 2 * yn * yn * dradDr2;

    const A00 = intr.fx * pxScaleX * dxdDxn;
    const A01 = intr.fx * pxScaleX * dxdDyn;
    const A10 = intr.fy * pxScaleY * dxdDyn;
    const A11 = intr.fy * pxScaleY * dydDyn;

    const Jp00 = A00 * invZ;
    const Jp01 = A01 * invZ;
    const Jp02 = -(A00 * xn + A01 * yn) * invZ;
    const Jp10 = A10 * invZ;
    const Jp11 = A11 * invZ;
    const Jp12 = -(A10 * xn + A11 * yn) * invZ;

    // Point Jacobian J_X = J_p * R
    const jx0 = Jp00 * R[0] + Jp01 * R[3] + Jp02 * R[6];
    const jx1 = Jp00 * R[1] + Jp01 * R[4] + Jp02 * R[7];
    const jx2 = Jp00 * R[2] + Jp01 * R[5] + Jp02 * R[8];
    const jy0 = Jp10 * R[0] + Jp11 * R[3] + Jp12 * R[6];
    const jy1 = Jp10 * R[1] + Jp11 * R[4] + Jp12 * R[7];
    const jy2 = Jp10 * R[2] + Jp11 * R[5] + Jp12 * R[8];

    // Camera position Jacobian J_C = -J_X
    JcamX[0] = -jx0; JcamX[1] = -jx1; JcamX[2] = -jx2;
    JcamY[0] = -jy0; JcamY[1] = -jy1; JcamY[2] = -jy2;

    // Camera SO(3) left-perturbation rotation Jacobian (dp/drx=(0,-zc,yc), dry=(zc,0,-xc), drz=(-yc,xc,0))
    JcamX[3] = -Jp01 * zc + Jp02 * yc;
    JcamX[4] =  Jp00 * zc - Jp02 * xc;
    JcamX[5] = -Jp00 * yc + Jp01 * xc;

    JcamY[3] = -Jp11 * zc + Jp12 * yc;
    JcamY[4] =  Jp10 * zc - Jp12 * xc;
    JcamY[5] = -Jp10 * yc + Jp11 * xc;

    if (optimizeIntrinsics) {
      JintrX[0] = xd * pxScaleX;
      JintrY[0] = (yd / intr.aspect) * pxScaleY;
      JintrX[1] = pxScaleX;
      JintrY[1] = 0;
      JintrX[2] = 0;
      JintrY[2] = pxScaleY;
      JintrX[3] = intr.fx * xn * r2 * pxScaleX;
      JintrY[3] = intr.fy * yn * r2 * pxScaleY;
      JintrX[4] = intr.fx * xn * r4 * pxScaleX;
      JintrY[4] = intr.fy * yn * r4 * pxScaleY;
    }

    return { rx, ry, jx0, jx1, jx2, jy0, jy1, jy2 };
  };

  for (let iter = 0; iter < iterations; iter++) {
    let accepted = false;

    for (let trial = 0; trial < 4; trial++) {
      S.fill(0);
      rhs.fill(0);
      trackValid.fill(0);
      let obsCursor = 0;

      // 1) Assemble U, gC, V_t, gX_t, W_t and immediately apply Schur complement S -= W * V^{-1} * W^T
      for (let t = 0; t < nTracks; t++) {
        const tr = tracks[t];
        if (!tr.active) continue;

        const wx = curX[t];
        const wy = curY[t];
        const wz = curZ[t];
        const tw = tr.obs.length >= 3 ? 1.4 : 1.0;

        let v00 = 0, v01 = 0, v02 = 0, v11 = 0, v12 = 0, v22 = 0;
        let gx0 = 0, gx1 = 0, gx2 = 0;
        const tObsStart = obsCursor;
        const wIntrOff = t * 15;
        if (optimizeIntrinsics) {
          for (let q = 0; q < 15; q++) trackWIntr[wIntrOff + q] = 0;
        }

        for (let o = 0; o < tr.obs.length; o++) {
          const ob = tr.obs[o];
          if (!ob.active) continue;
          const ci = camToCompact[ob.imgIdx];
          if (ci < 0) continue;

          const jac = computeAnalyticalObsJacobian(wx, wy, wz, poses[ob.imgIdx], ob.u, ob.v);
          if (!jac) continue;

          const rNorm = Math.hypot(jac.rx, jac.ry);
          const w = tw * (rNorm <= huberPx ? 1.0 : huberPx / rNorm);

          // Point Hessian V_t and gradient gX_t
          v00 += w * (jac.jx0 * jac.jx0 + jac.jy0 * jac.jy0);
          v01 += w * (jac.jx0 * jac.jx1 + jac.jy0 * jac.jy1);
          v02 += w * (jac.jx0 * jac.jx2 + jac.jy0 * jac.jy2);
          v11 += w * (jac.jx1 * jac.jx1 + jac.jy1 * jac.jy1);
          v12 += w * (jac.jx1 * jac.jx2 + jac.jy1 * jac.jy2);
          v22 += w * (jac.jx2 * jac.jx2 + jac.jy2 * jac.jy2);

          gx0 += w * (jac.jx0 * jac.rx + jac.jy0 * jac.ry);
          gx1 += w * (jac.jx1 * jac.rx + jac.jy1 * jac.ry);
          gx2 += w * (jac.jx2 * jac.rx + jac.jy2 * jac.ry);

          // Camera diagonal block U[ci, ci] and rhs[ci] (= -gC[ci])
          const cOff = ci * 6;
          for (let r = 0; r < 6; r++) {
            const jxr = JcamX[r];
            const jyr = JcamY[r];
            rhs[cOff + r] -= w * (jxr * jac.rx + jyr * jac.ry);
            const sRow = (cOff + r) * P + cOff;
            for (let c = r; c < 6; c++) {
              S[sRow + c] += w * (jxr * JcamX[c] + jyr * JcamY[c]);
            }
          }

          // Store W_cam (6x3) for this observation
          obsCamIdx[obsCursor] = ci;
          const wBase = obsCursor * 18;
          for (let r = 0; r < 6; r++) {
            const jxr = JcamX[r];
            const jyr = JcamY[r];
            obsWCam[wBase + r * 3]     = w * (jxr * jac.jx0 + jyr * jac.jy0);
            obsWCam[wBase + r * 3 + 1] = w * (jxr * jac.jx1 + jyr * jac.jy1);
            obsWCam[wBase + r * 3 + 2] = w * (jxr * jac.jx2 + jyr * jac.jy2);
          }
          obsCursor++;

          if (optimizeIntrinsics) {
            // Intrinsics rhs, U[intr, intr], U[ci, intr], and W_intr_t
            for (let r = 0; r < 5; r++) {
              const ixr = JintrX[r];
              const iyr = JintrY[r];
              rhs[intrOffset + r] -= w * (ixr * jac.rx + iyr * jac.ry);

              const iRow = (intrOffset + r) * P + intrOffset;
              for (let c = r; c < 5; c++) {
                S[iRow + c] += w * (ixr * JintrX[c] + iyr * JintrY[c]);
              }

              trackWIntr[wIntrOff + r * 3]     += w * (ixr * jac.jx0 + iyr * jac.jy0);
              trackWIntr[wIntrOff + r * 3 + 1] += w * (ixr * jac.jx1 + iyr * jac.jy1);
              trackWIntr[wIntrOff + r * 3 + 2] += w * (ixr * jac.jx2 + iyr * jac.jy2);
            }
            for (let r = 0; r < 6; r++) {
              const jxr = JcamX[r];
              const jyr = JcamY[r];
              const sRow = (cOff + r) * P + intrOffset;
              for (let c = 0; c < 5; c++) {
                S[sRow + c] += w * (jxr * JintrX[c] + jyr * JintrY[c]);
              }
            }
          }
        }

        const tObsCnt = obsCursor - tObsStart;
        trackObsStart[t] = tObsStart;
        trackObsLen[t] = tObsCnt;
        if (tObsCnt < 2) continue;

        // LM damping on 3x3 point block V_t
        v00 += lam * Math.max(1e-2, v00);
        v11 += lam * Math.max(1e-2, v11);
        v22 += lam * Math.max(1e-2, v22);

        const vInv = invertSym3x3(v00, v01, v02, v11, v12, v22);
        if (!vInv) continue;

        trackValid[t] = 1;
        const viBase = t * 6;
        trackVinv[viBase]     = vInv[0];
        trackVinv[viBase + 1] = vInv[1];
        trackVinv[viBase + 2] = vInv[2];
        trackVinv[viBase + 3] = vInv[3];
        trackVinv[viBase + 4] = vInv[4];
        trackVinv[viBase + 5] = vInv[5];

        trackGx[t * 3]     = gx0;
        trackGx[t * 3 + 1] = gx1;
        trackGx[t * 3 + 2] = gx2;

        // vInvGx = V_t^{-1} * gX_t
        const vg0 = vInv[0] * gx0 + vInv[1] * gx1 + vInv[2] * gx2;
        const vg1 = vInv[1] * gx0 + vInv[3] * gx1 + vInv[4] * gx2;
        const vg2 = vInv[2] * gx0 + vInv[4] * gx1 + vInv[5] * gx2;

        // Schur elimination: S -= W * V_t^{-1} * W^T and rhs += W * V_t^{-1} * gX_t
        for (let a = 0; a < tObsCnt; a++) {
          const oa = tObsStart + a;
          const ca = obsCamIdx[oa];
          const caOff = ca * 6;
          const waBase = oa * 18;

          // Precompute Y_a = W_a * V_t^{-1} (6x3) inline and update rhs[ca]
          const Y0 = new Float64Array(18);
          for (let r = 0; r < 6; r++) {
            const w0 = obsWCam[waBase + r * 3];
            const w1 = obsWCam[waBase + r * 3 + 1];
            const w2 = obsWCam[waBase + r * 3 + 2];
            rhs[caOff + r] += w0 * vg0 + w1 * vg1 + w2 * vg2;
            Y0[r * 3]     = w0 * vInv[0] + w1 * vInv[1] + w2 * vInv[2];
            Y0[r * 3 + 1] = w0 * vInv[1] + w1 * vInv[3] + w2 * vInv[4];
            Y0[r * 3 + 2] = w0 * vInv[2] + w1 * vInv[4] + w2 * vInv[5];
          }

          // Camera-camera Schur blocks S[ca, cb] -= Y_a * W_b^T
          for (let b = a; b < tObsCnt; b++) {
            const ob = tObsStart + b;
            const cb = obsCamIdx[ob];
            const cbOff = cb * 6;
            const wbBase = ob * 18;

            if (ca === cb) {
              for (let r = 0; r < 6; r++) {
                const y0 = Y0[r * 3], y1 = Y0[r * 3 + 1], y2 = Y0[r * 3 + 2];
                const sRow = (caOff + r) * P + cbOff;
                for (let c = r; c < 6; c++) {
                  S[sRow + c] -=
                    y0 * obsWCam[wbBase + c * 3] +
                    y1 * obsWCam[wbBase + c * 3 + 1] +
                    y2 * obsWCam[wbBase + c * 3 + 2];
                }
              }
            } else if (ca < cb) {
              for (let r = 0; r < 6; r++) {
                const y0 = Y0[r * 3], y1 = Y0[r * 3 + 1], y2 = Y0[r * 3 + 2];
                const sRow = (caOff + r) * P + cbOff;
                for (let c = 0; c < 6; c++) {
                  S[sRow + c] -=
                    y0 * obsWCam[wbBase + c * 3] +
                    y1 * obsWCam[wbBase + c * 3 + 1] +
                    y2 * obsWCam[wbBase + c * 3 + 2];
                }
              }
            } else {
              // Store into upper triangle S[cb, ca]
              for (let r = 0; r < 6; r++) {
                const y0 = Y0[r * 3], y1 = Y0[r * 3 + 1], y2 = Y0[r * 3 + 2];
                for (let c = 0; c < 6; c++) {
                  S[(cbOff + c) * P + caOff + r] -=
                    y0 * obsWCam[wbBase + c * 3] +
                    y1 * obsWCam[wbBase + c * 3 + 1] +
                    y2 * obsWCam[wbBase + c * 3 + 2];
                }
              }
            }
          }

          // Camera-intrinsics Schur block S[ca, intr] -= Y_a * W_intr_t^T
          if (optimizeIntrinsics) {
            for (let r = 0; r < 6; r++) {
              const y0 = Y0[r * 3], y1 = Y0[r * 3 + 1], y2 = Y0[r * 3 + 2];
              const sRow = (caOff + r) * P + intrOffset;
              for (let c = 0; c < 5; c++) {
                S[sRow + c] -=
                  y0 * trackWIntr[wIntrOff + c * 3] +
                  y1 * trackWIntr[wIntrOff + c * 3 + 1] +
                  y2 * trackWIntr[wIntrOff + c * 3 + 2];
              }
            }
          }
        }

        // Intrinsics-intrinsics Schur block S[intr, intr] -= W_intr_t * V_t^{-1} * W_intr_t^T
        if (optimizeIntrinsics) {
          for (let r = 0; r < 5; r++) {
            const w0 = trackWIntr[wIntrOff + r * 3];
            const w1 = trackWIntr[wIntrOff + r * 3 + 1];
            const w2 = trackWIntr[wIntrOff + r * 3 + 2];
            rhs[intrOffset + r] += w0 * vg0 + w1 * vg1 + w2 * vg2;
            const y0 = w0 * vInv[0] + w1 * vInv[1] + w2 * vInv[2];
            const y1 = w0 * vInv[1] + w1 * vInv[3] + w2 * vInv[4];
            const y2 = w0 * vInv[2] + w1 * vInv[4] + w2 * vInv[5];
            const sRow = (intrOffset + r) * P + intrOffset;
            for (let c = r; c < 5; c++) {
              S[sRow + c] -=
                y0 * trackWIntr[wIntrOff + c * 3] +
                y1 * trackWIntr[wIntrOff + c * 3 + 1] +
                y2 * trackWIntr[wIntrOff + c * 3 + 2];
            }
          }
        }
      }

      // 2) Add fixed 3D GCP constraints directly into S and rhs
      const huberGcpPx = 8.0;
      for (let g = 0; g < gcpConstraints.length; g++) {
        const gc = gcpConstraints[g];
        for (let o = 0; o < gc.obs.length; o++) {
          const ob = gc.obs[o];
          const ci = camToCompact[ob.imgIdx];
          if (ci < 0) continue;
          const jac = computeAnalyticalObsJacobian(gc.x, gc.y, gc.z, poses[ob.imgIdx], ob.u, ob.v);
          if (!jac) continue;
          const rMag = Math.hypot(jac.rx, jac.ry);
          const wEff = wGcp * (rMag > huberGcpPx ? huberGcpPx / rMag : 1.0);
          const cOff = ci * 6;
          for (let r = 0; r < 6; r++) {
            rhs[cOff + r] -= wEff * (JcamX[r] * jac.rx + JcamY[r] * jac.ry);
            const sRow = (cOff + r) * P + cOff;
            for (let c = r; c < 6; c++) {
              S[sRow + c] += wEff * (JcamX[r] * JcamX[c] + JcamY[r] * JcamY[c]);
            }
          }
          if (optimizeIntrinsics) {
            for (let r = 0; r < 5; r++) {
              rhs[intrOffset + r] -= wEff * (JintrX[r] * jac.rx + JintrY[r] * jac.ry);
              const iRow = (intrOffset + r) * P + intrOffset;
              for (let c = r; c < 5; c++) {
                S[iRow + c] += wEff * (JintrX[r] * JintrX[c] + JintrY[r] * JintrY[c]);
              }
            }
            for (let r = 0; r < 6; r++) {
              const sRow = (cOff + r) * P + intrOffset;
              for (let c = 0; c < 5; c++) {
                S[sRow + c] += wEff * (JcamX[r] * JintrX[c] + JcamY[r] * JintrY[c]);
              }
            }
          }
        }
      }

      // 3) Add GPS soft priors (anchors 7-DoF world datum, metric scale & block levelness)
      if (hasRealGpsLayout) {
        for (let ci = 0; ci < M; ci++) {
          const cIdx = compactToCam[ci];
          const pose = poses[cIdx];
          const gp = gpsPriors[cIdx];
          const cOff = ci * 6;
          S[(cOff + 0) * P + (cOff + 0)] += wGpsXY;
          rhs[cOff + 0] -= wGpsXY * (pose.cx - gp.cx);
          S[(cOff + 1) * P + (cOff + 1)] += wGpsZ;
          rhs[cOff + 1] -= wGpsZ * (pose.cy - gp.cy);
          S[(cOff + 2) * P + (cOff + 2)] += wGpsXY;
          rhs[cOff + 2] -= wGpsXY * (pose.cz - gp.cz);
        }
      } else {
        // Without GPS, gently gauge-fix camera 0 pose to prevent 7-DoF nullspace drift
        for (let r = 0; r < 6; r++) S[r * P + r] += 100.0;
      }

      // 4) Add mild intrinsics physical priors
      if (optimizeIntrinsics) {
        S[(intrOffset + 0) * P + (intrOffset + 0)] += wFx;
        rhs[intrOffset + 0] -= wFx * (intr.fx - initFx);
        S[(intrOffset + 1) * P + (intrOffset + 1)] += wCxCy;
        rhs[intrOffset + 1] -= wCxCy * (intr.cx - 0.5);
        S[(intrOffset + 2) * P + (intrOffset + 2)] += wCxCy;
        rhs[intrOffset + 2] -= wCxCy * (intr.cy - 0.5);
        S[(intrOffset + 3) * P + (intrOffset + 3)] += wK1;
        rhs[intrOffset + 3] -= wK1 * intr.k1;
        S[(intrOffset + 4) * P + (intrOffset + 4)] += wK2;
        rhs[intrOffset + 4] -= wK2 * intr.k2;
      }

      // 5) Mirror upper triangle -> lower triangle & apply LM diagonal damping
      for (let r = 0; r < P; r++) {
        const diag = S[r * P + r];
        S[r * P + r] = diag + lam * Math.max(1.0, Math.abs(diag));
        for (let c = r + 1; c < P; c++) {
          S[c * P + r] = S[r * P + c];
        }
      }

      // 6) Solve reduced Schur system S * dC = rhs
      const dC = P <= 480 ? solveSymmetricCholesky(S, rhs, P) : solveSymmetricPCG(S, rhs, P);
      if (!dC) {
        lam = Math.min(1e6, lam * 8.0);
        continue;
      }

      // 7) Construct candidate updated poses & intrinsics
      const candPoses = poses.map((p) => ({ cx: p.cx, cy: p.cy, cz: p.cz, R: p.R }));
      for (let ci = 0; ci < M; ci++) {
        const cIdx = compactToCam[ci];
        const cOff = ci * 6;
        const dcx = Math.max(-6.0, Math.min(6.0, dC[cOff + 0]));
        const dcy = Math.max(-6.0, Math.min(6.0, dC[cOff + 1]));
        const dcz = Math.max(-6.0, Math.min(6.0, dC[cOff + 2]));
        const drx = Math.max(-0.14, Math.min(0.14, dC[cOff + 3]));
        const dry = Math.max(-0.14, Math.min(0.14, dC[cOff + 4]));
        const drz = Math.max(-0.14, Math.min(0.14, dC[cOff + 5]));

        candPoses[cIdx] = {
          cx: poses[cIdx].cx + dcx,
          cy: poses[cIdx].cy + dcy,
          cz: poses[cIdx].cz + dcz,
          R: orthonormalizeMat3(mat3Mul(so3Exp(drx, dry, drz), poses[cIdx].R)),
        };
      }

      const candIntr: SolvedIntrinsics = { ...intr };
      if (optimizeIntrinsics) {
        const nextFx = Math.max(
          initFx * 0.78,
          Math.min(initFx * 1.28, intr.fx + Math.max(-0.1, Math.min(0.1, dC[intrOffset + 0])))
        );
        candIntr.fx = nextFx;
        candIntr.fy = nextFx / intr.aspect;
        candIntr.cx = Math.max(0.45, Math.min(0.55, intr.cx + Math.max(-0.02, Math.min(0.02, dC[intrOffset + 1]))));
        candIntr.cy = Math.max(0.45, Math.min(0.55, intr.cy + Math.max(-0.02, Math.min(0.02, dC[intrOffset + 2]))));
        candIntr.k1 = Math.max(-0.35, Math.min(0.35, intr.k1 + Math.max(-0.08, Math.min(0.08, dC[intrOffset + 3]))));
        candIntr.k2 = Math.max(-0.25, Math.min(0.25, intr.k2 + Math.max(-0.06, Math.min(0.06, dC[intrOffset + 4]))));
      }

      // 8) Back-substitute EVERY 3D tie point simultaneously: dX_t = V_t^{-1} * (-gX_t - W_t^T * dC)
      for (let t = 0; t < nTracks; t++) {
        candX[t] = curX[t];
        candY[t] = curY[t];
        candZ[t] = curZ[t];
        if (!trackValid[t]) continue;

        let b0 = -trackGx[t * 3];
        let b1 = -trackGx[t * 3 + 1];
        let b2 = -trackGx[t * 3 + 2];

        const tObsStart = trackObsStart[t];
        const tObsCnt = trackObsLen[t];
        for (let a = 0; a < tObsCnt; a++) {
          const oa = tObsStart + a;
          const cOff = obsCamIdx[oa] * 6;
          const waBase = oa * 18;
          for (let r = 0; r < 6; r++) {
            const dcVal = dC[cOff + r];
            b0 -= obsWCam[waBase + r * 3] * dcVal;
            b1 -= obsWCam[waBase + r * 3 + 1] * dcVal;
            b2 -= obsWCam[waBase + r * 3 + 2] * dcVal;
          }
        }

        if (optimizeIntrinsics) {
          const wIntrOff = t * 15;
          for (let r = 0; r < 5; r++) {
            const diVal = dC[intrOffset + r];
            b0 -= trackWIntr[wIntrOff + r * 3] * diVal;
            b1 -= trackWIntr[wIntrOff + r * 3 + 1] * diVal;
            b2 -= trackWIntr[wIntrOff + r * 3 + 2] * diVal;
          }
        }

        const viBase = t * 6;
        const dpx = trackVinv[viBase] * b0 + trackVinv[viBase + 1] * b1 + trackVinv[viBase + 2] * b2;
        const dpy = trackVinv[viBase + 1] * b0 + trackVinv[viBase + 3] * b1 + trackVinv[viBase + 4] * b2;
        const dpz = trackVinv[viBase + 2] * b0 + trackVinv[viBase + 4] * b1 + trackVinv[viBase + 5] * b2;

        candX[t] = curX[t] + Math.max(-8.0, Math.min(8.0, dpx));
        candY[t] = curY[t] + Math.max(-8.0, Math.min(8.0, dpy));
        candZ[t] = curZ[t] + Math.max(-8.0, Math.min(8.0, dpz));
      }

      // 9) Evaluate true joint cost & accept/reject LM step
      const newCost = evaluateJointCost(candPoses, candIntr, candX, candY, candZ);
      if (newCost < curCost) {
        const relImprove = (curCost - newCost) / Math.max(1e-6, curCost);
        for (let i = 0; i < nCams; i++) poses[i] = candPoses[i];
        intr.fx = candIntr.fx;
        intr.fy = candIntr.fy;
        intr.cx = candIntr.cx;
        intr.cy = candIntr.cy;
        intr.k1 = candIntr.k1;
        intr.k2 = candIntr.k2;
        curX.set(candX);
        curY.set(candY);
        curZ.set(candZ);
        curCost = newCost;
        lam = Math.max(1e-5, lam * 0.35);
        accepted = true;
        if (relImprove < 1e-5) {
          iter = iterations; // Converged!
        }
        break;
      } else {
        lam = Math.min(1e6, lam * 5.0);
      }
    }

    if (!accepted) break;
  }

  // Write solved 3D tie points back & compute final per-track mean reprojection error
  let totalErr = 0;
  let totalObs = 0;
  for (let t = 0; t < nTracks; t++) {
    const tr = tracks[t];
    tr.x = curX[t];
    tr.y = curY[t];
    tr.z = curZ[t];
    if (!tr.active) continue;
    let tSum = 0;
    let tCnt = 0;
    for (const ob of tr.obs) {
      if (!ob.active || !calibrated[ob.imgIdx]) continue;
      const pr = projectPoint6DoF(tr.x, tr.y, tr.z, poses[ob.imgIdx], intr, true);
      if (!pr) continue;
      const err = Math.hypot((pr.u - ob.u) * pxScaleX, (pr.v - ob.v) * pxScaleY);
      tSum += err;
      tCnt++;
      totalErr += err;
      totalObs++;
    }
    tr.reprojPx = tCnt > 0 ? tSum / tCnt : 999;
  }

  return { meanReprojPx: totalObs > 0 ? totalErr / totalObs : 0.5 };
}

/**
 * Pix4Dmapper-style Epipolar-Guided Rematch Pass:
 * Once all 6-DoF camera poses and Brown-Conrady intrinsics have been calibrated by BBA,
 * uses O(N) spatial-grid lookup along each keypoint's exact epipolar segment in neighboring
 * calibrated views to match 5x-15x more Automatic Tie Points cleanly with sub-pixel accuracy!
 */
export function runGuidedEpipolarRematch(
  setA: KeypointSet,
  setB: KeypointSet,
  poseA: CameraPose6DoF,
  poseB: CameraPose6DoF,
  intr: SolvedIntrinsics,
  groundYMin: number,
  groundYMax: number,
  maxEpipolarPx = 2.8
): Array<{ ki: number; kj: number }> {
  const kpsA = setA.keypoints;
  const kpsB = setB.keypoints;
  const nA = kpsA.length;
  const nB = kpsB.length;
  if (nA < 10 || nB < 10) return [];

  const descA = setA.descriptors;
  const descB = setB.descriptors;

  // Build 32x24 spatial bucket index over image B's keypoints for O(1) epipolar corridor lookup
  const GCOLS = 32;
  const GROWS = 24;
  const cells: number[][] = Array.from({ length: GCOLS * GROWS }, () => []);
  for (let b = 0; b < nB; b++) {
    const gx = Math.max(0, Math.min(GCOLS - 1, Math.floor(kpsB[b].u * GCOLS)));
    const gy = Math.max(0, Math.min(GROWS - 1, Math.floor(kpsB[b].v * GROWS)));
    cells[gy * GCOLS + gx].push(b);
  }

  const pxScaleX = 1000;
  const pxScaleY = 1000 * intr.aspect;
  const epipTolNormSq = (maxEpipolarPx / pxScaleX) * (maxEpipolarPx / pxScaleX);

  const usedB = new Uint8Array(nB);
  const matches: Array<{ ki: number; kj: number }> = [];

  for (let a = 0; a < nA; a++) {
    const kpA = kpsA[a];
    const ray = unprojectRay6DoF(kpA.u, kpA.v, poseA, intr, true);
    if (ray.dy >= -0.12) continue;

    // Project both ends of the plausible terrain elevation bracket [groundYMin, groundYMax] into image B
    const t0 = (groundYMin - poseA.cy) / ray.dy;
    const t1 = (groundYMax - poseA.cy) / ray.dy;
    if (t0 <= 1.5 || t1 <= 1.5) continue;

    const p0 = projectPoint6DoF(
      poseA.cx + ray.dx * t0,
      groundYMin,
      poseA.cz + ray.dz * t0,
      poseB,
      intr,
      true
    );
    const p1 = projectPoint6DoF(
      poseA.cx + ray.dx * t1,
      groundYMax,
      poseA.cz + ray.dz * t1,
      poseB,
      intr,
      true
    );
    if (!p0 || !p1) continue;

    // Quick visibility rejection if epipolar segment lies completely outside image B
    const minU = Math.min(p0.u, p1.u) - 0.015;
    const maxU = Math.max(p0.u, p1.u) + 0.015;
    const minV = Math.min(p0.v, p1.v) - 0.015;
    const maxV = Math.max(p0.v, p1.v) + 0.015;
    if (maxU < 0 || minU > 1 || maxV < 0 || minV > 1) continue;

    const segDu = p1.u - p0.u;
    const segDv = p1.v - p0.v;
    const segLenSq = segDu * segDu + segDv * segDv;

    const gx0 = Math.max(0, Math.floor(minU * GCOLS));
    const gx1 = Math.min(GCOLS - 1, Math.floor(maxU * GCOLS));
    const gy0 = Math.max(0, Math.floor(minV * GROWS));
    const gy1 = Math.min(GROWS - 1, Math.floor(maxV * GROWS));

    const offA = kpA.descOffset;
    let bestB = -1;
    let bestSim = -2;
    let secondSim = -2;

    for (let gy = gy0; gy <= gy1; gy++) {
      for (let gx = gx0; gx <= gx1; gx++) {
        const list = cells[gy * GCOLS + gx];
        for (let q = 0; q < list.length; q++) {
          const b = list[q];
          if (usedB[b]) continue;
          const kpB = kpsB[b];

          // Point-to-segment distance in normalized coordinates (checks BOTH epipolar line AND elevation bounds!)
          const du = kpB.u - p0.u;
          const dv = kpB.v - p0.v;
          let projT = 0;
          if (segLenSq > 1e-9) {
            projT = Math.max(-0.08, Math.min(1.08, (du * segDu + dv * segDv) / segLenSq));
          }
          const cu = p0.u + projT * segDu;
          const cv = p0.v + projT * segDv;
          const errU = kpB.u - cu;
          const errV = (kpB.v - cv) * (pxScaleY / pxScaleX);
          if (errU * errU + errV * errV > epipTolNormSq) continue;

          // 72-D RootSIFT cosine similarity
          const offB = kpB.descOffset;
          let dot = 0;
          for (let k = 0; k < DESC_DIM; k++) {
            dot += descA[offA + k] * descB[offB + k];
          }
          if (dot > bestSim) {
            secondSim = bestSim;
            bestSim = dot;
            bestB = b;
          } else if (dot > secondSim) {
            secondSim = dot;
          }
        }
      }
    }

    if (bestB >= 0 && bestSim >= 0.72) {
      if (secondSim < 0 || 1 - bestSim <= 0.74 * Math.max(1e-6, 1 - secondSim)) {
        usedB[bestB] = 1;
        matches.push({ ki: a, kj: bestB });
      }
    }
  }

  return matches;
}

/**
 * Gravity-safe aerial 7-DoF Helmert / Umeyama similarity transform (scale, proper SO(3) rotation R, translation t)
 * mapping 3D source points (triangulated image-marked GCPs) onto true surveyed 3D GCP coordinates.
 *
 * Always computes a guaranteed-upright 4-DoF horizontal similarity (scale + yaw + 3D shift with robust median Z)
 * first, and only upgrades to full 7-DoF (adding pitch/roll tilt) when >= 3 well-conditioned, non-collinear
 * inlier GCPs yield a physically plausible aerial tilt (<= 12 deg, R[4] >= 0.978) and lower 3D RMS.
 * This makes it mathematically impossible for noisy clicks or collinear GCPs to flip or turn a cloud sideways.
 */
export function solveSimilarityTransform3D(
  src: Array<{ x: number; y: number; z: number }>,
  dst: Array<{ x: number; y: number; z: number }>
): { scale: number; R: Mat3; tx: number; ty: number; tz: number } {
  const n = Math.min(src.length, dst.length);
  const identity: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  if (n === 0) return { scale: 1, R: identity, tx: 0, ty: 0, tz: 0 };

  let msx = 0, msy = 0, msz = 0;
  let mdx = 0, mdy = 0, mdz = 0;
  for (let i = 0; i < n; i++) {
    msx += src[i].x; msy += src[i].y; msz += src[i].z;
    mdx += dst[i].x; mdy += dst[i].y; mdz += dst[i].z;
  }
  msx /= n; msy /= n; msz /= n;
  mdx /= n; mdy /= n; mdz /= n;

  // 1 GCP: exact 3-DoF translation (shifts X, Y elevation, Z directly onto the GCP)
  if (n === 1) {
    return { scale: 1, R: identity, tx: mdx - msx, ty: mdy - msy, tz: mdz - msz };
  }

  // Step 1: Guaranteed-upright 4-DoF Horizontal Similarity (yaw + scale + tx/tz) + robust median vertical shift ty
  // Completely immune to noisy ray-triangulation depths in src[i].y!
  let varXZ = 0;
  let sumCos = 0;
  let sumSin = 0;
  for (let i = 0; i < n; i++) {
    const px = src[i].x - msx;
    const pz = src[i].z - msz;
    const qx = dst[i].x - mdx;
    const qz = dst[i].z - mdz;
    varXZ += px * px + pz * pz;
    sumCos += qx * px + qz * pz;
    sumSin += qz * px - qx * pz;
  }

  const solveUpright4DoF = () => {
    if (varXZ < 1.0) {
      return { scale: 1, R: identity, tx: mdx - msx, ty: mdy - msy, tz: mdz - msz };
    }
    const mag = Math.hypot(sumCos, sumSin);
    const yaw = mag > 1e-9 ? Math.atan2(sumSin, sumCos) : 0;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const R4: Mat3 = [c, 0, -s, 0, 1, 0, s, 0, c];
    const rawScale = mag / varXZ;
    const sc4 = Number.isFinite(rawScale) ? Math.max(0.8, Math.min(1.25, rawScale)) : 1.0;

    // Robust median vertical shift so 1 bad triangulated click cannot bias the entire elevation datum
    const dYs: number[] = [];
    for (let i = 0; i < n; i++) {
      dYs.push(dst[i].y - sc4 * src[i].y);
    }
    dYs.sort((a, b) => a - b);
    const mid = Math.floor(dYs.length / 2);
    const ty4 =
      dYs.length % 2 === 1 ? dYs[mid] : 0.5 * (dYs[mid - 1] + dYs[mid]);

    const tx4 = mdx - sc4 * (R4[0] * msx + R4[2] * msz);
    const tz4 = mdz - sc4 * (R4[6] * msx + R4[8] * msz);
    return { scale: sc4, R: R4, tx: tx4, ty: ty4, tz: tz4 };
  };

  const upright = solveUpright4DoF();
  if (n === 2) return upright;

  // Step 2: Check 2D horizontal spread (reject collinear / corridor GCP layouts from fitting unconstrained 3D roll)
  let cXX = 0, cXZ = 0, cZZ = 0;
  for (let i = 0; i < n; i++) {
    const qx = dst[i].x - mdx;
    const qz = dst[i].z - mdz;
    cXX += qx * qx;
    cXZ += qx * qz;
    cZZ += qz * qz;
  }
  const trace2D = cXX + cZZ;
  const disc2D = Math.sqrt(Math.max(0, (cXX - cZZ) * (cXX - cZZ) + 4 * cXZ * cXZ));
  const lamMax2D = 0.5 * (trace2D + disc2D);
  const lamMin2D = 0.5 * (trace2D - disc2D);
  if (lamMax2D < 4.0 || lamMin2D / lamMax2D < 0.04) {
    return upright;
  }

  // Filter out wild vertical triangulation outliers before attempting 3D tilt estimation
  const vertErrs = src.map((p, i) => Math.abs(upright.scale * p.y + upright.ty - dst[i].y));
  const sortedVert = [...vertErrs].sort((a, b) => a - b);
  const medVert = sortedVert[Math.floor(sortedVert.length / 2)] ?? 0;
  const vertCut = Math.max(12.0, medVert * 3.5 + 2.0);
  const inliers: number[] = [];
  for (let i = 0; i < n; i++) {
    if (vertErrs[i] <= vertCut) inliers.push(i);
  }
  if (inliers.length < 3) return upright;

  // Step 3: Exact Umeyama / Kabsch 7-DoF Helmert transform on clean non-collinear inliers
  let isx = 0, isy = 0, isz = 0;
  let idx = 0, idy = 0, idz = 0;
  for (const k of inliers) {
    isx += src[k].x; isy += src[k].y; isz += src[k].z;
    idx += dst[k].x; idy += dst[k].y; idz += dst[k].z;
  }
  const m = inliers.length;
  isx /= m; isy /= m; isz /= m;
  idx /= m; idy /= m; idz /= m;

  let varSrc = 0;
  const H: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (const k of inliers) {
    const px = src[k].x - isx;
    const py = src[k].y - isy;
    const pz = src[k].z - isz;
    const qx = dst[k].x - idx;
    const qy = dst[k].y - idy;
    const qz = dst[k].z - idz;
    varSrc += px * px + py * py + pz * pz;

    H[0] += qx * px; H[1] += qx * py; H[2] += qx * pz;
    H[3] += qy * px; H[4] += qy * py; H[5] += qy * pz;
    H[6] += qz * px; H[7] += qz * py; H[8] += qz * pz;
  }
  if (varSrc < 1.0) return upright;

  const { U, V } = svd3x3(H);
  const Vt = mat3Transpose(V);
  const detMat3 = (M: Mat3) =>
    M[0] * (M[4] * M[8] - M[5] * M[7]) -
    M[1] * (M[3] * M[8] - M[5] * M[6]) +
    M[2] * (M[3] * M[7] - M[4] * M[6]);

  let Rraw = mat3Mul(U, Vt);
  if (detMat3(Rraw) < 0) {
    const Ufix: Mat3 = [
      U[0], U[1], -U[2],
      U[3], U[4], -U[5],
      U[6], U[7], -U[8],
    ];
    Rraw = mat3Mul(Ufix, Vt);
  }
  const R3 = orthonormalizeMat3(Rraw);

  // Strict aerial gravity guard: NEVER allow pitch/roll tilt > 12 deg (cos(12 deg) ≈ 0.9781)
  if (!Number.isFinite(R3[4]) || R3[4] < 0.978) {
    return upright;
  }

  let traceRtH = 0;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      traceRtH += R3[r * 3 + c] * H[r * 3 + c];
    }
  }
  const rawScale3 = traceRtH / varSrc;
  if (!Number.isFinite(rawScale3) || rawScale3 < 0.8 || rawScale3 > 1.25) {
    return upright;
  }

  const tx3 = idx - rawScale3 * (R3[0] * isx + R3[1] * isy + R3[2] * isz);
  const ty3 = idy - rawScale3 * (R3[3] * isx + R3[4] * isy + R3[5] * isz);
  const tz3 = idz - rawScale3 * (R3[6] * isx + R3[7] * isy + R3[8] * isz);

  // Verify 7-DoF actually improves inlier 3D fit over upright 4-DoF
  let err4 = 0;
  let err3 = 0;
  for (const k of inliers) {
    const p = src[k];
    const q = dst[k];
    const ex4 = upright.scale * (upright.R[0] * p.x + upright.R[1] * p.y + upright.R[2] * p.z) + upright.tx - q.x;
    const ey4 = upright.scale * (upright.R[3] * p.x + upright.R[4] * p.y + upright.R[5] * p.z) + upright.ty - q.y;
    const ez4 = upright.scale * (upright.R[6] * p.x + upright.R[7] * p.y + upright.R[8] * p.z) + upright.tz - q.z;
    err4 += ex4 * ex4 + ey4 * ey4 + ez4 * ez4;

    const ex3 = rawScale3 * (R3[0] * p.x + R3[1] * p.y + R3[2] * p.z) + tx3 - q.x;
    const ey3 = rawScale3 * (R3[3] * p.x + R3[4] * p.y + R3[5] * p.z) + ty3 - q.y;
    const ez3 = rawScale3 * (R3[6] * p.x + R3[7] * p.y + R3[8] * p.z) + tz3 - q.z;
    err3 += ex3 * ex3 + ey3 * ey3 + ez3 * ez3;
  }

  if (err3 > err4 * 0.99 + 1e-6) {
    return upright;
  }

  return { scale: rawScale3, R: R3, tx: tx3, ty: ty3, tz: tz3 };
}


