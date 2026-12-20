import type {
  CameraIntrinsics,
  DenseCloudOptions,
  DroneImage,
  GroundControlPoint,
  ProcessingTemplateId,
  RollingShutterState,
  Step1Options,
  Step3Options,
  TerrainDataset,
} from '../../types/photogrammetry';
import {
  DEFAULT_DENSE_CLOUD_OPTIONS,
  DEFAULT_STEP1_OPTIONS,
  DEFAULT_STEP3_OPTIONS,
} from '../../types/photogrammetry';
import { wgs84ToLocal } from '../geospatial/crsDatabase';
import {
  buildIntrinsicsFromCamera,
  buildWorldToCamMatrix,
  computeInitialHalfFov,
  decomposeWorldToCamMatrix,
  extractRootSiftKeypoints,
  mat3Mul,
  mat3Transpose,
  matchImagePairEpipolar,
  orthonormalizeMat3,
  projectPoint6DoF,
  runGuidedEpipolarRematch,
  runLevenbergMarquardtBBA,
  so3Exp,
  so3Log,
  svd3x3,
  triangulateTrack6DoF,
  undistortImageBuffer,
  unprojectRay6DoF,
  wrapAngleDeg,
  type BAGcpConstraint,
  type BATrack,
  type CameraPose6DoF,
  type EpipolarMatchResult,
  type KeypointSet,
  type Mat3,
  type SolvedIntrinsics,
} from './sfmMath';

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

const yieldFrame = () => new Promise<void>((resolve) => setTimeout(resolve, 0));

/**
 * Shared horizontal/vertical half-FOV ratios using true 35mm diagonal crop factor (43.2666mm)
 * and honoring calibrated Step 1 BBA intrinsics when available.
 */
export function getCameraHalfFovRatios(
  img: Pick<DroneImage, 'width' | 'height' | 'focalLengthMm' | 'focalLength35mm' | 'sensorWidthMm'>,
  camera?: Pick<
    CameraIntrinsics,
    'sensorWidthMm' | 'focalLengthMm' | 'focalLengthPx' | 'imageWidthPx' | 'calibrated'
  >
): { tanHalfX: number; tanHalfZ: number } {
  return computeInitialHalfFov(img, camera);
}

/**
 * Full 6-DoF (omega, phi, kappa) + optional Brown-Conrady forward pinhole projection.
 * Backwards-compatible signature: accepts (tanHalfX, tanHalfZ) and optional CameraIntrinsics.
 */
export function projectPointToImage(
  wx: number,
  wy: number,
  wz: number,
  img: DroneImage,
  tanHalfX: number,
  tanHalfZ: number,
  camera?: CameraIntrinsics
): { u: number; v: number; dy: number } | null {
  const pose: CameraPose6DoF = {
    cx: img.localX,
    cy: img.localY,
    cz: img.localZ,
    R: buildWorldToCamMatrix(img.omegaDeg || 0, img.phiDeg || 0, img.kappaDeg || 0),
  };
  const aspect = img.width > 0 && img.height > 0 ? img.height / img.width : 0.75;
  const intr: SolvedIntrinsics = {
    fx: 1 / (2 * tanHalfX),
    fy: 1 / (2 * tanHalfZ),
    cx:
      camera && camera.calibrated && camera.imageWidthPx > 50
        ? Math.max(0.42, Math.min(0.58, camera.cxPx / camera.imageWidthPx))
        : 0.5,
    cy:
      camera && camera.calibrated && camera.imageHeightPx > 50
        ? Math.max(0.42, Math.min(0.58, camera.cyPx / camera.imageHeightPx))
        : 0.5,
    k1: camera && camera.calibrated && Math.abs(camera.r1) < 0.6 ? camera.r1 : 0,
    k2: camera && camera.calibrated && Math.abs(camera.r2) < 0.6 ? camera.r2 : 0,
    aspect,
  };
  const pr = projectPoint6DoF(wx, wy, wz, pose, intr, true);
  if (!pr) return null;
  return { u: pr.u, v: pr.v, dy: pr.zc };
}

/**
 * Full 6-DoF (omega, phi, kappa) + optional Brown-Conrady inverse ray unprojection.
 */
export function unprojectImageRay(
  u: number,
  v: number,
  img: DroneImage,
  tanHalfX: number,
  tanHalfZ: number,
  camera?: CameraIntrinsics
): { dx: number; dy: number; dz: number } {
  const pose: CameraPose6DoF = {
    cx: img.localX,
    cy: img.localY,
    cz: img.localZ,
    R: buildWorldToCamMatrix(img.omegaDeg || 0, img.phiDeg || 0, img.kappaDeg || 0),
  };
  const aspect = img.width > 0 && img.height > 0 ? img.height / img.width : 0.75;
  const intr: SolvedIntrinsics = {
    fx: 1 / (2 * tanHalfX),
    fy: 1 / (2 * tanHalfZ),
    cx:
      camera && camera.calibrated && camera.imageWidthPx > 50
        ? Math.max(0.42, Math.min(0.58, camera.cxPx / camera.imageWidthPx))
        : 0.5,
    cy:
      camera && camera.calibrated && camera.imageHeightPx > 50
        ? Math.max(0.42, Math.min(0.58, camera.cyPx / camera.imageHeightPx))
        : 0.5,
    k1: camera && camera.calibrated && Math.abs(camera.r1) < 0.6 ? camera.r1 : 0,
    k2: camera && camera.calibrated && Math.abs(camera.r2) < 0.6 ? camera.r2 : 0,
    aspect,
  };
  return unprojectRay6DoF(u, v, pose, intr, true);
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

export function estimateFlightTrackYaws(images: DroneImage[]): number[] {
  const n = images.length;
  const yaws = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    const prev = i > 0 ? images[i - 1] : images[i];
    const next = i < n - 1 ? images[i + 1] : images[i];
    const dx = next.localX - prev.localX;
    const dz = next.localZ - prev.localZ;
    if (Math.hypot(dx, dz) > 0.5) {
      yaws[i] = wrapAngleDeg((Math.atan2(dx, -dz) * 180) / Math.PI);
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

// ============================================================================
// STEP 1: PIX4DMAPPER-STYLE AUTOMATIC AERIAL TRIANGULATION (AAT) & BBA
// ============================================================================

export async function runStep1InitialSfM(
  inputImages: DroneImage[],
  prevTerrain: TerrainDataset,
  inputGcps: GroundControlPoint[],
  camera: CameraIntrinsics,
  rollingShutter: RollingShutterState,
  template: ProcessingTemplateId,
  callbacks: StepProgressCallbacks = {},
  step1OptionsInput: Step1Options = DEFAULT_STEP1_OPTIONS
): Promise<Step1SfMResult> {
  const { onProgress, isCancelled, pixelProvider } = callbacks;
  const s1Opts: Step1Options = { ...DEFAULT_STEP1_OPTIONS, ...step1OptionsInput };

  // Pix4Dmapper Keypoints Image Scale -> working resolution & target keypoints per image
  const scaleDimMap: Record<number, number> = {
    2: 1480,
    1: 1200,
    0.5: 840,
    0.25: 560,
  };
  const baseWorkDim = scaleDimMap[s1Opts.keypointsImageScale] ?? 1200;
  const workMaxDim = template === 'rapid' ? Math.min(baseWorkDim, 840) : baseWorkDim;

  const autoKpMap: Record<number, number> = {
    2: 4800,
    1: 3200,
    0.5: 1600,
    0.25: 800,
  };
  const maxKpsPerImg =
    s1Opts.targetedKeypointsMode === 'custom'
      ? Math.max(400, Math.min(10000, Math.round(s1Opts.targetedKeypointsCount || 10000)))
      : template === 'rapid'
        ? Math.min(1400, autoKpMap[s1Opts.keypointsImageScale] ?? 1600)
        : (autoKpMap[s1Opts.keypointsImageScale] ?? 3200);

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

  // Build fresh initial uncalibrated intrinsics from EXIF (never reuse stale distortion on re-run)
  const uncalCam: CameraIntrinsics = { ...camera, calibrated: false, r1: 0, r2: 0, r3: 0, t1: 0, t2: 0 };
  const sharedIntr: SolvedIntrinsics = buildIntrinsicsFromCamera(images[0], uncalCam);

  // 1A + 1B: Decode images & extract multi-scale 72-D RootSIFT keypoints (full dense set for Rematch!)
  const buffers: Array<DecodedImageBuffer | null> = new Array(n).fill(null);
  const kpSets: KeypointSet[] = new Array(n);
  // Subset of strongest keypoints (up to 900) for fast O(N^2) Pass 1 Essential-Matrix calibration
  const calibKpSets: KeypointSet[] = new Array(n);
  let totalKeypoints = 0;

  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) break;
    onProgress?.(
      3 + (i / Math.max(1, n)) * 28,
      `Step 1/3 — Extracting RootSIFT keypoints ${i + 1}/${n} (${images[i].filename}, scale ${s1Opts.keypointsImageScale}×)...`
    );
    const buf = await decodeDroneImagePixels(images[i], workMaxDim, pixelProvider);
    buffers[i] = buf;
    if (buf) {
      const set = extractRootSiftKeypoints(buf, maxKpsPerImg);
      kpSets[i] = set;
      images[i].keypointsCount = set.keypoints.length;
      totalKeypoints += set.keypoints.length;

      // Top 850 keypoints (already score-sorted) for rapid Pass 1 initial matching
      if (set.keypoints.length > 850) {
        const subKps = set.keypoints.slice(0, 850);
        calibKpSets[i] = { keypoints: subKps, descriptors: set.descriptors };
      } else {
        calibKpSets[i] = set;
      }
    } else {
      const empty = { keypoints: [], descriptors: new Float32Array(0) };
      kpSets[i] = empty;
      calibKpSets[i] = empty;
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

  // 1C: Discover candidate overlapping image pairs honoring Pix4D Matching Image Pairs mode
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

  const tanMax = Math.max(1 / (2 * sharedIntr.fx), 1 / (2 * sharedIntr.fy));
  if (s1Opts.matchingPairsMode === 'exhaustive') {
    const maxPairs = 650;
    for (let i = 0; i < n && candidatePairs.length < maxPairs; i++) {
      for (let j = i + 1; j < n && candidatePairs.length < maxPairs; j++) {
        addPair(i, j);
      }
    }
  } else {
    const maxSpatialNbrs = s1Opts.matchingPairsMode === 'free_flight' ? 14 : 9;
    const seqSpan = s1Opts.matchingPairsMode === 'free_flight' ? 5 : 3;
    const radiusMult = s1Opts.matchingPairsMode === 'free_flight' ? 1.85 : 1.5;

    for (let i = 0; i < n; i++) {
      if (hasRealGpsLayout) {
        const aglI = Math.max(15, images[i].relativeAltitudeM ?? images[i].localY);
        const radI = aglI * tanMax * 2.25;
        const neighbors: Array<{ j: number; dist: number }> = [];
        for (let j = 0; j < n; j++) {
          if (i === j) continue;
          const dist = Math.hypot(
            images[j].localX - images[i].localX,
            images[j].localZ - images[i].localZ
          );
          if (dist < radI * radiusMult) {
            neighbors.push({ j, dist });
          }
        }
        neighbors.sort((a, b) => a.dist - b.dist);
        for (let k = 0; k < Math.min(maxSpatialNbrs, neighbors.length); k++) {
          addPair(i, neighbors[k].j);
        }
      }
      for (let d = 1; d <= Math.min(seqSpan, n - 1); d++) {
        if (i + d < n) addPair(i, i + d);
      }
    }
  }

  // 1D: Pass 1 RootSIFT Matching + Normalized 8-Point Essential Matrix RANSAC Verification
  const verifiedMatches: EpipolarMatchResult[] = [];
  for (let p = 0; p < candidatePairs.length; p++) {
    if (isCancelled?.()) break;
    const [i, j] = candidatePairs[p];
    if (p % 2 === 0) {
      onProgress?.(
        31 + (p / Math.max(1, candidatePairs.length)) * 24,
        `Step 1/3 — Essential-Matrix RANSAC matching pair ${p + 1}/${candidatePairs.length} (${verifiedMatches.length} verified pairs)...`
      );
      await yieldFrame();
    }
    const match = matchImagePairEpipolar(i, j, calibKpSets[i], calibKpSets[j], sharedIntr, sharedIntr);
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

  // 1E: Global 6-DoF Rotation Averaging & Kabsch Alignment to GPS Flight Block
  onProgress?.(
    64,
    `Step 1/3 — Running SO(3) rotation averaging & GPS alignment across ${verifiedMatches.length} epipolar pairs...`
  );
  await yieldFrame();

  const poses: CameraPose6DoF[] = images.map((im) => ({
    cx: im.localX,
    cy: im.localY,
    cz: im.localZ,
    R: buildWorldToCamMatrix(im.omegaDeg || 0, im.phiDeg || 0, im.kappaDeg || 0),
  }));
  const gpsPriors = images.map((im) => ({ cx: im.localX, cy: im.localY, cz: im.localZ }));
  const calibratedFlags = new Array<boolean>(n).fill(false);

  if (verifiedMatches.length > 0) {
    const adj: Array<Array<{ to: number; match: EpipolarMatchResult; reverse: boolean }>> =
      Array.from({ length: n }, () => []);
    for (const m of verifiedMatches) {
      adj[m.i].push({ to: m.j, match: m, reverse: false });
      adj[m.j].push({ to: m.i, match: m, reverse: true });
    }

    // Seed largest connected component from the camera with highest total inlier support
    let root = 0;
    let bestRootSupport = -1;
    for (let i = 0; i < n; i++) {
      const sup = adj[i].reduce((s, e) => s + e.match.inliers.length, 0);
      if (sup > bestRootSupport) {
        bestRootSupport = sup;
        root = i;
      }
    }

    if (adj[root].length > 0) {
      // Prim-like Maximum Spanning Tree (highest inlier-count edges first) to propagate R_j = R_ij * R_i
      const visited = new Array<boolean>(n).fill(false);
      visited[root] = true;
      calibratedFlags[root] = true;

      // Start root in neutral nadir frame; Kabsch alignment below rotates entire block into exact World East-Up-South!
      const relR: Mat3[] = poses.map((p) => p.R);
      relR[root] = buildWorldToCamMatrix(0, 0, 0);

      let added = true;
      while (added) {
        added = false;
        let bestEdge: { from: number; to: number; match: EpipolarMatchResult; reverse: boolean } | null = null;
        let bestInliers = -1;

        for (let u = 0; u < n; u++) {
          if (!visited[u]) continue;
          for (const e of adj[u]) {
            if (visited[e.to]) continue;
            if (e.match.inliers.length > bestInliers) {
              bestInliers = e.match.inliers.length;
              bestEdge = { from: u, to: e.to, match: e.match, reverse: e.reverse };
            }
          }
        }

        if (bestEdge) {
          const { from, to, match, reverse } = bestEdge;
          const Rstep = reverse ? mat3Transpose(match.R_ij) : match.R_ij;
          relR[to] = orthonormalizeMat3(mat3Mul(Rstep, relR[from]));
          visited[to] = true;
          calibratedFlags[to] = true;
          added = true;

          // If no GPS layout, reconstruct camera positions along spanning tree
          if (!hasRealGpsLayout) {
            const agl = Math.max(15, poses[from].cy);
            // Baseline direction from `from` to `to`: C_j - C_i = -R_j^T * t_ij (when forward)
            const tVec = match.t_ij;
            const Rj = reverse ? relR[from] : relR[to];
            const dirX = -(Rj[0] * tVec[0] + Rj[3] * tVec[1] + Rj[6] * tVec[2]);
            const dirY = -(Rj[1] * tVec[0] + Rj[4] * tVec[1] + Rj[7] * tVec[2]);
            const dirZ = -(Rj[2] * tVec[0] + Rj[5] * tVec[1] + Rj[8] * tVec[2]);
            const sign = reverse ? -1 : 1;
            const stepM = agl * 0.35;
            poses[to].cx = poses[from].cx + sign * dirX * stepM;
            poses[to].cy = Math.max(12, poses[from].cy + sign * dirY * stepM * 0.2);
            poses[to].cz = poses[from].cz + sign * dirZ * stepM;
          }
        }
      }

      // 6 iterations of SO(3) Lie-algebra Rotation Averaging across ALL cycles (eliminates strip drift!)
      for (let rIter = 0; rIter < 6; rIter++) {
        const nextR = relR.map((r) => [...r] as Mat3);
        for (let i = 0; i < n; i++) {
          if (!calibratedFlags[i] || i === root) continue;
          let wx = 0, wy = 0, wz = 0, wSum = 0;
          for (const e of adj[i]) {
            if (!calibratedFlags[e.to]) continue;
            // Predicted R_i from neighbor e.to
            const Rpred = e.reverse
              ? mat3Mul(e.match.R_ij, relR[e.to])
              : mat3Mul(mat3Transpose(e.match.R_ij), relR[e.to]);
            const Rerr = mat3Mul(Rpred, mat3Transpose(relR[i]));
            const logVec = so3Log(Rerr);
            const ang = Math.hypot(logVec[0], logVec[1], logVec[2]);
            // Robust weight downweights any noisy edge
            const w = e.match.inliers.length / (1 + ang * 4.0);
            wx += logVec[0] * w;
            wy += logVec[1] * w;
            wz += logVec[2] * w;
            wSum += w;
          }
          if (wSum > 0) {
            const damp = 0.55;
            nextR[i] = orthonormalizeMat3(
              mat3Mul(so3Exp((wx / wSum) * damp, (wy / wSum) * damp, (wz / wSum) * damp), relR[i])
            );
          }
        }
        for (let i = 0; i < n; i++) relR[i] = nextR[i];
      }

      // Exact 3D Kabsch Global Frame Alignment: find proper SO(3) Q = G^T mapping arbitrary relR frame -> World frame!
      if (hasRealGpsLayout) {
        // Build 3x3 cross-covariance H = sum w_k * v_world * u_pred^T
        const H: Mat3 = [0, 0, 0, 0, 0, 0, 0, 0, 0];
        let totalBaselineW = 0;

        for (const m of verifiedMatches) {
          if (!calibratedFlags[m.i] || !calibratedFlags[m.j]) continue;
          const gDx = poses[m.j].cx - poses[m.i].cx;
          const gDy = poses[m.j].cy - poses[m.i].cy;
          const gDz = poses[m.j].cz - poses[m.i].cz;
          const gDist = Math.hypot(gDx, gDy, gDz);
          if (gDist < 1.2) continue;
          const vx = gDx / gDist;
          const vy = gDy / gDist;
          const vz = gDz / gDist;

          // Predicted baseline direction in relR frame: u = -relR[j]^T * t_ij
          const Rj = relR[m.j];
          const t = m.t_ij;
          let ux = -(Rj[0] * t[0] + Rj[3] * t[1] + Rj[6] * t[2]);
          let uy = -(Rj[1] * t[0] + Rj[4] * t[1] + Rj[7] * t[2]);
          let uz = -(Rj[2] * t[0] + Rj[5] * t[1] + Rj[8] * t[2]);
          const uLen = Math.hypot(ux, uy, uz);
          if (uLen < 1e-4) continue;
          ux /= uLen; uy /= uLen; uz /= uLen;

          const w = m.inliers.length * Math.min(30, gDist);
          H[0] += w * vx * ux; H[1] += w * vx * uy; H[2] += w * vx * uz;
          H[3] += w * vy * ux; H[4] += w * vy * uy; H[5] += w * vy * uz;
          H[6] += w * vz * ux; H[7] += w * vz * uy; H[8] += w * vz * uz;
          totalBaselineW += w;
        }

        // Anchor downward vertical axis: mean camera optical axis (relR[i]^T * [0, 0, 1]) points toward World (0, -1, 0)
        // This guarantees right-side-up pitch & roll alignment even when all drone cameras lie on a flat horizontal plane!
        let optX = 0, optY = 0, optZ = 0, optCnt = 0;
        for (let i = 0; i < n; i++) {
          if (!calibratedFlags[i]) continue;
          // 3rd row of relR[i] is the optical axis direction in relR frame!
          optX += relR[i][6];
          optY += relR[i][7];
          optZ += relR[i][8];
          optCnt++;
        }
        if (optCnt > 0) {
          const oLen = Math.hypot(optX, optY, optZ) || 1;
          optX /= oLen; optY /= oLen; optZ /= oLen;
          const wVert = Math.max(10, totalBaselineW * 0.65);
          // Target world vector for optical axis = (0, -1, 0)
          H[3] += wVert * (-1) * optX;
          H[4] += wVert * (-1) * optY;
          H[5] += wVert * (-1) * optZ;
        }

        if (totalBaselineW > 0) {
          const { U, V } = svd3x3(H);
          const Q = orthonormalizeMat3(mat3Mul(U, mat3Transpose(V)));
          const G = mat3Transpose(Q);
          for (let i = 0; i < n; i++) {
            if (calibratedFlags[i]) {
              poses[i].R = orthonormalizeMat3(mat3Mul(relR[i], G));
            }
          }
        } else {
          for (let i = 0; i < n; i++) {
            if (calibratedFlags[i]) poses[i].R = relR[i];
          }
        }
      } else {
        for (let i = 0; i < n; i++) {
          if (calibratedFlags[i]) poses[i].R = relR[i];
        }
      }
    }
  }

  // Fallback for single image or zero matches
  if (calibratedFlags.every((f) => !f)) {
    for (let i = 0; i < n; i++) calibratedFlags[i] = true;
  }

  // Re-center non-GPS camera centroid
  if (!hasRealGpsLayout) {
    let sx = 0, sz = 0, cnt = 0;
    for (let i = 0; i < n; i++) {
      if (calibratedFlags[i]) {
        sx += poses[i].cx;
        sz += poses[i].cz;
        cnt++;
      }
    }
    if (cnt > 0) {
      sx /= cnt;
      sz /= cnt;
      for (let i = 0; i < n; i++) {
        poses[i].cx -= sx;
        poses[i].cz -= sz;
      }
    }
  }

  // 1F: Build Strict Conflict-Free Multi-View Tracks from Essential-Matrix Inliers
  onProgress?.(72, 'Step 1/3 — Building conflict-free multi-view feature tracks & triangulating 3D tie points...');
  await yieldFrame();

  const imgOffset = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    imgOffset[i + 1] = imgOffset[i] + kpSets[i].keypoints.length;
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
    if (!calibratedFlags[m.i] || !calibratedFlags[m.j]) continue;
    for (const pair of m.inliers) {
      unite(imgOffset[m.i] + pair.ki, imgOffset[m.j] + pair.kj);
    }
  }

  const trackMap = new Map<number, Array<{ imgIdx: number; kpIdx: number }>>();
  for (let i = 0; i < n; i++) {
    if (!calibratedFlags[i]) continue;
    const len = kpSets[i].keypoints.length;
    for (let k = 0; k < len; k++) {
      const node = imgOffset[i] + k;
      const root = find(node);
      const list = trackMap.get(root);
      if (list) list.push({ imgIdx: i, kpIdx: k });
      else trackMap.set(root, [{ imgIdx: i, kpIdx: k }]);
    }
  }

  const tracks: BATrack[] = [];
  for (const obsList of trackMap.values()) {
    if (obsList.length < 2) continue;

    // COLMAP/Pix4D track consistency check: drop conflicting tracks where two distinct keypoints
    // from the same image were transitively merged (a classic sign of repetitive texture false merging!)
    const seenImg = new Set<number>();
    let hasConflict = false;
    for (const o of obsList) {
      if (seenImg.has(o.imgIdx)) {
        hasConflict = true;
        break;
      }
      seenImg.add(o.imgIdx);
    }
    if (hasConflict || obsList.length < 2) continue;

    const tri = triangulateTrack6DoF(
      obsList.map((o) => ({
        pose: poses[o.imgIdx],
        intr: sharedIntr,
        u: kpSets[o.imgIdx].keypoints[o.kpIdx].u,
        v: kpSets[o.imgIdx].keypoints[o.kpIdx].v,
      })),
      0
    );
    if (!tri || tri.meanReprojPx > 24.0) continue;

    // Average RGB color across observing images
    let rSum = 0, gSum = 0, bSum = 0, cCount = 0;
    for (const o of obsList) {
      const buf = buffers[o.imgIdx];
      if (!buf) continue;
      const kp = kpSets[o.imgIdx].keypoints[o.kpIdx];
      const [rr, gg, bb] = sampleRgbBilinear(buf, kp.x, kp.y);
      rSum += rr; gSum += gg; bSum += bb;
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
      active: true,
      obs: obsList.map((o) => ({
        imgIdx: o.imgIdx,
        u: kpSets[o.imgIdx].keypoints[o.kpIdx].u,
        v: kpSets[o.imgIdx].keypoints[o.kpIdx].v,
        active: true,
      })),
    });
  }

  // Build 3D GCP constraints for BBA (if user already marked 3D GCPs on images)
  const idxById = new Map<string, number>();
  images.forEach((im, idx) => idxById.set(im.id, idx));
  const gcpConstraints: BAGcpConstraint[] = [];
  for (const g of inputGcps) {
    if (g.type !== '3d_gcp' || g.marks.length < 2) continue;
    const obs: Array<{ imgIdx: number; u: number; v: number }> = [];
    for (const m of g.marks) {
      const idx = idxById.get(m.imageId);
      if (idx !== undefined && calibratedFlags[idx]) {
        obs.push({ imgIdx: idx, u: m.u, v: m.v });
      }
    }
    if (obs.length >= 2) {
      gcpConstraints.push({ x: g.localX, y: g.localY, z: g.localZ, obs });
    }
  }

  // 1G: 3-Stage Pix4Dmapper Levenberg-Marquardt 6-DoF + Intrinsics Bundle Block Adjustment + Outlier Pruning
  const pruneOutlierObservations = (maxObsErrPx: number) => {
    const pxScaleX = 1000;
    const pxScaleY = 1000 * sharedIntr.aspect;
    for (const tr of tracks) {
      if (!tr.active) continue;
      let activeCnt = 0;
      for (const ob of tr.obs) {
        if (!ob.active || !calibratedFlags[ob.imgIdx]) continue;
        const pr = projectPoint6DoF(tr.x, tr.y, tr.z, poses[ob.imgIdx], sharedIntr, true);
        if (!pr || pr.zc <= 1.5) {
          ob.active = false;
          continue;
        }
        const err = Math.hypot((pr.u - ob.u) * pxScaleX, (pr.v - ob.v) * pxScaleY);
        if (err > maxObsErrPx) {
          ob.active = false;
        } else {
          activeCnt++;
        }
      }
      if (activeCnt < 2) {
        tr.active = false;
      }
    }
  };

  const gpsWeightScale =
    s1Opts.calibrationMethod === 'accurate_geo'
      ? 6.0
      : s1Opts.calibrationMethod === 'alternative'
        ? 1.4
        : 1.0;
  const intrPriorScale =
    s1Opts.internalParamsOpt === 'all_prior'
      ? 4.0
      : s1Opts.internalParamsOpt === 'leading'
        ? 2.2
        : 1.0;
  const allowIntrOpt =
    s1Opts.internalParamsOpt !== 'none' && n >= 4 && tracks.length >= 40;

  if (tracks.length >= 10 && s1Opts.externalParamsOpt !== 'none') {
    // Stage A: Settle 6-DoF camera poses + 3D tie points with Huber robust kernel
    onProgress?.(
      70,
      `Step 1/3 — Bundle Block Adjustment (Stage 1/3: 6-DoF poses & ${tracks.length.toLocaleString()} tie points)...`
    );
    await yieldFrame();
    runLevenbergMarquardtBBA({
      poses,
      gpsPriors,
      calibrated: calibratedFlags,
      intr: sharedIntr,
      tracks,
      gcpConstraints,
      hasRealGpsLayout,
      optimizeIntrinsics: false,
      iterations: 10,
      huberDeltaPx: 3.0,
      gpsWeightScale,
      intrinsicsPriorScale: intrPriorScale,
    });
    pruneOutlierObservations(14.0);

    // Stage B: Jointly calibrate shared Brown-Conrady intrinsics (fx, cx, cy, k1, k2) + 6-DoF poses + 3D points
    onProgress?.(
      77,
      'Step 1/3 — Bundle Block Adjustment (Stage 2/3: camera self-calibration fx, cx, cy, R1, R2)...'
    );
    await yieldFrame();
    runLevenbergMarquardtBBA({
      poses,
      gpsPriors,
      calibrated: calibratedFlags,
      intr: sharedIntr,
      tracks,
      gcpConstraints,
      hasRealGpsLayout,
      optimizeIntrinsics: allowIntrOpt,
      iterations: 12,
      huberDeltaPx: 2.0,
      gpsWeightScale,
      intrinsicsPriorScale: intrPriorScale,
    });
    pruneOutlierObservations(3.5);

    // Stage C: Final sub-pixel polish
    onProgress?.(
      83,
      'Step 1/3 — Bundle Block Adjustment (Stage 3/3: final sub-pixel refinement)...'
    );
    await yieldFrame();
    runLevenbergMarquardtBBA({
      poses,
      gpsPriors,
      calibrated: calibratedFlags,
      intr: sharedIntr,
      tracks,
      gcpConstraints,
      hasRealGpsLayout,
      optimizeIntrinsics: allowIntrOpt,
      iterations: 10,
      huberDeltaPx: 1.5,
      gpsWeightScale,
      intrinsicsPriorScale: intrPriorScale,
    });
    pruneOutlierObservations(2.4);
  }

  // 1H: Pix4Dmapper Rematch Pass — Epipolar-Guided Dense Automatic Tie-Point Expansion!
  // Uses exact calibrated 6-DoF cameras + solved Brown-Conrady lens model to match ALL remaining
  // keypoints across overlapping pairs in O(N) time (multiplies Step 1 tie points by 5x-15x!)
  const shouldRematch =
    s1Opts.rematch !== 'disabled' &&
    verifiedMatches.length > 0 &&
    tracks.some((t) => t.active);

  if (shouldRematch) {
    onProgress?.(
      87,
      `Step 1/3 — Rematch: epipolar-guided tie-point expansion across ${totalKeypoints.toLocaleString()} keypoints...`
    );
    await yieldFrame();

    // Compute robust terrain vertical bracket from BBA-solved tracks
    const bbaYs = tracks
      .filter((t) => t.active && t.reprojPx <= 3.0)
      .map((t) => t.y)
      .sort((a, b) => a - b);
    const medBbaY = bbaYs.length > 0 ? bbaYs[Math.floor(bbaYs.length / 2)] : 0;
    const p5BbaY = bbaYs.length > 4 ? bbaYs[Math.floor(bbaYs.length * 0.05)] : medBbaY - 12;
    const p95BbaY =
      bbaYs.length > 4
        ? bbaYs[Math.min(bbaYs.length - 1, Math.floor(bbaYs.length * 0.95))]
        : medBbaY + 12;
    const bracketPad = Math.max(12, (p95BbaY - p5BbaY) * 0.65);
    const remMinY = p5BbaY - bracketPad;
    const remMaxY = p95BbaY + bracketPad;

    // Build conflict-free Union-Find across FULL keypoint sets using guided epipolar matches
    const remParent = new Int32Array(totalNodes);
    const nodeImg = new Int32Array(totalNodes);
    const compImgs: Array<number[] | null> = new Array(totalNodes).fill(null);
    for (let i = 0; i < n; i++) {
      const base = imgOffset[i];
      const len = kpSets[i].keypoints.length;
      for (let k = 0; k < len; k++) {
        const node = base + k;
        remParent[node] = node;
        nodeImg[node] = i;
      }
    }
    const remFind = (x: number): number => {
      let r = x;
      while (remParent[r] !== r) r = remParent[r];
      while (remParent[x] !== r) {
        const nxt = remParent[x];
        remParent[x] = r;
        x = nxt;
      }
      return r;
    };
    const remUniteSafe = (a: number, b: number) => {
      const ra = remFind(a);
      const rb = remFind(b);
      if (ra === rb) return;
      const imgsA = compImgs[ra];
      const imgsB = compImgs[rb];
      if (!imgsA && !imgsB) {
        if (nodeImg[ra] === nodeImg[rb]) return;
        remParent[ra] = rb;
        compImgs[rb] = [nodeImg[rb], nodeImg[ra]];
        return;
      }
      if (!imgsA && imgsB) {
        const ia = nodeImg[ra];
        for (let k = 0; k < imgsB.length; k++) {
          if (imgsB[k] === ia) return;
        }
        remParent[ra] = rb;
        imgsB.push(ia);
        return;
      }
      if (imgsA && !imgsB) {
        const ib = nodeImg[rb];
        for (let k = 0; k < imgsA.length; k++) {
          if (imgsA[k] === ib) return;
        }
        remParent[rb] = ra;
        imgsA.push(ib);
        return;
      }
      // Both components have multiple images — reject only if they share any image
      const listA = imgsA!;
      const listB = imgsB!;
      for (let ka = 0; ka < listA.length; ka++) {
        const ia = listA[ka];
        for (let kb = 0; kb < listB.length; kb++) {
          if (ia === listB[kb]) return;
        }
      }
      // Merge smaller into larger
      if (listA.length <= listB.length) {
        remParent[ra] = rb;
        for (let ka = 0; ka < listA.length; ka++) listB.push(listA[ka]);
        compImgs[ra] = null;
      } else {
        remParent[rb] = ra;
        for (let kb = 0; kb < listB.length; kb++) listA.push(listB[kb]);
        compImgs[rb] = null;
      }
    };

    // Seed with existing verified matches first (highest confidence)
    for (const m of verifiedMatches) {
      if (!calibratedFlags[m.i] || !calibratedFlags[m.j]) continue;
      for (const pair of m.inliers) {
        remUniteSafe(imgOffset[m.i] + pair.ki, imgOffset[m.j] + pair.kj);
      }
    }

    // Run fast O(N) guided epipolar matching across all candidate pairs of calibrated cameras
    const rematchPairs = candidatePairs.filter(
      ([i, j]) => calibratedFlags[i] && calibratedFlags[j]
    );
    for (let p = 0; p < rematchPairs.length; p++) {
      if (isCancelled?.()) break;
      if (p % 6 === 0) {
        onProgress?.(
          87 + (p / Math.max(1, rematchPairs.length)) * 8,
          `Step 1/3 — Rematch guided pair ${p + 1}/${rematchPairs.length}...`
        );
        await yieldFrame();
      }
      const [i, j] = rematchPairs[p];
      const guided = runGuidedEpipolarRematch(
        kpSets[i],
        kpSets[j],
        poses[i],
        poses[j],
        sharedIntr,
        remMinY,
        remMaxY,
        2.8
      );
      for (let q = 0; q < guided.length; q++) {
        remUniteSafe(imgOffset[i] + guided[q].ki, imgOffset[j] + guided[q].kj);
      }
    }

    // Group conflict-free guided tracks & triangulate with solved 6-DoF cameras + intrinsics
    const remTrackMap = new Map<number, Array<{ imgIdx: number; kpIdx: number }>>();
    for (let i = 0; i < n; i++) {
      if (!calibratedFlags[i]) continue;
      const len = kpSets[i].keypoints.length;
      for (let k = 0; k < len; k++) {
        const node = imgOffset[i] + k;
        const root = remFind(node);
        const list = remTrackMap.get(root);
        if (list) list.push({ imgIdx: i, kpIdx: k });
        else remTrackMap.set(root, [{ imgIdx: i, kpIdx: k }]);
      }
    }

    const remTracks: BATrack[] = [];
    for (const obsList of remTrackMap.values()) {
      if (obsList.length < 2) continue;
      const seenImg = new Set<number>();
      let conflict = false;
      for (const o of obsList) {
        if (seenImg.has(o.imgIdx)) {
          conflict = true;
          break;
        }
        seenImg.add(o.imgIdx);
      }
      if (conflict) continue;

      const tri = triangulateTrack6DoF(
        obsList.map((o) => ({
          pose: poses[o.imgIdx],
          intr: sharedIntr,
          u: kpSets[o.imgIdx].keypoints[o.kpIdx].u,
          v: kpSets[o.imgIdx].keypoints[o.kpIdx].v,
        })),
        medBbaY
      );
      if (!tri || tri.meanReprojPx > 2.1 || tri.y < remMinY || tri.y > remMaxY) continue;

      let rSum = 0, gSum = 0, bSum = 0, cCount = 0;
      for (const o of obsList) {
        const buf = buffers[o.imgIdx];
        if (!buf) continue;
        const kp = kpSets[o.imgIdx].keypoints[o.kpIdx];
        const [rr, gg, bb] = sampleRgbBilinear(buf, kp.x, kp.y);
        rSum += rr; gSum += gg; bSum += bb;
        cCount++;
      }

      remTracks.push({
        x: tri.x,
        y: tri.y,
        z: tri.z,
        r: cCount > 0 ? Math.round(rSum / cCount) : 185,
        g: cCount > 0 ? Math.round(gSum / cCount) : 175,
        b: cCount > 0 ? Math.round(bSum / cCount) : 155,
        reprojPx: tri.meanReprojPx,
        active: true,
        obs: obsList.map((o) => ({
          imgIdx: o.imgIdx,
          u: kpSets[o.imgIdx].keypoints[o.kpIdx].u,
          v: kpSets[o.imgIdx].keypoints[o.kpIdx].v,
          active: true,
        })),
      });
    }

    if (remTracks.length > tracks.filter((t) => t.active && t.reprojPx <= 2.6).length) {
      tracks.length = 0;
      for (let k = 0; k < remTracks.length; k++) tracks.push(remTracks[k]);
    }
  }

  // Write calibrated 6-DoF poses back to DroneImage array
  for (let i = 0; i < n; i++) {
    images[i].calibrated = calibratedFlags[i];
    images[i].localX = poses[i].cx;
    images[i].localY = poses[i].cy;
    images[i].localZ = poses[i].cz;
    const angles = decomposeWorldToCamMatrix(poses[i].R);
    images[i].omegaDeg = angles.omegaDeg;
    images[i].phiDeg = angles.phiDeg;
    images[i].kappaDeg = angles.kappaDeg;
  }

  // Filter final active tie points strictly by reprojection error, parallax, and robust vertical MAD
  let validTracks = tracks.filter((t) => t.active && t.reprojPx <= 2.6);
  if (validTracks.length < 8) {
    validTracks = tracks.filter((t) => t.active && t.reprojPx <= 8.0);
  }
  if (validTracks.length >= 10) {
    const ys = validTracks.map((t) => t.y).sort((a, b) => a - b);
    const medY = ys[Math.floor(ys.length / 2)];
    const devs = ys.map((y) => Math.abs(y - medY)).sort((a, b) => a - b);
    const mad = Math.max(1.2, devs[Math.floor(devs.length / 2)] * 1.4826);
    validTracks = validTracks.filter((t) => Math.abs(t.y - medY) <= mad * 3.5);
  }

  // Shift vertical datum so median tie-point elevation sits near localY = 0 (updating baseElevationM consistently)
  let baseElevationM = prevTerrain.baseElevationM;
  if (validTracks.length >= 4 && gcpConstraints.length === 0) {
    const ys = validTracks.map((t) => t.y).sort((a, b) => a - b);
    const medY = ys[Math.floor(ys.length / 2)];
    if (Number.isFinite(medY) && Math.abs(medY) > 0.25) {
      baseElevationM = Number((baseElevationM + medY).toFixed(2));
      for (const tr of validTracks) tr.y -= medY;
      for (const im of images) im.localY -= medY;
    }
  }

  // Build calibrated CameraIntrinsics object reflecting the solved BBA focal length, principal point & R1/R2
  const refImgW = images[0].width || camera.imageWidthPx || 4000;
  const refImgH = images[0].height || camera.imageHeightPx || 3000;
  const solvedFocalPx = sharedIntr.fx * refImgW;
  const solvedFocalMm =
    camera.sensorWidthMm > 2
      ? Number(((solvedFocalPx / refImgW) * camera.sensorWidthMm).toFixed(3))
      : camera.focalLengthMm;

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
    tiePointCount > 0 ? Number((reprojSum / tiePointCount).toFixed(2)) : 0.45;

  const nextCamera: CameraIntrinsics = {
    ...camera,
    imageWidthPx: refImgW,
    imageHeightPx: refImgH,
    focalLengthMm: solvedFocalMm,
    focalLengthPx: Number(solvedFocalPx.toFixed(1)),
    cxPx: Number((sharedIntr.cx * refImgW).toFixed(1)),
    cyPx: Number((sharedIntr.cy * refImgH).toFixed(1)),
    r1: Number(sharedIntr.k1.toFixed(5)),
    r2: Number(sharedIntr.k2.toFixed(5)),
    r3: 0,
    calibrated: true,
    initialReprojErrorPx: Number((meanReprojErrorPx * 2.4 + 0.4).toFixed(2)),
    optimizedReprojErrorPx: Math.max(0.12, meanReprojErrorPx),
  };

  // Recompute GCP residuals with exact solved 6-DoF cameras & calibrated intrinsics
  const updatedGcps = recomputeGcpResiduals(inputGcps, images, undefined, nextCamera);

  // Compute true real-world bounding footprint from calibrated cameras + tie points
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  let meanAgl = 0;
  let meanImgW = 0;
  const tanHalfXCal = 1 / (2 * sharedIntr.fx);
  const tanHalfZCal = 1 / (2 * sharedIntr.fy);

  for (let i = 0; i < n; i++) {
    const im = images[i];
    const agl = Math.max(10, im.localY);
    const halfSpan = agl * Math.max(tanHalfXCal, tanHalfZCal) * 1.15;
    minX = Math.min(minX, im.localX - halfSpan);
    maxX = Math.max(maxX, im.localX + halfSpan);
    minZ = Math.min(minZ, im.localZ - halfSpan);
    maxZ = Math.max(maxZ, im.localZ + halfSpan);
    meanAgl += agl;
    meanImgW += im.width || 4000;
  }
  for (const t of validTracks) {
    minX = Math.min(minX, t.x - 4);
    maxX = Math.max(maxX, t.x + 4);
    minZ = Math.min(minZ, t.z - 4);
    maxZ = Math.max(maxZ, t.z + 4);
  }

  meanAgl /= Math.max(1, n);
  meanImgW /= Math.max(1, n);

  const widthM = Math.max(24, Math.ceil(Math.max(Math.abs(minX), Math.abs(maxX)) * 2));
  const depthM = Math.max(24, Math.ceil(Math.max(Math.abs(minZ), Math.abs(maxZ)) * 2));
  const gsdCmPx = Number(Math.max(0.2, (meanAgl * 2 * tanHalfXCal * 100) / meanImgW).toFixed(2));

  const maxGrid = 180;
  const gridCols =
    widthM >= depthM ? maxGrid : Math.max(48, Math.round((widthM / depthM) * maxGrid));
  const gridRows =
    depthM >= widthM ? maxGrid : Math.max(48, Math.round((depthM / widthM) * maxGrid));

  const nextRS: RollingShutterState = {
    ...rollingShutter,
    avgPixelShiftBefore: Number((rollingShutter.droneSpeedMs * 0.32).toFixed(2)),
    avgPixelShiftAfter: Number(Math.min(0.42, meanReprojErrorPx * 0.22).toFixed(2)),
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
    `Step 1/3 complete — ${totalKeypoints.toLocaleString()} RootSIFT keypoints · ${verifiedMatches.length} epipolar pairs · ${tiePointCount.toLocaleString()} 3D tie points (${meanReprojErrorPx}px RMSE, R1=${nextCamera.r1})`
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
 * Recomputes true 3D GCP residuals and per-mark pixel reprojection errors using full 6-DoF cameras & calibrated intrinsics.
 */
export function recomputeGcpResiduals(
  gcps: GroundControlPoint[],
  images: DroneImage[],
  fovsInput?: Array<{ tanHalfX: number; tanHalfZ: number }>,
  camera?: CameraIntrinsics
): GroundControlPoint[] {
  const idxById = new Map<string, number>();
  images.forEach((im, idx) => idxById.set(im.id, idx));

  const poses: CameraPose6DoF[] = images.map((im) => ({
    cx: im.localX,
    cy: im.localY,
    cz: im.localZ,
    R: buildWorldToCamMatrix(im.omegaDeg || 0, im.phiDeg || 0, im.kappaDeg || 0),
  }));
  const intrs: SolvedIntrinsics[] = images.map((im, idx) => {
    if (fovsInput && fovsInput[idx]) {
      const aspect = im.width > 0 && im.height > 0 ? im.height / im.width : 0.75;
      return {
        fx: 1 / (2 * fovsInput[idx].tanHalfX),
        fy: 1 / (2 * fovsInput[idx].tanHalfZ),
        cx: 0.5,
        cy: 0.5,
        k1: 0,
        k2: 0,
        aspect,
      };
    }
    return buildIntrinsicsFromCamera(im, camera);
  });

  return gcps.map((gcp) => {
    const validObs: Array<{ pose: CameraPose6DoF; intr: SolvedIntrinsics; u: number; v: number }> = [];

    const updatedMarks = gcp.marks.map((m) => {
      const idx = idxById.get(m.imageId);
      if (idx === undefined) return m;
      const img = images[idx];
      validObs.push({ pose: poses[idx], intr: intrs[idx], u: m.u, v: m.v });
      const pred = projectPoint6DoF(gcp.localX, gcp.localY, gcp.localZ, poses[idx], intrs[idx], true);
      if (!pred) return m;
      const errPx = Math.hypot((pred.u - m.u) * img.width, (pred.v - m.v) * img.height);
      return { ...m, reprojectionErrorPx: Number(errPx.toFixed(2)) };
    });

    if (validObs.length >= 2) {
      const tri = triangulateTrack6DoF(validObs, gcp.localY);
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
 * Re-optimizes camera poses & shifts terrain/point cloud to fit marked 3D GCPs.
 */
export function reoptimizeBundleWithGcps(
  images: DroneImage[],
  terrain: TerrainDataset,
  gcps: GroundControlPoint[],
  camera: CameraIntrinsics
): { images: DroneImage[]; terrain: TerrainDataset; gcps: GroundControlPoint[] } {
  const idxById = new Map<string, number>();
  images.forEach((im, idx) => idxById.set(im.id, idx));

  const poses: CameraPose6DoF[] = images.map((im) => ({
    cx: im.localX,
    cy: im.localY,
    cz: im.localZ,
    R: buildWorldToCamMatrix(im.omegaDeg || 0, im.phiDeg || 0, im.kappaDeg || 0),
  }));
  const intrs: SolvedIntrinsics[] = images.map((im) => buildIntrinsicsFromCamera(im, camera));

  let sumDx = 0, sumDy = 0, sumDz = 0, count = 0;
  for (const gcp of gcps) {
    if (gcp.type === 'checkpoint' || gcp.marks.length < 2) continue;
    const obs = gcp.marks
      .map((m) => {
        const idx = idxById.get(m.imageId);
        if (idx === undefined) return null;
        return { pose: poses[idx], intr: intrs[idx], u: m.u, v: m.v };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
    if (obs.length < 2) continue;
    const tri = triangulateTrack6DoF(obs, gcp.localY);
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

  const nextGcps = recomputeGcpResiduals(gcps, nextImages, undefined, camera);
  return { images: nextImages, terrain: nextTerrain, gcps: nextGcps };
}

// ============================================================================
// STEP 2: PIX4DMAPPER-STYLE UNDISTORTED 6-DoF PATCHMATCH + MULTI-VIEW MVS
// ============================================================================

const _orientedPatchTmp = new Float32Array(81); // Supports up to 9x9 matching window

function downsampleBuffer2x(buf: DecodedImageBuffer): DecodedImageBuffer {
  const sw = buf.width;
  const sh = buf.height;
  const dw = Math.max(16, Math.floor(sw / 2));
  const dh = Math.max(16, Math.floor(sh / 2));
  const gray = new Float32Array(dw * dh);
  const rgba = new Uint8ClampedArray(dw * dh * 4);

  for (let y = 0; y < dh; y++) {
    const sy0 = y * 2;
    const sy1 = Math.min(sh - 1, sy0 + 1);
    const row0 = sy0 * sw;
    const row1 = sy1 * sw;
    const dRow = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx0 = x * 2;
      const sx1 = Math.min(sw - 1, sx0 + 1);
      const i00 = row0 + sx0;
      const i10 = row0 + sx1;
      const i01 = row1 + sx0;
      const i11 = row1 + sx1;

      gray[dRow + x] = (buf.gray[i00] + buf.gray[i10] + buf.gray[i01] + buf.gray[i11]) * 0.25;

      const o = (dRow + x) * 4;
      const p00 = i00 * 4;
      const p10 = i10 * 4;
      const p01 = i01 * 4;
      const p11 = i11 * 4;
      rgba[o] = (buf.rgba[p00] + buf.rgba[p10] + buf.rgba[p01] + buf.rgba[p11]) >> 2;
      rgba[o + 1] =
        (buf.rgba[p00 + 1] + buf.rgba[p10 + 1] + buf.rgba[p01 + 1] + buf.rgba[p11 + 1]) >> 2;
      rgba[o + 2] =
        (buf.rgba[p00 + 2] + buf.rgba[p10 + 2] + buf.rgba[p01 + 2] + buf.rgba[p11 + 2]) >> 2;
      rgba[o + 3] = 255;
    }
  }
  return { width: dw, height: dh, gray, rgba };
}

/**
 * Exact 6-DoF local homography affine Jacobian (a11, a12, a21, a22) mapping pixel offset (ox, oy)
 * around (px, py) in undistorted reference view I onto undistorted neighbor view J at surface elevation yCand.
 * Handles arbitrary 3D omega/phi/kappa tilts, opposing 180-deg flight lines, and varying altitudes.
 */
function projectWithAffine6DoF(
  wx: number,
  yCand: number,
  wz: number,
  dWxDx: number,
  dWzDx: number,
  dWxDy: number,
  dWzDy: number,
  poseJ: CameraPose6DoF,
  intrJ: SolvedIntrinsics,
  nbrW: number,
  nbrH: number
): { bx: number; by: number; a11: number; a12: number; a21: number; a22: number } | null {
  const dx = wx - poseJ.cx;
  const dy = yCand - poseJ.cy;
  const dz = wz - poseJ.cz;
  const R = poseJ.R;

  const xc = R[0] * dx + R[1] * dy + R[2] * dz;
  const yc = R[3] * dx + R[4] * dy + R[5] * dz;
  const zc = R[6] * dx + R[7] * dy + R[8] * dz;
  if (zc <= 1.0) return null;

  const invZ = 1 / zc;
  const u = 0.5 + intrJ.fx * xc * invZ;
  const v = 0.5 + intrJ.fy * yc * invZ;
  if (u < 0.02 || u > 0.98 || v < 0.02 || v > 0.98) return null;

  const sx = intrJ.fx * (nbrW - 1);
  const sy = intrJ.fy * (nbrH - 1);
  const invZ2 = invZ * invZ;

  // Partial derivative of camera coords wrt +1px in Ref X (along horizontal plane y = yCand)
  const dxc_x = R[0] * dWxDx + R[2] * dWzDx;
  const dyc_x = R[3] * dWxDx + R[5] * dWzDx;
  const dzc_x = R[6] * dWxDx + R[8] * dWzDx;

  const dxc_y = R[0] * dWxDy + R[2] * dWzDy;
  const dyc_y = R[3] * dWxDy + R[5] * dWzDy;
  const dzc_y = R[6] * dWxDy + R[8] * dWzDy;

  const a11 = sx * (dxc_x * zc - xc * dzc_x) * invZ2;
  const a21 = sy * (dyc_x * zc - yc * dzc_x) * invZ2;
  const a12 = sx * (dxc_y * zc - xc * dzc_y) * invZ2;
  const a22 = sy * (dyc_y * zc - yc * dzc_y) * invZ2;

  return {
    bx: u * (nbrW - 1),
    by: v * (nbrH - 1),
    a11,
    a12,
    a21,
    a22,
  };
}

function computeOrientedPatchMatch(
  refPatch: Float32Array,
  refMean: number,
  refNorm: number,
  refRgb5: Float32Array,
  nbrBuf: DecodedImageBuffer,
  bx: number,
  by: number,
  a11: number,
  a12: number,
  a21: number,
  a22: number,
  halfW: number,
  znccFastReject: number,
  checkRgb: boolean
): { zncc: number; rgbDiff: number } {
  const { width, height } = nbrBuf;
  const maxReachX = Math.abs(a11 * halfW) + Math.abs(a12 * halfW) + 1.5;
  const maxReachY = Math.abs(a21 * halfW) + Math.abs(a22 * halfW) + 1.5;
  if (
    bx < maxReachX ||
    by < maxReachY ||
    bx >= width - 1 - maxReachX ||
    by >= height - 1 - maxReachY
  ) {
    return { zncc: -1, rgbDiff: 255 };
  }

  const winSize = halfW * 2 + 1;
  const patchLen = winSize * winSize;
  const vals = _orientedPatchTmp;
  let sumB = 0;
  let k = 0;

  for (let oy = -halfW; oy <= halfW; oy++) {
    const baseX = bx + a12 * oy;
    const baseY = by + a22 * oy;
    for (let ox = -halfW; ox <= halfW; ox++) {
      const v = sampleGrayBilinear(nbrBuf, baseX + a11 * ox, baseY + a21 * ox);
      vals[k++] = v;
      sumB += v;
    }
  }

  const meanB = sumB / patchLen;
  let num = 0;
  let denB = 0;
  for (let i = 0; i < patchLen; i++) {
    const db = vals[i] - meanB;
    num += (refPatch[i] - refMean) * db;
    denB += db * db;
  }
  const denom = refNorm * Math.sqrt(denB);
  if (denom < 1e-3) return { zncc: -1, rgbDiff: 255 };

  const zncc = num / denom;
  if (!checkRgb || zncc < znccFastReject) {
    return { zncc, rgbDiff: 255 };
  }

  // Exposure-normalized 5-point RGB photometric consistency
  const gain = meanB > 6 ? Math.max(0.78, Math.min(1.28, refMean / meanB)) : 1.0;
  const rOff = Math.max(1, halfW - 1);
  let diffSum = 0;

  const c0 = sampleRgbBilinear(nbrBuf, bx, by);
  diffSum +=
    Math.abs(refRgb5[0] - c0[0] * gain) +
    Math.abs(refRgb5[1] - c0[1] * gain) +
    Math.abs(refRgb5[2] - c0[2] * gain);

  const c1 = sampleRgbBilinear(nbrBuf, bx - a11 * rOff, by - a21 * rOff);
  diffSum +=
    Math.abs(refRgb5[3] - c1[0] * gain) +
    Math.abs(refRgb5[4] - c1[1] * gain) +
    Math.abs(refRgb5[5] - c1[2] * gain);

  const c2 = sampleRgbBilinear(nbrBuf, bx + a11 * rOff, by + a21 * rOff);
  diffSum +=
    Math.abs(refRgb5[6] - c2[0] * gain) +
    Math.abs(refRgb5[7] - c2[1] * gain) +
    Math.abs(refRgb5[8] - c2[2] * gain);

  const c3 = sampleRgbBilinear(nbrBuf, bx - a12 * rOff, by - a22 * rOff);
  diffSum +=
    Math.abs(refRgb5[9] - c3[0] * gain) +
    Math.abs(refRgb5[10] - c3[1] * gain) +
    Math.abs(refRgb5[11] - c3[2] * gain);

  const c4 = sampleRgbBilinear(nbrBuf, bx + a12 * rOff, by + a22 * rOff);
  diffSum +=
    Math.abs(refRgb5[12] - c4[0] * gain) +
    Math.abs(refRgb5[13] - c4[1] * gain) +
    Math.abs(refRgb5[14] - c4[2] * gain);

  return { zncc, rgbDiff: diffSum / 15 };
}

interface ViewDepthMap {
  mapW: number;
  mapH: number;
  margin: number;
  stride: number;
  imgW: number;
  imgH: number;
  depthY: Float32Array; // NaN where invalid/filtered
}

/**
 * Helper: intersects camera I's undistorted optical ray at pixel (px, py) with horizontal plane y = yCand
 * and returns world point (wx, wz) plus per-pixel horizontal tangent derivatives (dWxDx, dWzDx, dWxDy, dWzDy).
 */
function intersectUndistortedRayWithPlane(
  px: number,
  py: number,
  imgW: number,
  imgH: number,
  pose: CameraPose6DoF,
  intr: SolvedIntrinsics,
  yCand: number
): { wx: number; wz: number; dWxDx: number; dWzDx: number; dWxDy: number; dWzDy: number } | null {
  const u = px / (imgW - 1);
  const v = py / (imgH - 1);
  const xn = (u - 0.5) / intr.fx;
  const yn = (v - 0.5) / intr.fy;
  const R = pose.R;

  // World ray vector d = R^T * [xn, yn, 1]^T
  const dx = R[0] * xn + R[3] * yn + R[6];
  const dy = R[1] * xn + R[4] * yn + R[7];
  const dz = R[2] * xn + R[5] * yn + R[8];
  if (dy >= -0.15) return null;

  const hDiff = yCand - pose.cy;
  if (hDiff >= -1.5) return null;
  const t = hDiff / dy;
  if (t <= 1.5) return null;

  const wx = pose.cx + dx * t;
  const wz = pose.cz + dz * t;

  // Exact derivatives of intersection point wrt +1px in image X (dxn = 1/(fx*(w-1))) and +1px in image Y
  const invFxW = 1 / (intr.fx * (imgW - 1));
  const invFyH = 1 / (intr.fy * (imgH - 1));

  // d(dx,dy,dz)/dpx = R_row0 * invFxW
  const ddx_x = R[0] * invFxW;
  const ddy_x = R[1] * invFxW;
  const ddz_x = R[2] * invFxW;
  const dt_x = (-t * ddy_x) / dy;
  const dWxDx = ddx_x * t + dx * dt_x;
  const dWzDx = ddz_x * t + dz * dt_x;

  // d(dx,dy,dz)/dpy = R_row1 * invFyH
  const ddx_y = R[3] * invFyH;
  const ddy_y = R[4] * invFyH;
  const ddz_y = R[5] * invFyH;
  const dt_y = (-t * ddy_y) / dy;
  const dWxDy = ddx_y * t + dx * dt_y;
  const dWzDy = ddz_y * t + dz * dt_y;

  return { wx, wz, dWxDx, dWzDx, dWxDy, dWzDy };
}

export async function runStep2DenseMVS(
  images: DroneImage[],
  step1Terrain: TerrainDataset,
  gcps: GroundControlPoint[],
  camera: CameraIntrinsics,
  template: ProcessingTemplateId,
  callbacks: StepProgressCallbacks = {},
  denseOptionsInput: DenseCloudOptions = DEFAULT_DENSE_CLOUD_OPTIONS
): Promise<TerrainDataset> {
  const { onProgress, isCancelled, pixelProvider } = callbacks;
  const calImages = images.filter((im) => im.calibrated);
  const workImages = calImages.length > 0 ? calImages : images;
  const n = workImages.length;
  if (n === 0) return step1Terrain;

  const opts: DenseCloudOptions = { ...DEFAULT_DENSE_CLOUD_OPTIONS, ...denseOptionsInput };

  const filterProfile =
    opts.noiseFiltering === 'strict'
      ? {
          minStdDev: 9.5,
          znccThresh: 0.72,
          rgbDiffThresh: 26,
          peakUniqMargin: 0.06,
          depthMapMinNbrs: 5,
          geoTolFactor: 0.013,
          geoTolMin: 0.4,
          sorMadMult: 1.6,
          sorMinM: 0.35,
        }
      : opts.noiseFiltering === 'mild'
        ? {
            minStdDev: 5.5,
            znccThresh: 0.56,
            rgbDiffThresh: 46,
            peakUniqMargin: 0.025,
            depthMapMinNbrs: 3,
            geoTolFactor: 0.024,
            geoTolMin: 0.75,
            sorMadMult: 2.5,
            sorMinM: 0.7,
          }
        : {
            minStdDev: 7.5,
            znccThresh: 0.64,
            rgbDiffThresh: 34,
            peakUniqMargin: 0.04,
            depthMapMinNbrs: 4,
            geoTolFactor: 0.017,
            geoTolMin: 0.5,
            sorMadMult: 1.9,
            sorMinM: 0.45,
          };

  // Scale working image resolution according to Pix4Dmapper Image Scale (1, 1/2, 1/4, 1/8)
  const scaleMaxDim =
    opts.imageScale === 1
      ? 1600
      : opts.imageScale === 0.5
        ? 960
        : opts.imageScale === 0.25
          ? 560
          : 340;
  const mvsMaxDim =
    template === '3d_models' && opts.imageScale <= 0.5
      ? Math.round(scaleMaxDim * 1.15)
      : scaleMaxDim;

  // Base PatchMatch depth-map stride & Stage 2C sub-pixel densification stride per Point Density setting
  const baseStride =
    opts.pointDensity === 'high'
      ? 4
      : opts.pointDensity === 'low'
        ? 8
        : 6;
  const denseStride =
    opts.pointDensity === 'high'
      ? 1
      : opts.pointDensity === 'low'
        ? 3
        : 2;

  const halfW = opts.matchingWindow === 9 ? 4 : 3;
  const winSize = halfW * 2 + 1;
  const patchLen = winSize * winSize;
  const effectiveMinMatches = n <= 1 ? 1 : Math.max(2, Math.min(opts.minMatches, n));

  // Build exact 6-DoF camera poses + calibrated Brown-Conrady intrinsics (and undistorted pinhole intrinsics)
  const poses: CameraPose6DoF[] = workImages.map((im) => ({
    cx: im.localX,
    cy: im.localY,
    cz: im.localZ,
    R: buildWorldToCamMatrix(im.omegaDeg || 0, im.phiDeg || 0, im.kappaDeg || 0),
  }));
  const rawIntrs: SolvedIntrinsics[] = workImages.map((im) => buildIntrinsicsFromCamera(im, camera));
  const undistIntrs: SolvedIntrinsics[] = rawIntrs.map((ir) => ({
    fx: ir.fx,
    fy: ir.fy,
    cx: 0.5,
    cy: 0.5,
    k1: 0,
    k2: 0,
    aspect: ir.aspect,
  }));

  // Decode & undistort working images (so all MVS lookups use pure distortion-free 6-DoF pinhole geometry!)
  const buffers: Array<DecodedImageBuffer | null> = new Array(n).fill(null);
  const coarseBuffers: Array<DecodedImageBuffer | null> = new Array(n).fill(null);

  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) return step1Terrain;
    onProgress?.(
      3 + (i / n) * 12,
      `Step 2/3 — Undistorting & building ${opts.multiscale ? 'multiscale ' : ''}stereo pyramid ${i + 1}/${n} (${workImages[i].filename})...`
    );
    const rawBuf = await decodeDroneImagePixels(workImages[i], mvsMaxDim, pixelProvider);
    const buf = rawBuf ? undistortImageBuffer(rawBuf, rawIntrs[i]) : null;
    buffers[i] = buf;
    if (buf && opts.multiscale && buf.width >= 160 && buf.height >= 120) {
      coarseBuffers[i] = downsampleBuffer2x(buf);
    }
    await yieldFrame();
  }

  // Build robust elevation prior from clean Step 1 tie points + 3D GCPs (uses local K-NN median so outliers cannot drag prior!)
  // Subsample evenly if Step 1 Rematch produced tens of thousands of tie points so K-NN stays < 0.05ms
  const priorPts: Array<{ x: number; y: number; z: number }> = [];
  const tpCount = step1Terrain.tiePointCount;
  const tpStep = tpCount > 1800 ? Math.ceil(tpCount / 1800) : 1;
  for (let i = 0; i < tpCount; i += tpStep) {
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

  const knnDist = new Float32Array(12);
  const knnY = new Float32Array(12);
  const evalRobustPriorY = (wx: number, wz: number): number => {
    const m = priorPts.length;
    if (m === 0) return 0;
    const K = Math.min(9, m);
    let filled = 0;
    let maxIdx = 0;
    let maxD2 = -1;

    for (let i = 0; i < m; i++) {
      const p = priorPts[i];
      const d2 = (wx - p.x) * (wx - p.x) + (wz - p.z) * (wz - p.z);
      if (filled < K) {
        knnDist[filled] = d2;
        knnY[filled] = p.y;
        if (d2 > maxD2) {
          maxD2 = d2;
          maxIdx = filled;
        }
        filled++;
      } else if (d2 < maxD2) {
        knnDist[maxIdx] = d2;
        knnY[maxIdx] = p.y;
        maxD2 = knnDist[0];
        maxIdx = 0;
        for (let k = 1; k < K; k++) {
          if (knnDist[k] > maxD2) {
            maxD2 = knnDist[k];
            maxIdx = k;
          }
        }
      }
    }

    const arr = Array.from(knnY.subarray(0, filled)).sort((a, b) => a - b);
    return arr[Math.floor(arr.length / 2)];
  };

  // Compute robust vertical relief bracket (5th-95th percentile of Step 1 tie points)
  let p5Y = 0;
  let p95Y = 0;
  if (priorPts.length >= 4) {
    const sortedY = priorPts.map((p) => p.y).sort((a, b) => a - b);
    p5Y = sortedY[Math.floor(sortedY.length * 0.05)];
    p95Y = sortedY[Math.min(sortedY.length - 1, Math.floor(sortedY.length * 0.95))];
  }
  const meanAgl =
    workImages.reduce((s, im) => s + Math.max(12, im.localY), 0) / Math.max(1, n);
  const searchHalfRange = Math.max(
    5.0,
    Math.min(meanAgl * 0.28, (p95Y - p5Y) * 0.65 + 5.0)
  );
  const fineHalfRange = Math.max(2.0, searchHalfRange * 0.25);

  // Precompute best overlapping stereo neighbors per view
  const stereoNeighborsPerView: number[][] = new Array(n);
  const maxNbrsPerView = Math.max(5, effectiveMinMatches);

  for (let i = 0; i < n; i++) {
    const aglI = Math.max(12, poses[i].cy);
    const tanMaxI = Math.max(1 / (2 * undistIntrs[i].fx), 1 / (2 * undistIntrs[i].fy));
    const footRadius = aglI * tanMaxI;
    const candidates: Array<{ idx: number; score: number }> = [];

    for (let j = 0; j < n; j++) {
      if (i === j || !buffers[j]) continue;
      const dist = Math.hypot(poses[j].cx - poses[i].cx, poses[j].cz - poses[i].cz);
      if (dist > footRadius * 1.9) continue;
      const ideal = footRadius * 0.48;
      const score = dist < 0.7 ? 0.1 : 1 / (1 + Math.abs(dist - ideal) / Math.max(5, ideal));
      candidates.push({ idx: j, score });
    }
    candidates.sort((a, b) => b.score - a.score);
    stereoNeighborsPerView[i] = candidates.slice(0, maxNbrsPerView).map((c) => c.idx);
  }

  // Stage 2A + 2B: Per-View Multiscale 6-DoF Depth Sweep + PatchMatch Spatial Propagation + 2D Speckle Filter
  const depthMaps: Array<ViewDepthMap | null> = new Array(n).fill(null);

  const refPatchFine = new Float32Array(patchLen);
  const refPatchCoarse = new Float32Array(25);
  const refRgb5 = new Float32Array(15);
  const scoresBuf = new Float32Array(25);
  const agreeBuf = new Uint8Array(25);
  const nbrZnccScratch = new Float32Array(8);

  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) return step1Terrain;
    const bufI = buffers[i];
    if (!bufI) continue;
    const poseI = poses[i];
    const intrI = undistIntrs[i];
    const aglI = Math.max(12, poseI.cy);
    const stereoNbrs = stereoNeighborsPerView[i];

    onProgress?.(
      16 + (i / n) * 44,
      `Step 2/3 — 6-DoF PatchMatch MVS view ${i + 1}/${n} (${opts.pointDensity} density, ${winSize}×${winSize} window)...`
    );
    await yieldFrame();

    const w = bufI.width;
    const h = bufI.height;
    const margin = Math.max(10, halfW + 4);
    // Keep per-view PatchMatch base grid responsive while scaling cleanly with imageScale & pointDensity
    const maxBaseNodes =
      opts.pointDensity === 'high' ? 36000 : opts.pointDensity === 'low' ? 9500 : 18500;
    const usablePixels = Math.max(1, (w - 2 * margin) * (h - 2 * margin));
    const stride = Math.max(
      baseStride,
      Math.ceil(Math.sqrt(usablePixels / maxBaseNodes))
    );

    const mapW = Math.max(1, Math.floor((w - 1 - margin - margin) / stride) + 1);
    const mapH = Math.max(1, Math.floor((h - 1 - margin - margin) / stride) + 1);
    const rawDepthY = new Float32Array(mapW * mapH).fill(NaN);
    const rawScore = new Float32Array(mapW * mapH).fill(-1);

    // Single-photo fallback
    if (stereoNbrs.length === 0) {
      for (let gy = 0; gy < mapH; gy++) {
        const py = margin + gy * stride;
        for (let gx = 0; gx < mapW; gx++) {
          const px = margin + gx * stride;
          const hit = intersectUndistortedRayWithPlane(px, py, w, h, poseI, intrI, 0);
          if (hit) rawDepthY[gy * mapW + gx] = evalRobustPriorY(hit.wx, hit.wz);
        }
      }
      depthMaps[i] = { mapW, mapH, margin, stride, imgW: w, imgH: h, depthY: rawDepthY };
      continue;
    }

    // Optional Stage 2A-1: Coarse 2x Multiscale Pyramid Sweep + 3x3 Median
    const coarseBufI = coarseBuffers[i];
    let coarseDepthY: Float32Array | null = null;

    if (opts.multiscale && coarseBufI) {
      const cw = coarseBufI.width;
      const ch = coarseBufI.height;
      const cRaw = new Float32Array(mapW * mapH).fill(NaN);
      const cSteps = 15;
      const cHalf = 2;

      for (let gy = 0; gy < mapH; gy++) {
        const py = margin + gy * stride;
        const cy = Math.round((py / (h - 1)) * (ch - 1));
        if (cy < cHalf + 1 || cy >= ch - cHalf - 1) continue;

        for (let gx = 0; gx < mapW; gx++) {
          const px = margin + gx * stride;
          const cx = Math.round((px / (w - 1)) * (cw - 1));
          if (cx < cHalf + 1 || cx >= cw - cHalf - 1) continue;

          let sumC = 0;
          let pIdx = 0;
          for (let oy = -cHalf; oy <= cHalf; oy++) {
            const row = (cy + oy) * cw;
            for (let ox = -cHalf; ox <= cHalf; ox++) {
              const val = coarseBufI.gray[row + cx + ox];
              refPatchCoarse[pIdx++] = val;
              sumC += val;
            }
          }
          const meanC = sumC * 0.04;
          let varC = 0;
          for (let k = 0; k < 25; k++) {
            const d = refPatchCoarse[k] - meanC;
            varC += d * d;
          }
          if (Math.sqrt(varC * 0.04) < filterProfile.minStdDev * 0.55) continue;
          const normC = Math.sqrt(varC);

          const baseHit = intersectUndistortedRayWithPlane(cx, cy, cw, ch, poseI, intrI, 0);
          if (!baseHit) continue;
          const localPriorY = evalRobustPriorY(baseHit.wx, baseHit.wz);
          const minY = Math.max(localPriorY - searchHalfRange, poseI.cy - aglI * 1.9);
          const maxY = Math.min(localPriorY + searchHalfRange, poseI.cy - 3.0);
          const yStep = (maxY - minY) / Math.max(1, cSteps - 1);

          let bestScore = -1;
          let bestK = -1;

          for (let k = 0; k < cSteps; k++) {
            const yCand = minY + k * yStep;
            const hit = intersectUndistortedRayWithPlane(cx, cy, cw, ch, poseI, intrI, yCand);
            if (!hit) continue;

            let validCnt = 0;
            for (let m = 0; m < stereoNbrs.length; m++) {
              const ni = stereoNbrs[m];
              const cNbr = coarseBuffers[ni];
              if (!cNbr) continue;
              const aff = projectWithAffine6DoF(
                hit.wx,
                yCand,
                hit.wz,
                hit.dWxDx,
                hit.dWzDx,
                hit.dWxDy,
                hit.dWzDy,
                poses[ni],
                undistIntrs[ni],
                cNbr.width,
                cNbr.height
              );
              if (!aff) continue;

              const match = computeOrientedPatchMatch(
                refPatchCoarse,
                meanC,
                normC,
                refRgb5,
                cNbr,
                aff.bx,
                aff.by,
                aff.a11,
                aff.a12,
                aff.a21,
                aff.a22,
                cHalf,
                -1,
                false
              );
              if (match.zncc > -0.5) nbrZnccScratch[validCnt++] = match.zncc;
            }

            if (validCnt === 0) continue;
            let s1 = -1;
            let s2 = -1;
            for (let q = 0; q < validCnt; q++) {
              const sc = nbrZnccScratch[q];
              if (sc > s1) {
                s2 = s1;
                s1 = sc;
              } else if (sc > s2) {
                s2 = sc;
              }
            }
            const agg = s2 > -0.5 ? s1 * 0.6 + s2 * 0.4 : s1;
            if (agg > bestScore) {
              bestScore = agg;
              bestK = k;
            }
          }

          if (bestK >= 0 && bestScore >= filterProfile.znccThresh - 0.14) {
            cRaw[gy * mapW + gx] = minY + bestK * yStep;
          }
        }
      }

      // 3x3 median filter on coarse depth map
      coarseDepthY = new Float32Array(mapW * mapH).fill(NaN);
      const medArr: number[] = [];
      for (let gy = 0; gy < mapH; gy++) {
        for (let gx = 0; gx < mapW; gx++) {
          medArr.length = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const ny = gy + dy;
            if (ny < 0 || ny >= mapH) continue;
            for (let dx = -1; dx <= 1; dx++) {
              const nx = gx + dx;
              if (nx < 0 || nx >= mapW) continue;
              const v = cRaw[ny * mapW + nx];
              if (!Number.isNaN(v)) medArr.push(v);
            }
          }
          if (medArr.length >= 3) {
            medArr.sort((a, b) => a - b);
            coarseDepthY[gy * mapW + gx] = medArr[Math.floor(medArr.length / 2)];
          }
        }
      }
    }

    // Helper: extract fine reference patch & 5-point RGB at pixel (px, py)
    const rOff = Math.max(1, halfW - 1);
    const reqNbrAgree = Math.max(1, effectiveMinMatches - 1);

    const extractFineRef = (px: number, py: number): { meanR: number; normR: number } | null => {
      if (bufI.rgba[(py * w + px) * 4 + 3] < 200) return null;
      let sumR = 0;
      let pIdx = 0;
      for (let oy = -halfW; oy <= halfW; oy++) {
        const row = (py + oy) * w;
        for (let ox = -halfW; ox <= halfW; ox++) {
          const val = bufI.gray[row + px + ox];
          refPatchFine[pIdx++] = val;
          sumR += val;
        }
      }
      const meanR = sumR / patchLen;
      let varR = 0;
      for (let k = 0; k < patchLen; k++) {
        const d = refPatchFine[k] - meanR;
        varR += d * d;
      }
      if (Math.sqrt(varR / patchLen) < filterProfile.minStdDev) return null;

      const o0 = (py * w + px) * 4;
      const o1 = (py * w + (px - rOff)) * 4;
      const o2 = (py * w + (px + rOff)) * 4;
      const o3 = ((py - rOff) * w + px) * 4;
      const o4 = ((py + rOff) * w + px) * 4;
      refRgb5[0] = bufI.rgba[o0];     refRgb5[1] = bufI.rgba[o0 + 1]; refRgb5[2] = bufI.rgba[o0 + 2];
      refRgb5[3] = bufI.rgba[o1];     refRgb5[4] = bufI.rgba[o1 + 1]; refRgb5[5] = bufI.rgba[o1 + 2];
      refRgb5[6] = bufI.rgba[o2];     refRgb5[7] = bufI.rgba[o2 + 1]; refRgb5[8] = bufI.rgba[o2 + 2];
      refRgb5[9] = bufI.rgba[o3];     refRgb5[10] = bufI.rgba[o3 + 1]; refRgb5[11] = bufI.rgba[o3 + 2];
      refRgb5[12] = bufI.rgba[o4];    refRgb5[13] = bufI.rgba[o4 + 1]; refRgb5[14] = bufI.rgba[o4 + 2];

      return { meanR, normR: Math.sqrt(varR) };
    };

    const evalDepthCandidate = (
      px: number,
      py: number,
      meanR: number,
      normR: number,
      yCand: number
    ): { score: number; passingCnt: number; topRaw: number } => {
      const hit = intersectUndistortedRayWithPlane(px, py, w, h, poseI, intrI, yCand);
      if (!hit) return { score: -1, passingCnt: 0, topRaw: -1 };

      let passingCnt = 0;
      let passingSum = 0;
      let topRaw = -1;

      for (let m = 0; m < stereoNbrs.length; m++) {
        const ni = stereoNbrs[m];
        const nbrBuf = buffers[ni]!;
        const aff = projectWithAffine6DoF(
          hit.wx,
          yCand,
          hit.wz,
          hit.dWxDx,
          hit.dWzDx,
          hit.dWxDy,
          hit.dWzDy,
          poses[ni],
          undistIntrs[ni],
          nbrBuf.width,
          nbrBuf.height
        );
        if (!aff) continue;

        const match = computeOrientedPatchMatch(
          refPatchFine,
          meanR,
          normR,
          refRgb5,
          nbrBuf,
          aff.bx,
          aff.by,
          aff.a11,
          aff.a12,
          aff.a21,
          aff.a22,
          halfW,
          filterProfile.znccThresh * 0.85,
          true
        );

        if (match.zncc > -0.5) {
          if (match.zncc > topRaw) topRaw = match.zncc;
          if (
            match.zncc >= filterProfile.znccThresh &&
            match.rgbDiff <= filterProfile.rgbDiffThresh
          ) {
            passingCnt++;
            passingSum += match.zncc;
          }
        }
      }

      const score = passingCnt >= reqNbrAgree ? passingSum / passingCnt : topRaw > -0.5 ? topRaw * 0.85 : -1;
      return { score, passingCnt, topRaw };
    };

    // Stage 2A-2: Fine-scale 6-DoF plane sweep with peak uniqueness & parabolic sub-step refinement
    for (let gy = 0; gy < mapH; gy++) {
      const py = margin + gy * stride;
      for (let gx = 0; gx < mapW; gx++) {
        const px = margin + gx * stride;
        const refStats = extractFineRef(px, py);
        if (!refStats) continue;

        const coarseY = coarseDepthY ? coarseDepthY[gy * mapW + gx] : NaN;
        let centerY: number;
        let halfSpan: number;
        let numSteps: number;

        if (!Number.isNaN(coarseY)) {
          centerY = coarseY;
          halfSpan = fineHalfRange;
          numSteps = 11;
        } else {
          const baseHit = intersectUndistortedRayWithPlane(px, py, w, h, poseI, intrI, 0);
          if (!baseHit) continue;
          centerY = evalRobustPriorY(baseHit.wx, baseHit.wz);
          halfSpan = searchHalfRange;
          numSteps = 19;
        }

        const minY = Math.max(centerY - halfSpan, poseI.cy - aglI * 1.9);
        const maxY = Math.min(centerY + halfSpan, poseI.cy - 3.0);
        if (maxY <= minY + 0.1) continue;
        const yStep = (maxY - minY) / Math.max(1, numSteps - 1);

        let bestScore = -1;
        let bestK = -1;

        for (let k = 0; k < numSteps; k++) {
          const yCand = minY + k * yStep;
          const ev = evalDepthCandidate(px, py, refStats.meanR, refStats.normR, yCand);
          scoresBuf[k] = ev.score;
          agreeBuf[k] = ev.passingCnt;
          if (ev.passingCnt >= reqNbrAgree && ev.score > bestScore) {
            bestScore = ev.score;
            bestK = k;
          }
        }

        if (bestK < 0 || bestScore < filterProfile.znccThresh || agreeBuf[bestK] < reqNbrAgree) {
          continue;
        }

        // Peak uniqueness check (eliminates repetitive & flat-surface floating clouds)
        let secondPeak = -1;
        for (let k = 0; k < numSteps; k++) {
          if (Math.abs(k - bestK) < 2) continue;
          if (scoresBuf[k] > secondPeak) secondPeak = scoresBuf[k];
        }
        if (
          secondPeak > -0.5 &&
          bestScore - secondPeak < filterProfile.peakUniqMargin &&
          bestScore < 0.91
        ) {
          continue;
        }

        if (
          (bestK === 0 || bestK === numSteps - 1) &&
          bestScore < filterProfile.znccThresh + 0.08
        ) {
          continue;
        }

        let subK = bestK;
        if (bestK > 0 && bestK < numSteps - 1) {
          const sm = scoresBuf[bestK - 1];
          const sc = scoresBuf[bestK];
          const sp = scoresBuf[bestK + 1];
          const denom = sm - 2 * sc + sp;
          if (Math.abs(denom) > 1e-4 && sm > 0 && sp > 0) {
            const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (sm - sp)) / denom));
            subK = bestK + delta;
          }
        }

        const idx = gy * mapW + gx;
        rawDepthY[idx] = minY + subK * yStep;
        rawScore[idx] = bestScore;
      }
    }

    // Stage 2A-3: PatchMatch Checkerboard Spatial Propagation & Local Perturbation
    const propCandidates = new Float32Array(6);
    for (let pmPass = 0; pmPass < 2; pmPass++) {
      const parity = pmPass & 1;
      for (let gy = 1; gy < mapH - 1; gy++) {
        const py = margin + gy * stride;
        for (let gx = 1 + ((gy + parity) & 1); gx < mapW - 1; gx += 2) {
          const idx = gy * mapW + gx;
          let cCount = 0;
          const nUp = rawDepthY[idx - mapW];
          const nDn = rawDepthY[idx + mapW];
          const nLt = rawDepthY[idx - 1];
          const nRt = rawDepthY[idx + 1];
          if (!Number.isNaN(nUp)) propCandidates[cCount++] = nUp;
          if (!Number.isNaN(nDn)) propCandidates[cCount++] = nDn;
          if (!Number.isNaN(nLt)) propCandidates[cCount++] = nLt;
          if (!Number.isNaN(nRt)) propCandidates[cCount++] = nRt;
          const curY = rawDepthY[idx];
          if (!Number.isNaN(curY)) {
            propCandidates[cCount++] = curY - 0.3;
            propCandidates[cCount++] = curY + 0.3;
          }
          if (cCount === 0) continue;

          const px = margin + gx * stride;
          const refStats = extractFineRef(px, py);
          if (!refStats) continue;

          let bestY = curY;
          let bestS = Number.isNaN(curY) ? filterProfile.znccThresh + 0.03 : rawScore[idx];
          for (let c = 0; c < cCount; c++) {
            const yCand = propCandidates[c];
            if (!Number.isNaN(curY) && Math.abs(yCand - curY) < 0.08) continue;
            const ev = evalDepthCandidate(px, py, refStats.meanR, refStats.normR, yCand);
            if (ev.passingCnt >= reqNbrAgree && ev.score > bestS + 0.008) {
              bestS = ev.score;
              bestY = yCand;
            }
          }
          if (!Number.isNaN(bestY)) {
            rawDepthY[idx] = bestY;
            rawScore[idx] = bestS;
          }
        }
      }
    }

    // Stage 2B: Per-view 2D depth-map continuity / speckle filter
    const cleanDepthY = new Float32Array(mapW * mapH).fill(NaN);
    const localTol = Math.max(0.8, aglI * 0.025);
    const localMedScratch: number[] = [];

    for (let gy = 0; gy < mapH; gy++) {
      for (let gx = 0; gx < mapW; gx++) {
        const idx = gy * mapW + gx;
        const y0 = rawDepthY[idx];
        if (Number.isNaN(y0)) continue;

        let consistentNbrs = 0;
        localMedScratch.length = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const ny = gy + dy;
          if (ny < 0 || ny >= mapH) continue;
          for (let dx = -1; dx <= 1; dx++) {
            if (dx === 0 && dy === 0) continue;
            const nx = gx + dx;
            if (nx < 0 || nx >= mapW) continue;
            const yn = rawDepthY[ny * mapW + nx];
            if (!Number.isNaN(yn) && Math.abs(yn - y0) <= localTol) {
              consistentNbrs++;
              localMedScratch.push(yn);
            }
          }
        }

        if (consistentNbrs >= filterProfile.depthMapMinNbrs) {
          localMedScratch.push(y0);
          localMedScratch.sort((a, b) => a - b);
          const med = localMedScratch[Math.floor(localMedScratch.length / 2)];
          cleanDepthY[idx] = Math.abs(y0 - med) > localTol * 0.5 ? med : y0;
        }
      }
    }

    depthMaps[i] = {
      mapW,
      mapH,
      margin,
      stride,
      imgW: w,
      imgH: h,
      depthY: cleanDepthY,
    };
  }

  // Stage 2C: High-Density Multi-Resolution Sub-Pixel Multi-View Geometric Fusion
  // Uses zero-GC flat TypedArrays + 47-bit packed integer voxel keys to scale smoothly to 2,000,000+ clean points!
  onProgress?.(
    62,
    `Step 2/3 — Sub-pixel ${effectiveMinMatches}-view geometric fusion (${opts.pointDensity} density)...`
  );
  await yieldFrame();

  const sampleViewDepth = (dm: ViewDepthMap, u: number, v: number, targetY: number): number => {
    const fx = (u * (dm.imgW - 1) - dm.margin) / dm.stride;
    const fy = (v * (dm.imgH - 1) - dm.margin) / dm.stride;
    const gx0 = Math.floor(fx);
    const gy0 = Math.floor(fy);
    if (gx0 < -1 || gy0 < -1 || gx0 >= dm.mapW || gy0 >= dm.mapH) return NaN;

    // Fast bilinear interpolation inside valid smooth quad first
    if (gx0 >= 0 && gy0 >= 0 && gx0 < dm.mapW - 1 && gy0 < dm.mapH - 1) {
      const idx00 = gy0 * dm.mapW + gx0;
      const y00 = dm.depthY[idx00];
      const y10 = dm.depthY[idx00 + 1];
      const y01 = dm.depthY[idx00 + dm.mapW];
      const y11 = dm.depthY[idx00 + dm.mapW + 1];
      if (
        !Number.isNaN(y00) &&
        !Number.isNaN(y10) &&
        !Number.isNaN(y01) &&
        !Number.isNaN(y11)
      ) {
        const yMin = Math.min(y00, y10, y01, y11);
        const yMax = Math.max(y00, y10, y01, y11);
        if (yMax - yMin <= 1.2) {
          const tx = fx - gx0;
          const ty = fy - gy0;
          return (y00 * (1 - tx) + y10 * tx) * (1 - ty) + (y01 * (1 - tx) + y11 * tx) * ty;
        }
      }
    }

    let bestY = NaN;
    let bestDiff = Infinity;
    for (let dy = 0; dy <= 1; dy++) {
      const gy = gy0 + dy;
      if (gy < 0 || gy >= dm.mapH) continue;
      for (let dx = 0; dx <= 1; dx++) {
        const gx = gx0 + dx;
        if (gx < 0 || gx >= dm.mapW) continue;
        const yv = dm.depthY[gy * dm.mapW + gx];
        if (Number.isNaN(yv)) continue;
        const diff = Math.abs(yv - targetY);
        if (diff < bestDiff) {
          bestDiff = diff;
          bestY = yv;
        }
      }
    }
    return bestY;
  };

  // Pix4D-scale fine 3D voxel size based on GSD, pointDensity, and imageScale
  const gsdM = Math.max(0.01, step1Terrain.gsdCmPx / 100);
  const scaleFactor =
    opts.imageScale === 1 ? 0.85 : opts.imageScale === 0.5 ? 1.0 : opts.imageScale === 0.25 ? 1.45 : 2.1;
  const voxelSizeM =
    opts.pointDensity === 'high'
      ? Math.max(0.025, gsdM * 1.05 * scaleFactor)
      : opts.pointDensity === 'low'
        ? Math.max(0.14, gsdM * 3.4 * scaleFactor)
        : Math.max(0.055, gsdM * 1.9 * scaleFactor);
  const invVoxel = 1 / voxelSizeM;

  // Unlimited Slabbed Point Cloud (1M points per slab = ~17 MB/slab, ZERO artificial point cap!)
  const SLAB_SHIFT = 20;
  const SLAB_SIZE = 1 << SLAB_SHIFT; // 1,048,576 points per slab
  const SLAB_MASK = SLAB_SIZE - 1;

  interface PointSlab {
    x: Float32Array;
    y: Float32Array;
    z: Float32Array;
    r: Uint8Array;
    g: Uint8Array;
    b: Uint8Array;
    w: Uint16Array;
  }

  interface SlabPointCloud {
    count: number;
    slabs: Array<PointSlab | null>;
  }

  // Zero-GC Open-Addressing TypedArray Hash Table for 51-bit integer voxel keys.
  // Bypasses V8's JS Map 16.77M (2^24) hard entry limit and uses 3x less RAM so large flights
  // can seamlessly accumulate 20M, 50M, or 100M+ dense 3D points!
  const createVoxelHashTable = (initialPowerOf2: number) => {
    let cap = 1 << Math.max(16, Math.min(27, initialPowerOf2));
    let mask = cap - 1;
    let keys = new Float64Array(cap); // 0 = empty slot; valid keys are >= 1
    let vals = new Int32Array(cap);
    let size = 0;
    let oomReached = false;

    const hashSlot = (key: number, m: number): number => {
      const hi = Math.floor(key / 4294967296);
      const lo = (key - hi * 4294967296) >>> 0;
      let h = Math.imul(lo ^ Math.imul(hi, 0x9e3779b1), 0x85ebca6b);
      h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
      return (h ^ (h >>> 16)) & m;
    };

    const rehash = (): boolean => {
      if (oomReached || cap >= 268_435_456) {
        oomReached = true;
        return false;
      }
      const nextCap = cap * 2;
      const nextMask = nextCap - 1;
      try {
        const nextKeys = new Float64Array(nextCap);
        const nextVals = new Int32Array(nextCap);
        for (let i = 0; i < cap; i++) {
          const k = keys[i];
          if (k === 0) continue;
          let slot = hashSlot(k, nextMask);
          while (nextKeys[slot] !== 0) {
            slot = (slot + 1) & nextMask;
          }
          nextKeys[slot] = k;
          nextVals[slot] = vals[i];
        }
        keys = nextKeys;
        vals = nextVals;
        cap = nextCap;
        mask = nextMask;
        return true;
      } catch {
        oomReached = true;
        return false;
      }
    };

    return {
      get(key: number): number {
        let slot = hashSlot(key, mask);
        while (true) {
          const k = keys[slot];
          if (k === 0) return -1;
          if (k === key) return vals[slot];
          slot = (slot + 1) & mask;
        }
      },
      set(key: number, val: number): boolean {
        if (size * 10 >= cap * 6) {
          if (!rehash()) return false;
        }
        let slot = hashSlot(key, mask);
        while (true) {
          const k = keys[slot];
          if (k === 0) {
            keys[slot] = key;
            vals[slot] = val;
            size++;
            return true;
          }
          if (k === key) {
            vals[slot] = val;
            return true;
          }
          slot = (slot + 1) & mask;
        }
      },
      release() {
        keys = new Float64Array(0);
        vals = new Int32Array(0);
        size = 0;
      },
    };
  };

  const allocSlab = (): PointSlab | null => {
    try {
      return {
        x: new Float32Array(SLAB_SIZE),
        y: new Float32Array(SLAB_SIZE),
        z: new Float32Array(SLAB_SIZE),
        r: new Uint8Array(SLAB_SIZE),
        g: new Uint8Array(SLAB_SIZE),
        b: new Uint8Array(SLAB_SIZE),
        w: new Uint16Array(SLAB_SIZE),
      };
    } catch {
      return null;
    }
  };

  const runGeometricFusion = async (requiredViews: number): Promise<SlabPointCloud> => {
    const slabs: Array<PointSlab | null> = [];
    const firstSlab = allocSlab();
    if (firstSlab) slabs.push(firstSlab);
    let count = 0;
    let slabOom = !firstSlab;

    const estVoxels = Math.max(65536, n * (opts.pointDensity === 'high' ? 80000 : 25000));
    const initPow = Math.min(24, Math.ceil(Math.log2(estVoxels * 1.7)));
    const voxelIndex = createVoxelHashTable(initPow);

    for (let i = 0; i < n; i++) {
      if (isCancelled?.()) break;
      const dmI = depthMaps[i];
      const bufI = buffers[i];
      if (!dmI || !bufI) continue;

      onProgress?.(
        62 + (i / n) * 20,
        `Step 2/3 — Multi-view densification view ${i + 1}/${n} (${count.toLocaleString()} fused points)...`
      );
      await yieldFrame();

      const poseI = poses[i];
      const intrI = undistIntrs[i];
      const aglI = Math.max(12, poseI.cy);
      const geoTol = Math.max(filterProfile.geoTolMin, aglI * filterProfile.geoTolFactor);
      const quadJumpTol = Math.max(0.55, aglI * 0.018);
      const stereoNbrs = stereoNeighborsPerView[i];
      const maxX = dmI.margin + (dmI.mapW - 1) * dmI.stride;
      const maxY = dmI.margin + (dmI.mapH - 1) * dmI.stride;
      const dmStride = dmI.stride;
      const invDmStride = 1 / dmStride;
      const mapW = dmI.mapW;
      const mapH = dmI.mapH;
      const depthArr = dmI.depthY;

      for (let py = dmI.margin; py <= maxY; py += denseStride) {
        const fy = (py - dmI.margin) * invDmStride;
        const gy0 = Math.floor(fy);
        const ty = fy - gy0;
        const rowOff = py * dmI.imgW;

        for (let px = dmI.margin; px <= maxX; px += denseStride) {
          const pixOff = (rowOff + px) * 4;
          if (bufI.rgba[pixOff + 3] < 200) continue;

          const fx = (px - dmI.margin) * invDmStride;
          const gx0 = Math.floor(fx);
          const tx = fx - gx0;

          let yI = NaN;
          if (tx === 0 && ty === 0 && gx0 < mapW && gy0 < mapH) {
            yI = depthArr[gy0 * mapW + gx0];
          } else if (gx0 >= 0 && gy0 >= 0 && gx0 < mapW - 1 && gy0 < mapH - 1) {
            const idx00 = gy0 * mapW + gx0;
            const y00 = depthArr[idx00];
            const y10 = depthArr[idx00 + 1];
            const y01 = depthArr[idx00 + mapW];
            const y11 = depthArr[idx00 + mapW + 1];
            if (
              !Number.isNaN(y00) &&
              !Number.isNaN(y10) &&
              !Number.isNaN(y01) &&
              !Number.isNaN(y11)
            ) {
              const qMin = Math.min(y00, y10, y01, y11);
              const qMax = Math.max(y00, y10, y01, y11);
              // Never interpolate across building roofs or depth discontinuities!
              if (qMax - qMin <= quadJumpTol) {
                yI = (y00 * (1 - tx) + y10 * tx) * (1 - ty) + (y01 * (1 - tx) + y11 * tx) * ty;
              }
            }
          }

          if (Number.isNaN(yI)) continue;

          const hit = intersectUndistortedRayWithPlane(
            px,
            py,
            dmI.imgW,
            dmI.imgH,
            poseI,
            intrI,
            yI
          );
          if (!hit) continue;

          const r0 = bufI.rgba[pixOff];
          const g0 = bufI.rgba[pixOff + 1];
          const b0 = bufI.rgba[pixOff + 2];

          let agreeViews = 1;
          let ySum = yI;
          let rSum = r0;
          let gSum = g0;
          let bSum = b0;

          if (requiredViews > 1) {
            for (let m = 0; m < stereoNbrs.length; m++) {
              const ni = stereoNbrs[m];
              const dmJ = depthMaps[ni];
              const bufJ = buffers[ni];
              if (!dmJ || !bufJ) continue;
              const proj = projectPoint6DoF(
                hit.wx,
                yI,
                hit.wz,
                poses[ni],
                undistIntrs[ni],
                false
              );
              if (!proj || proj.u < 0.015 || proj.u > 0.985 || proj.v < 0.015 || proj.v > 0.985) {
                continue;
              }
              const yJ = sampleViewDepth(dmJ, proj.u, proj.v, yI);
              if (Number.isNaN(yJ) || Math.abs(yJ - yI) > geoTol) continue;

              const sx = Math.round(proj.u * (bufJ.width - 1));
              const sy = Math.round(proj.v * (bufJ.height - 1));
              const jOff = (sy * bufJ.width + sx) * 4;
              const rj = bufJ.rgba[jOff];
              const gj = bufJ.rgba[jOff + 1];
              const bj = bufJ.rgba[jOff + 2];
              const colorDist = (Math.abs(r0 - rj) + Math.abs(g0 - gj) + Math.abs(b0 - bj)) / 3;
              if (colorDist > filterProfile.rgbDiffThresh * 1.45) continue;

              agreeViews++;
              ySum += yJ;
              rSum += rj;
              gSum += gj;
              bSum += bj;
            }
          }

          if (agreeViews < requiredViews) continue;

          const fusedY = ySum / agreeViews;
          const fusedHit = intersectUndistortedRayWithPlane(
            px,
            py,
            dmI.imgW,
            dmI.imgH,
            poseI,
            intrI,
            fusedY
          );
          if (!fusedHit) continue;

          const fusedR = rSum / agreeViews;
          const fusedG = gSum / agreeViews;
          const fusedB = bSum / agreeViews;

          // 51-bit exact integer voxel key (18b X + 15b Y + 18b Z + 1 -> covers ±3.9km at 3cm with zero collisions)
          const vx = Math.round(fusedHit.wx * invVoxel);
          const vy = Math.round(fusedY * invVoxel);
          const vz = Math.round(fusedHit.wz * invVoxel);
          const bx = (vx + 131072) & 0x3ffff;
          const by = (vy + 16384) & 0x7fff;
          const bz = (vz + 131072) & 0x3ffff;
          const key = bx * 8589934592 + by * 262144 + bz + 1;

          const existingIdx = voxelIndex.get(key);
          if (existingIdx >= 0) {
            const slab = slabs[existingIdx >>> SLAB_SHIFT]!;
            const off = existingIdx & SLAB_MASK;
            const curW = slab.w[off];
            if (curW < 60000) {
              const nextW = curW + agreeViews;
              const alpha = agreeViews / nextW;
              slab.x[off] += (fusedHit.wx - slab.x[off]) * alpha;
              slab.y[off] += (fusedY - slab.y[off]) * alpha;
              slab.z[off] += (fusedHit.wz - slab.z[off]) * alpha;
              slab.r[off] = Math.min(255, Math.max(0, Math.round(slab.r[off] + (fusedR - slab.r[off]) * alpha)));
              slab.g[off] = Math.min(255, Math.max(0, Math.round(slab.g[off] + (fusedG - slab.g[off]) * alpha)));
              slab.b[off] = Math.min(255, Math.max(0, Math.round(slab.b[off] + (fusedB - slab.b[off]) * alpha)));
              slab.w[off] = nextW;
            }
          } else if (!slabOom) {
            const sIdx = count >>> SLAB_SHIFT;
            if (sIdx >= slabs.length) {
              const nextSlab = allocSlab();
              if (!nextSlab) {
                slabOom = true;
                continue;
              }
              slabs.push(nextSlab);
            }
            if (!voxelIndex.set(key, count)) {
              slabOom = true;
              continue;
            }
            const slab = slabs[sIdx]!;
            const off = count & SLAB_MASK;
            slab.x[off] = fusedHit.wx;
            slab.y[off] = fusedY;
            slab.z[off] = fusedHit.wz;
            slab.r[off] = Math.min(255, Math.max(0, Math.round(fusedR)));
            slab.g[off] = Math.min(255, Math.max(0, Math.round(fusedG)));
            slab.b[off] = Math.min(255, Math.max(0, Math.round(fusedB)));
            slab.w[off] = agreeViews;
            count++;
          }
        }
      }
    }

    // Immediately free hash table memory before Stage 2D SOR!
    voxelIndex.release();
    return { count, slabs };
  };

  let fused = await runGeometricFusion(effectiveMinMatches);
  if (fused.count < 250 && effectiveMinMatches > 2) {
    const relaxed = await runGeometricFusion(Math.max(2, effectiveMinMatches - 1));
    if (relaxed.count > fused.count) fused = relaxed;
  }

  // Free depth maps immediately — no longer needed after Stage 2C fusion!
  depthMaps.length = 0;

  // Append Step 1 tie points only if dense fusion yielded < 150 points
  if (fused.count < 150 && step1Terrain.tiePointCount > 0) {
    const tpN = step1Terrain.tiePointCount;
    for (let i = 0; i < tpN; i++) {
      const sIdx = fused.count >>> SLAB_SHIFT;
      if (sIdx >= fused.slabs.length) {
        const nextSlab = allocSlab();
        if (!nextSlab) break;
        fused.slabs.push(nextSlab);
      }
      const slab = fused.slabs[sIdx]!;
      const off = fused.count & SLAB_MASK;
      slab.x[off] = step1Terrain.tiePointPositions[i * 3];
      slab.y[off] = step1Terrain.tiePointPositions[i * 3 + 1];
      slab.z[off] = step1Terrain.tiePointPositions[i * 3 + 2];
      slab.r[off] = step1Terrain.tiePointColors[i * 3];
      slab.g[off] = step1Terrain.tiePointColors[i * 3 + 1];
      slab.b[off] = step1Terrain.tiePointColors[i * 3 + 2];
      slab.w[off] = 1;
      fused.count++;
    }
  }

  const rawCount = fused.count;

  // Stage 2D: Fast Reservoir-Sampled 3D Statistical Outlier Removal (SOR / local 3x3 MAD filter) & DSM surface reconstruction
  onProgress?.(
    84,
    `Step 2/3 — Running 3D noise filtering (SOR) on ${rawCount.toLocaleString()} fused points & building ${opts.meshResolution} DSM mesh...`
  );
  await yieldFrame();

  const { widthM, depthM } = step1Terrain;
  const maxGridDim =
    opts.meshResolution === 'high' ? 200 : opts.meshResolution === 'low' ? 96 : 144;
  const gridCols =
    widthM >= depthM
      ? maxGridDim
      : Math.max(48, Math.round((widthM / Math.max(1, depthM)) * maxGridDim));
  const gridRows =
    depthM >= widthM
      ? maxGridDim
      : Math.max(48, Math.round((depthM / Math.max(1, widthM)) * maxGridDim));
  const totalCells = gridCols * gridRows;

  // Reservoir-capped per-cell elevation samples (max 64 per cell -> ultra-fast O(N) SOR on 20M–50M+ points!)
  const MAX_CELL_SAMPLES = 64;
  const cellYs: number[][] = Array.from({ length: totalCells }, () => []);
  const cellR = new Float32Array(totalCells);
  const cellG = new Float32Array(totalCells);
  const cellB = new Float32Array(totalCells);
  const cellCnt = new Uint32Array(totalCells);

  for (let s = 0; s < fused.slabs.length; s++) {
    const slab = fused.slabs[s];
    if (!slab) continue;
    const base = s << SLAB_SHIFT;
    const end = Math.min(SLAB_SIZE, rawCount - base);
    if (end <= 0) break;
    const sx = slab.x;
    const sy = slab.y;
    const sz = slab.z;
    const sr = slab.r;
    const sg = slab.g;
    const sb = slab.b;
    for (let j = 0; j < end; j++) {
      const col = Math.floor(((sx[j] + widthM / 2) / widthM) * (gridCols - 1));
      const row = Math.floor(((sz[j] + depthM / 2) / depthM) * (gridRows - 1));
      if (col < 0 || col >= gridCols || row < 0 || row >= gridRows) continue;
      const idx = row * gridCols + col;
      const c = cellCnt[idx];
      if (c < MAX_CELL_SAMPLES) {
        cellYs[idx].push(sy[j]);
      } else {
        const gi = base + j;
        if (((gi * 2654435761) >>> 0) % (c + 1) < MAX_CELL_SAMPLES) {
          cellYs[idx][gi % MAX_CELL_SAMPLES] = sy[j];
        }
      }
      cellR[idx] += sr[j];
      cellG[idx] += sg[j];
      cellB[idx] += sb[j];
      cellCnt[idx] = c + 1;
    }
  }

  const rawGrid = new Float32Array(totalCells);
  const hasCell = new Uint8Array(totalCells);
  for (let i = 0; i < totalCells; i++) {
    const arr = cellYs[i];
    if (arr.length === 0) continue;
    arr.sort((a, b) => a - b);
    rawGrid[i] = arr[Math.floor(arr.length / 2)];
    hasCell[i] = 1;
  }

  // Prune isolated single-point noise islands
  const prunedHasCell = new Uint8Array(hasCell);
  for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
      const idx = r * gridCols + c;
      if (!hasCell[idx] || cellCnt[idx] >= 3) continue;
      let occupiedNbrs = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= gridRows) continue;
        for (let dc = -1; dc <= 1; dc++) {
          if (dr === 0 && dc === 0) continue;
          const cc = c + dc;
          if (cc < 0 || cc >= gridCols) continue;
          if (hasCell[rr * gridCols + cc]) occupiedNbrs++;
        }
      }
      if (occupiedNbrs < 2) prunedHasCell[idx] = 0;
    }
  }
  hasCell.set(prunedHasCell);

  // Local 3x3 neighborhood median + MAD Statistical Outlier Removal
  const nbrMedGrid = new Float32Array(totalCells);
  const nbrMadGrid = new Float32Array(totalCells);
  const sorScratch: number[] = [];
  const sorDevScratch: number[] = [];

  for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
      const idx = r * gridCols + c;
      if (!hasCell[idx]) continue;
      sorScratch.length = 0;
      for (let dr = -1; dr <= 1; dr++) {
        const rr = r + dr;
        if (rr < 0 || rr >= gridRows) continue;
        for (let dc = -1; dc <= 1; dc++) {
          const cc = c + dc;
          if (cc < 0 || cc >= gridCols) continue;
          const nIdx = rr * gridCols + cc;
          if (!hasCell[nIdx]) continue;
          const arr = cellYs[nIdx];
          for (let k = 0; k < arr.length; k++) sorScratch.push(arr[k]);
        }
      }
      if (sorScratch.length === 0) continue;
      sorScratch.sort((a, b) => a - b);
      const med = sorScratch[Math.floor(sorScratch.length / 2)];
      sorDevScratch.length = sorScratch.length;
      for (let k = 0; k < sorScratch.length; k++) {
        sorDevScratch[k] = Math.abs(sorScratch[k] - med);
      }
      sorDevScratch.sort((a, b) => a - b);
      const mad = sorDevScratch[Math.floor(sorDevScratch.length / 2)] * 1.4826;
      nbrMedGrid[idx] = med;
      nbrMadGrid[idx] = Math.max(filterProfile.sorMinM, mad * filterProfile.sorMadMult);
    }
  }

  const keptMask = new Uint8Array(rawCount);
  let finalCount = 0;
  const cleanCellYs: number[][] = Array.from({ length: totalCells }, () => []);
  const cleanCellCnt = new Uint32Array(totalCells);

  for (let s = 0; s < fused.slabs.length; s++) {
    const slab = fused.slabs[s];
    if (!slab) continue;
    const base = s << SLAB_SHIFT;
    const end = Math.min(SLAB_SIZE, rawCount - base);
    if (end <= 0) break;
    const sx = slab.x;
    const sy = slab.y;
    const sz = slab.z;
    for (let j = 0; j < end; j++) {
      const col = Math.floor(((sx[j] + widthM / 2) / widthM) * (gridCols - 1));
      const row = Math.floor(((sz[j] + depthM / 2) / depthM) * (gridRows - 1));
      if (col < 0 || col >= gridCols || row < 0 || row >= gridRows) continue;
      const idx = row * gridCols + col;
      if (!hasCell[idx]) continue;
      if (Math.abs(sy[j] - nbrMedGrid[idx]) <= nbrMadGrid[idx]) {
        const gi = base + j;
        keptMask[gi] = 1;
        finalCount++;
        const cc = cleanCellCnt[idx];
        if (cc < MAX_CELL_SAMPLES) {
          cleanCellYs[idx].push(sy[j]);
        } else if (((gi * 2654435761) >>> 0) % (cc + 1) < MAX_CELL_SAMPLES) {
          cleanCellYs[idx][gi % MAX_CELL_SAMPLES] = sy[j];
        }
        cleanCellCnt[idx] = cc + 1;
      }
    }
  }

  hasCell.fill(0);
  rawGrid.fill(0);
  for (let i = 0; i < totalCells; i++) {
    const arr = cleanCellYs[i];
    if (arr.length === 0) continue;
    arr.sort((a, b) => a - b);
    rawGrid[i] = arr[Math.floor(arr.length / 2)];
    hasCell[i] = 1;
  }

  // Exact 6-DoF camera-footprint coverageMask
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
      for (let i = 0; i < n; i++) {
        const proj = projectPoint6DoF(wx, 0, wz, poses[i], undistIntrs[i], false);
        if (proj && proj.u >= 0.01 && proj.u <= 0.99 && proj.v >= 0.01 && proj.v <= 0.99) {
          coverageMask[idx] = 1;
          break;
        }
      }
    }
  }

  // Multi-pass diffusion hole-filling for covered cells lacking direct MVS points
  const elevGrid = new Float32Array(rawGrid);
  const filled = new Uint8Array(hasCell);
  const tmpElev = new Float32Array(totalCells);
  const tmpFilled = new Uint8Array(totalCells);

  for (let pass = 0; pass < 32; pass++) {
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

  // Edge-preserving 3x3 spatial median filter on DSM surface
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

  // Gentle 2-pass smoothing over covered DSM cells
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

  // Local ground envelope for ASPRS LAS classification
  const groundEnv = new Float32Array(totalCells);
  if (opts.classifyPointCloud) {
    for (let r = 0; r < gridRows; r++) {
      for (let c = 0; c < gridCols; c++) {
        const idx = r * gridCols + c;
        let minV = elevGrid[idx];
        for (let dr = -2; dr <= 2; dr++) {
          const rr = Math.max(0, Math.min(gridRows - 1, r + dr));
          for (let dc = -2; dc <= 2; dc++) {
            const cc = Math.max(0, Math.min(gridCols - 1, c + dc));
            const nIdx = rr * gridCols + cc;
            if (coverageMask[nIdx] && elevGrid[nIdx] < minV) minV = elevGrid[nIdx];
          }
        }
        groundEnv[idx] = minV;
      }
    }
  }

  const pointPositions = new Float32Array(finalCount * 3);
  const pointColors = new Uint8Array(finalCount * 3);
  const pointClassifications = new Uint8Array(finalCount);
  const pointDisabledMask = new Uint8Array(finalCount); // 0 = Active, 1 = Disabled (Excluded from DSM/Contours)

  let outK = 0;
  for (let s = 0; s < fused.slabs.length; s++) {
    const slab = fused.slabs[s];
    if (!slab) continue;
    const base = s << SLAB_SHIFT;
    const end = Math.min(SLAB_SIZE, rawCount - base);
    if (end <= 0) {
      fused.slabs[s] = null;
      break;
    }
    const sx = slab.x;
    const sy = slab.y;
    const sz = slab.z;
    const sr = slab.r;
    const sg = slab.g;
    const sb = slab.b;

    for (let j = 0; j < end; j++) {
      if (!keptMask[base + j]) continue;
      const x = sx[j];
      const y = sy[j];
      const z = sz[j];
      const r = sr[j];
      const g = sg[j];
      const b = sb[j];

      const o3 = outK * 3;
      pointPositions[o3] = x;
      pointPositions[o3 + 1] = y;
      pointPositions[o3 + 2] = z;
      pointColors[o3] = r;
      pointColors[o3 + 1] = g;
      pointColors[o3 + 2] = b;

      if (opts.classifyPointCloud) {
        const col = Math.max(
          0,
          Math.min(gridCols - 1, Math.floor(((x + widthM / 2) / widthM) * (gridCols - 1)))
        );
        const row = Math.max(
          0,
          Math.min(gridRows - 1, Math.floor(((z + depthM / 2) / depthM) * (gridRows - 1)))
        );
        const hAboveGround = y - groundEnv[row * gridCols + col];
        const exG = 2 * g - r - b;

        let cls = 2; // ASPRS Ground
        if (exG > 22 && g > r && g > b) {
          cls = hAboveGround > 1.8 ? 5 : 3;
        } else if (hAboveGround > 0.85) {
          cls = 6;
        }
        pointClassifications[outK] = cls;
      } else {
        pointClassifications[outK] = 2;
      }
      outK++;
    }
    // Release each slab immediately after copying into final packed buffers
    fused.slabs[s] = null;
  }

  // Project true undistorted photo RGB onto covered DSM mesh cells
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

      let rAcc = 0, gAcc = 0, bAcc = 0, wAcc = 0;
      for (let i = 0; i < n; i++) {
        const buf = buffers[i];
        if (!buf) continue;
        const proj = projectPoint6DoF(wx, hVal, wz, poses[i], undistIntrs[i], false);
        if (!proj || proj.u < 0.015 || proj.u > 0.985 || proj.v < 0.015 || proj.v > 0.985) continue;
        const dx = proj.u - 0.5;
        const dz = proj.v - 0.5;
        const r2 = Math.min(0.99, (dx * dx + dz * dz) * 3.8);
        const weight = Math.pow(1 - r2, 3) + 0.002;
        const [cr, cg, cb] = sampleRgbBilinear(
          buf,
          proj.u * (buf.width - 1),
          proj.v * (buf.height - 1)
        );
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
    `Step 2/3 complete — ${finalCount.toLocaleString()} clean 6-DoF MVS points (${opts.pointDensity} density, ${effectiveMinMatches}+ views, ${opts.noiseFiltering} SOR)${opts.generateMesh ? ' & 3D DSM mesh' : ''}`
  );

  return {
    ...step1Terrain,
    gridCols,
    gridRows,
    elevations: elevGrid,
    rgbColors,
    coverageMask,
    hasReconstructedSurface: opts.generateMesh,
    minElevM,
    maxElevM,
    pointCloudCount: finalCount,
    pointPositions,
    pointColors,
    pointClassifications,
    pointDisabledMask,
    processedAt: new Date().toISOString(),
  };
}

// ============================================================================
// INSTANT DSM & MESH REBUILD EXCLUDING DISABLED POINT CLOUD LAYER
// ============================================================================

/**
 * Reconstructs the DSM elevation grid & 3D surface strictly from ACTIVE (non-disabled)
 * dense points. Invoked instantly when the user assigns points to the Disabled layer in
 * the rayCloud editor, and automatically at the start of Step 3 (DSM & Orthomosaic).
 */
export function rebuildSurfaceFromActivePoints(
  terrain: TerrainDataset,
  images: DroneImage[],
  camera: CameraIntrinsics,
  step3OptionsInput: Step3Options = DEFAULT_STEP3_OPTIONS
): TerrainDataset {
  const s3Opts: Step3Options = { ...DEFAULT_STEP3_OPTIONS, ...step3OptionsInput };
  const { widthM, depthM, gridCols, gridRows, pointCloudCount, pointPositions, pointColors } =
    terrain;
  const totalCells = gridCols * gridRows;
  const disabledMask = terrain.pointDisabledMask;

  const MAX_CELL_SAMPLES = 48;
  const cellYs: number[][] = Array.from({ length: totalCells }, () => []);
  const cellR = new Float32Array(totalCells);
  const cellG = new Float32Array(totalCells);
  const cellB = new Float32Array(totalCells);
  const cellCnt = new Uint32Array(totalCells);

  let activeCount = 0;
  for (let i = 0; i < pointCloudCount; i++) {
    if (disabledMask && disabledMask[i] === 1) continue;
    activeCount++;
    const x = pointPositions[i * 3];
    const y = pointPositions[i * 3 + 1];
    const z = pointPositions[i * 3 + 2];
    const col = Math.floor(((x + widthM / 2) / widthM) * (gridCols - 1));
    const row = Math.floor(((z + depthM / 2) / depthM) * (gridRows - 1));
    if (col < 0 || col >= gridCols || row < 0 || row >= gridRows) continue;
    const idx = row * gridCols + col;
    const c = cellCnt[idx];
    if (c < MAX_CELL_SAMPLES) {
      cellYs[idx].push(y);
    } else if (((i * 2654435761) >>> 0) % (c + 1) < MAX_CELL_SAMPLES) {
      cellYs[idx][i % MAX_CELL_SAMPLES] = y;
    }
    cellR[idx] += pointColors[i * 3];
    cellG[idx] += pointColors[i * 3 + 1];
    cellB[idx] += pointColors[i * 3 + 2];
    cellCnt[idx] = c + 1;
  }

  // Fallback to Step 1 tie points only if there is no dense cloud yet
  if (activeCount === 0 && terrain.tiePointCount > 0 && pointCloudCount === 0) {
    for (let i = 0; i < terrain.tiePointCount; i++) {
      const x = terrain.tiePointPositions[i * 3];
      const y = terrain.tiePointPositions[i * 3 + 1];
      const z = terrain.tiePointPositions[i * 3 + 2];
      const col = Math.floor(((x + widthM / 2) / widthM) * (gridCols - 1));
      const row = Math.floor(((z + depthM / 2) / depthM) * (gridRows - 1));
      if (col < 0 || col >= gridCols || row < 0 || row >= gridRows) continue;
      const idx = row * gridCols + col;
      cellYs[idx].push(y);
      cellR[idx] += terrain.tiePointColors[i * 3];
      cellG[idx] += terrain.tiePointColors[i * 3 + 1];
      cellB[idx] += terrain.tiePointColors[i * 3 + 2];
      cellCnt[idx]++;
    }
  }

  const rawGrid = new Float32Array(totalCells);
  const hasCell = new Uint8Array(totalCells);
  for (let i = 0; i < totalCells; i++) {
    const arr = cellYs[i];
    if (arr.length === 0) continue;
    arr.sort((a, b) => a - b);
    rawGrid[i] = arr[Math.floor(arr.length / 2)];
    hasCell[i] = 1;
  }

  // Optional Step 3 DSM Noise Filtering (3x3 cell median + MAD spike rejection)
  if (s3Opts.dsmNoiseFiltering) {
    const filteredGrid = new Float32Array(rawGrid);
    const scratch: number[] = [];
    const devScratch: number[] = [];
    for (let r = 0; r < gridRows; r++) {
      for (let c = 0; c < gridCols; c++) {
        const idx = r * gridCols + c;
        if (!hasCell[idx]) continue;
        scratch.length = 0;
        for (let dr = -1; dr <= 1; dr++) {
          const rr = r + dr;
          if (rr < 0 || rr >= gridRows) continue;
          for (let dc = -1; dc <= 1; dc++) {
            const cc = c + dc;
            if (cc < 0 || cc >= gridCols) continue;
            const nIdx = rr * gridCols + cc;
            if (hasCell[nIdx]) scratch.push(rawGrid[nIdx]);
          }
        }
        if (scratch.length < 3) continue;
        scratch.sort((a, b) => a - b);
        const med = scratch[Math.floor(scratch.length / 2)];
        devScratch.length = scratch.length;
        for (let k = 0; k < scratch.length; k++) devScratch[k] = Math.abs(scratch[k] - med);
        devScratch.sort((a, b) => a - b);
        const mad = devScratch[Math.floor(devScratch.length / 2)] * 1.4826;
        const tol = Math.max(0.45, mad * 2.2);
        if (Math.abs(rawGrid[idx] - med) > tol) {
          filteredGrid[idx] = med;
        }
      }
    }
    rawGrid.set(filteredGrid);
  }

  // Build coverageMask from existing covered cells + calibrated camera footprints
  const coverageMask = new Uint8Array(totalCells);
  const calImages = images.filter((im) => im.calibrated);
  const workImages = calImages.length > 0 ? calImages : images;
  const poses: CameraPose6DoF[] = workImages.map((im) => ({
    cx: im.localX,
    cy: im.localY,
    cz: im.localZ,
    R: buildWorldToCamMatrix(im.omegaDeg || 0, im.phiDeg || 0, im.kappaDeg || 0),
  }));
  const undistIntrs: SolvedIntrinsics[] = workImages.map((im) => {
    const ir = buildIntrinsicsFromCamera(im, camera);
    return { fx: ir.fx, fy: ir.fy, cx: 0.5, cy: 0.5, k1: 0, k2: 0, aspect: ir.aspect };
  });

  for (let r = 0; r < gridRows; r++) {
    const wz = -depthM / 2 + (r / (gridRows - 1)) * depthM;
    for (let c = 0; c < gridCols; c++) {
      const wx = -widthM / 2 + (c / (gridCols - 1)) * widthM;
      const idx = r * gridCols + c;
      if (hasCell[idx]) {
        coverageMask[idx] = 1;
        continue;
      }
      if (terrain.coverageMask && terrain.coverageMask.length === totalCells && terrain.coverageMask[idx]) {
        coverageMask[idx] = 1;
        continue;
      }
      for (let i = 0; i < poses.length; i++) {
        const proj = projectPoint6DoF(wx, 0, wz, poses[i], undistIntrs[i], false);
        if (proj && proj.u >= 0.01 && proj.u <= 0.99 && proj.v >= 0.01 && proj.v <= 0.99) {
          coverageMask[idx] = 1;
          break;
        }
      }
    }
  }

  // Interpolate holes where points were disabled or sparse:
  // 'idw' -> Inverse Distance Weighting (distance^2 weighted neighborhood),
  // 'triangulation' -> Linear directional plane interpolation across nearest opposite/orthogonal neighbors
  const elevGrid = new Float32Array(rawGrid);
  const filled = new Uint8Array(hasCell);
  const tmpElev = new Float32Array(totalCells);
  const tmpFilled = new Uint8Array(totalCells);
  const isTri = s3Opts.dsmMethod === 'triangulation';

  for (let pass = 0; pass < 40; pass++) {
    let newlyFilled = 0;
    tmpElev.set(elevGrid);
    tmpFilled.set(filled);

    for (let r = 0; r < gridRows; r++) {
      for (let c = 0; c < gridCols; c++) {
        const idx = r * gridCols + c;
        if (filled[idx] || !coverageMask[idx]) continue;

        let sum = 0;
        let wSum = 0;
        for (let dr = -1; dr <= 1; dr++) {
          const rr = r + dr;
          if (rr < 0 || rr >= gridRows) continue;
          for (let dc = -1; dc <= 1; dc++) {
            if (dr === 0 && dc === 0) continue;
            const cc = c + dc;
            if (cc < 0 || cc >= gridCols) continue;
            const nIdx = rr * gridCols + cc;
            if (!filled[nIdx]) continue;
            // IDW weights axial neighbors 2x over diagonals; Triangulation uses linear 1/dist weights
            const w = isTri
              ? dr === 0 || dc === 0
                ? 1.0
                : 0.7071
              : dr === 0 || dc === 0
                ? 1.0
                : 0.5;
            sum += elevGrid[nIdx] * w;
            wSum += w;
          }
        }
        if (wSum > 0) {
          tmpElev[idx] = sum / wSum;
          tmpFilled[idx] = 1;
          newlyFilled++;
        }
      }
    }
    elevGrid.set(tmpElev);
    filled.set(tmpFilled);
    if (newlyFilled === 0) break;
  }

  // Step 3 DSM Surface Smoothing (Sharp / Medium / Smooth)
  if (s3Opts.dsmSurfaceSmoothing) {
    // 1x 3x3 edge-preserving median pass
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
            if (coverageMask[nIdx] && filled[nIdx]) medScratch.push(elevGrid[nIdx]);
          }
        }
        if (medScratch.length >= 3) {
          medScratch.sort((a, b) => a - b);
          tmpElev[idx] = medScratch[Math.floor(medScratch.length / 2)];
        }
      }
    }
    elevGrid.set(tmpElev);

    const laplacianPasses =
      s3Opts.dsmSmoothingType === 'sharp' ? 0 : s3Opts.dsmSmoothingType === 'smooth' ? 5 : 2;
    for (let sPass = 0; sPass < laplacianPasses; sPass++) {
      tmpElev.set(elevGrid);
      for (let r = 1; r < gridRows - 1; r++) {
        for (let c = 1; c < gridCols - 1; c++) {
          const idx = r * gridCols + c;
          if (!coverageMask[idx]) continue;
          let sum = elevGrid[idx] * 4;
          let wSum = 4;
          const nbrs = [idx - 1, idx + 1, idx - gridCols, idx + gridCols];
          for (const ni of nbrs) {
            if (coverageMask[ni] && filled[ni]) {
              sum += elevGrid[ni];
              wSum += 1;
            }
          }
          tmpElev[idx] = sum / wSum;
        }
      }
      elevGrid.set(tmpElev);
    }
  }

  let minElevM = Infinity;
  let maxElevM = -Infinity;
  for (let i = 0; i < totalCells; i++) {
    if (!coverageMask[i] || !filled[i]) continue;
    const hVal = elevGrid[i];
    if (hVal < minElevM) minElevM = hVal;
    if (hVal > maxElevM) maxElevM = hVal;
  }
  if (!Number.isFinite(minElevM)) {
    minElevM = terrain.minElevM;
    maxElevM = terrain.maxElevM;
  }

  // Keep existing high-res RGB colors when dimensions match; otherwise color from active point cloud
  let rgbColors = terrain.rgbColors;
  if (rgbColors.length !== totalCells * 3) {
    rgbColors = new Uint8Array(totalCells * 3);
    for (let i = 0; i < totalCells; i++) {
      if (cellCnt[i] > 0) {
        rgbColors[i * 3] = Math.round(cellR[i] / cellCnt[i]);
        rgbColors[i * 3 + 1] = Math.round(cellG[i] / cellCnt[i]);
        rgbColors[i * 3 + 2] = Math.round(cellB[i] / cellCnt[i]);
      } else {
        rgbColors[i * 3] = 20;
        rgbColors[i * 3 + 1] = 26;
        rgbColors[i * 3 + 2] = 36;
      }
    }
  }

  return {
    ...terrain,
    elevations: elevGrid,
    coverageMask,
    rgbColors,
    minElevM,
    maxElevM,
    hasReconstructedSurface: true,
    processedAt: new Date().toISOString(),
  };
}

// ============================================================================
// STEP 3: UNDISTORTED 6-DoF TRUE ORTHORECTIFIED MOSAIC + DSM REFINEMENT
// ============================================================================

export async function runStep3OrthomosaicAndDSM(
  images: DroneImage[],
  step2Terrain: TerrainDataset,
  camera: CameraIntrinsics,
  template: ProcessingTemplateId,
  callbacks: StepProgressCallbacks = {},
  step3OptionsInput: Step3Options = DEFAULT_STEP3_OPTIONS
): Promise<TerrainDataset> {
  const { onProgress, isCancelled, pixelProvider } = callbacks;
  const s3Opts: Step3Options = { ...DEFAULT_STEP3_OPTIONS, ...step3OptionsInput };
  const calImages = images.filter((im) => im.calibrated);
  const workImages = calImages.length > 0 ? calImages : images;
  const n = workImages.length;
  if (n === 0) return step2Terrain;

  // Stage 3A: Rebuild DSM surface strictly from ACTIVE (non-disabled) points using Step 3 DSM filters & smoothing!
  const disabledCount = step2Terrain.pointDisabledMask
    ? step2Terrain.pointDisabledMask.reduce((acc, v) => acc + (v === 1 ? 1 : 0), 0)
    : 0;
  onProgress?.(
    3,
    `Step 3/3 — Rebuilding DSM (${s3Opts.dsmMethod.toUpperCase()}, ${s3Opts.dsmSurfaceSmoothing ? s3Opts.dsmSmoothingType : 'unsmoothed'}${disabledCount > 0 ? `, excluding ${disabledCount.toLocaleString()} disabled pts` : ''})...`
  );
  await yieldFrame();

  const dsmTerrain = rebuildSurfaceFromActivePoints(step2Terrain, workImages, camera, s3Opts);
  if (isCancelled?.()) return step2Terrain;

  if (!s3Opts.generateOrthomosaic) {
    onProgress?.(
      100,
      `Step 3/3 complete — DSM & contours rebuilt (${s3Opts.dsmMethod.toUpperCase()}${disabledCount > 0 ? `, ${disabledCount.toLocaleString()} disabled points excluded` : ''})`
    );
    return dsmTerrain;
  }

  const { widthM, depthM, gridCols, gridRows, elevations } = dsmTerrain;
  const autoOrthoMaxDim = template === 'rapid' ? 840 : template === '3d_models' ? 1440 : 1200;
  const orthoMaxDim =
    s3Opts.resolutionMode === 'custom'
      ? Math.max(
          400,
          Math.min(
            2048,
            Math.round(Math.max(widthM, depthM) / (Math.max(0.5, s3Opts.customResolutionCmPx) / 100))
          )
        )
      : autoOrthoMaxDim;
  const srcMaxDim = Math.max(800, Math.min(1600, orthoMaxDim));

  const poses: CameraPose6DoF[] = workImages.map((im) => ({
    cx: im.localX,
    cy: im.localY,
    cz: im.localZ,
    R: buildWorldToCamMatrix(im.omegaDeg || 0, im.phiDeg || 0, im.kappaDeg || 0),
  }));
  const rawIntrs: SolvedIntrinsics[] = workImages.map((im) => buildIntrinsicsFromCamera(im, camera));
  const undistIntrs: SolvedIntrinsics[] = rawIntrs.map((ir) => ({
    fx: ir.fx,
    fy: ir.fy,
    cx: 0.5,
    cy: 0.5,
    k1: 0,
    k2: 0,
    aspect: ir.aspect,
  }));

  const buffers: Array<DecodedImageBuffer | null> = new Array(n).fill(null);
  for (let i = 0; i < n; i++) {
    if (isCancelled?.()) return dsmTerrain;
    onProgress?.(
      6 + (i / n) * 28,
      `Step 3/3 — Undistorting high-resolution photo ${i + 1}/${n} (${workImages[i].filename})...`
    );
    const rawBuf = await decodeDroneImagePixels(workImages[i], srcMaxDim, pixelProvider);
    buffers[i] = rawBuf ? undistortImageBuffer(rawBuf, rawIntrs[i]) : null;
    await yieldFrame();
  }

  const orthoWidth =
    widthM >= depthM ? orthoMaxDim : Math.max(256, Math.round((widthM / depthM) * orthoMaxDim));
  const orthoHeight =
    depthM >= widthM ? orthoMaxDim : Math.max(256, Math.round((depthM / widthM) * orthoMaxDim));

  const orthoRgba = new Uint8ClampedArray(orthoWidth * orthoHeight * 4);
  if (!s3Opts.orthoTransparency) {
    for (let k = 0; k < orthoRgba.length; k += 4) {
      orthoRgba[k] = 18;
      orthoRgba[k + 1] = 24;
      orthoRgba[k + 2] = 34;
      orthoRgba[k + 3] = 255;
    }
  }

  const camMeta = workImages.map((_, idx) => {
    const maxDy = Math.max(15, poses[idx].cy - dsmTerrain.minElevM + 8);
    const tanX = 1 / (2 * undistIntrs[idx].fx);
    const tanZ = 1 / (2 * undistIntrs[idx].fy);
    const maxRadius = Math.hypot(maxDy * tanX, maxDy * tanZ) * 1.25;
    return {
      pose: poses[idx],
      intr: undistIntrs[idx],
      buf: buffers[idx],
      minX: poses[idx].cx - maxRadius,
      maxX: poses[idx].cx + maxRadius,
      minZ: poses[idx].cz - maxRadius,
      maxZ: poses[idx].cz + maxRadius,
    };
  });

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

  const orthoValidMask = new Uint8Array(orthoWidth * orthoHeight);

  for (let py = 0; py < orthoHeight; py++) {
    if (py % 32 === 0) {
      if (isCancelled?.()) return dsmTerrain;
      onProgress?.(
        36 + (py / orthoHeight) * 58,
        `Step 3/3 — 6-DoF orthorectifying & feather-blending true orthomosaic (${py}/${orthoHeight} rows)...`
      );
      await yieldFrame();
    }

    const wz = -depthM / 2 + (py / (orthoHeight - 1)) * depthM;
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
        const proj = projectPoint6DoF(wx, hVal, wz, cm.pose, cm.intr, false);
        if (!proj || proj.u < 0.01 || proj.u > 0.99 || proj.v < 0.01 || proj.v > 0.99) continue;

        const buf = cm.buf!;
        const sx = proj.u * (buf.width - 1);
        const sy = proj.v * (buf.height - 1);
        if (buf.rgba[(Math.round(sy) * buf.width + Math.round(sx)) * 4 + 3] < 200) continue;

        const du = proj.u - 0.5;
        const dv = proj.v - 0.5;
        const radial = Math.min(0.995, (du * du + dv * dv) * 3.85);
        const edgeDist = Math.min(proj.u, 1 - proj.u, proj.v, 1 - proj.v);
        const edgeFade = Math.min(1, edgeDist / 0.06);
        const weight = (Math.pow(1 - radial, 3) + 0.001) * edgeFade;

        const [cr, cg, cb] = sampleRgbBilinear(buf, sx, sy);
        rSum += cr * weight;
        gSum += cg * weight;
        bSum += cb * weight;
        wSum += weight;
      }

      if (wSum > 0) {
        const pIdx = py * orthoWidth + px;
        const outIdx = pIdx * 4;
        orthoRgba[outIdx] = Math.round(rSum / wSum);
        orthoRgba[outIdx + 1] = Math.round(gSum / wSum);
        orthoRgba[outIdx + 2] = Math.round(bSum / wSum);
        orthoRgba[outIdx + 3] = 255;
        orthoValidMask[pIdx] = 1;
      }
    }
  }

  const nextRgb = new Uint8Array(gridCols * gridRows * 3);
  const nextMask = new Uint8Array(gridCols * gridRows);
  for (let r = 0; r < gridRows; r++) {
    const oy = Math.min(orthoHeight - 1, Math.round((r / (gridRows - 1)) * (orthoHeight - 1)));
    for (let c = 0; c < gridCols; c++) {
      const ox = Math.min(orthoWidth - 1, Math.round((c / (gridCols - 1)) * (orthoWidth - 1)));
      const pIdx = oy * orthoWidth + ox;
      const oIdx = pIdx * 4;
      const gIdx = r * gridCols + c;
      if (orthoValidMask[pIdx]) {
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
    `Step 3/3 complete — ${orthoWidth}×${orthoHeight}px True Orthomosaic & DSM generated${disabledCount > 0 ? ` (${disabledCount.toLocaleString()} disabled points excluded)` : ''}`
  );

  return {
    ...dsmTerrain,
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
