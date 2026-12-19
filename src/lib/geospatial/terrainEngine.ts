import type {
  DroneImage,
  GroundControlPoint,
  TerrainDataset,
} from '../../types/photogrammetry';
import { getCameraHalfFovRatios } from '../photogrammetry/sfmEngine';

/**
 * Bilinear height interpolation on any TerrainDataset at local (x, z).
 */
export function sampleTerrainElevation(terrain: TerrainDataset, x: number, z: number): number {
  const { widthM, depthM, gridCols, gridRows, elevations } = terrain;
  if (widthM <= 0 || depthM <= 0 || gridCols < 2 || gridRows < 2 || elevations.length === 0) {
    return 0;
  }
  const u = ((x + widthM / 2) / widthM) * (gridCols - 1);
  const v = ((z + depthM / 2) / depthM) * (gridRows - 1);
  const c0 = Math.max(0, Math.min(gridCols - 2, Math.floor(u)));
  const r0 = Math.max(0, Math.min(gridRows - 2, Math.floor(v)));
  const fu = Math.max(0, Math.min(1, u - c0));
  const fv = Math.max(0, Math.min(1, v - r0));

  const h00 = elevations[r0 * gridCols + c0];
  const h10 = elevations[r0 * gridCols + (c0 + 1)];
  const h01 = elevations[(r0 + 1) * gridCols + c0];
  const h11 = elevations[(r0 + 1) * gridCols + (c0 + 1)];

  const h0 = h00 + (h10 - h00) * fu;
  const h1 = h01 + (h11 - h01) * fu;
  return h0 + (h1 - h0) * fv;
}

/**
 * Checks whether local (x, z) falls inside the reconstructed survey coverage mask.
 */
export function isCellCovered(terrain: TerrainDataset, x: number, z: number): boolean {
  if (!terrain.coverageMask || terrain.coverageMask.length === 0) {
    return Boolean(terrain.hasReconstructedSurface);
  }
  const { widthM, depthM, gridCols, gridRows, coverageMask } = terrain;
  const c = Math.round(((x + widthM / 2) / widthM) * (gridCols - 1));
  const r = Math.round(((z + depthM / 2) / depthM) * (gridRows - 1));
  if (c < 0 || c >= gridCols || r < 0 || r >= gridRows) return false;
  return coverageMask[r * gridCols + c] > 0;
}

/**
 * Creates a clean, empty pre-processing TerrainDataset sized to the project's actual drone flight
 * extent (zero synthetic quarry geometry, zero fake point clouds). All 3D tie points, dense MVS
 * point clouds, DSM surfaces, and true orthomosaics are populated strictly by Steps 1, 2, and 3.
 */
export function buildEmptyTerrainDataset(options?: {
  name?: string;
  originLat?: number;
  originLon?: number;
  baseElevationM?: number;
  images?: DroneImage[];
  gsdCmPx?: number;
}): TerrainDataset {
  const name = options?.name ?? 'Untitled Project';
  const originLat = options?.originLat ?? 40.015;
  const originLon = options?.originLon ?? -105.2705;
  const baseElevationM = options?.baseElevationM ?? 0;
  const imgs = options?.images ?? [];

  let maxAbsX = 40;
  let maxAbsZ = 40;
  for (const img of imgs) {
    const fov = getCameraHalfFovRatios(img);
    const agl = Math.max(12, img.localY);
    const pad = agl * Math.max(fov.tanHalfX, fov.tanHalfZ) * 1.1;
    maxAbsX = Math.max(maxAbsX, Math.abs(img.localX) + pad);
    maxAbsZ = Math.max(maxAbsZ, Math.abs(img.localZ) + pad);
  }

  const widthM = Math.max(40, Math.ceil(maxAbsX * 2));
  const depthM = Math.max(40, Math.ceil(maxAbsZ * 2));
  const gridCols = 64;
  const gridRows = 64;
  const totalCells = gridCols * gridRows;

  return {
    name,
    originLat,
    originLon,
    baseElevationM,
    widthM,
    depthM,
    gridCols,
    gridRows,
    elevations: new Float32Array(totalCells),
    rgbColors: new Uint8Array(totalCells * 3).fill(24),
    coverageMask: new Uint8Array(totalCells),
    hasReconstructedSurface: false,
    minElevM: 0,
    maxElevM: 0,
    tiePointCount: 0,
    tiePointPositions: new Float32Array(0),
    tiePointColors: new Uint8Array(0),
    matchedPairsCount: 0,
    meanReprojErrorPx: 0,
    pointCloudCount: 0,
    pointPositions: new Float32Array(0),
    pointColors: new Uint8Array(0),
    pointClassifications: new Uint8Array(0),
    orthoRgba: undefined,
    orthoWidth: undefined,
    orthoHeight: undefined,
    gsdCmPx: options?.gsdCmPx ?? 2.0,
    processedAt: '',
  };
}

/**
 * Projects a 3D world point (localX, localY, localZ) into a drone camera image's normalized (u, v) coordinates.
 * Uses the exact same camera FOV & heading model as the SfM/MVS/Orthomosaic engine.
 * Returns null if the point is outside the camera frustum footprint.
 */
export function projectWorldToDroneImage(
  worldX: number,
  worldY: number,
  worldZ: number,
  img: DroneImage
): { u: number; v: number } | null {
  const dy = img.localY - worldY;
  if (dy <= 2) return null;

  const { tanHalfX, tanHalfZ } = getCameraHalfFovRatios(img);
  const halfFootprintX = dy * tanHalfX;
  const halfFootprintZ = dy * tanHalfZ;

  const dx = worldX - img.localX;
  const dz = worldZ - img.localZ;

  const rad = (-img.kappaDeg * Math.PI) / 180;
  const rx = dx * Math.cos(rad) - dz * Math.sin(rad);
  const rz = dx * Math.sin(rad) + dz * Math.cos(rad);

  const u = 0.5 + rx / (2 * halfFootprintX);
  const v = 0.5 + rz / (2 * halfFootprintZ);

  if (u >= 0.02 && u <= 0.98 && v >= 0.02 && v <= 0.98) {
    return { u, v };
  }
  return null;
}

/**
 * Triangulates an updated approximate 3D world position (localX, localY, localZ) from 2 or more
 * user-placed GCP marks using least-squares 3D camera ray intersection (inverse of projectWorldToDroneImage).
 * Falls back to ray-plane intersection at fallbackY if camera rays are nearly parallel.
 */
export function triangulateGcpFromMarks(
  marks: Array<{ imageId: string; u: number; v: number }>,
  images: DroneImage[],
  fallbackY: number
): { localX: number; localY: number; localZ: number } | null {
  const imageById = new Map<string, DroneImage>();
  for (const img of images) {
    imageById.set(img.id, img);
  }

  const rays: Array<{ cx: number; cy: number; cz: number; dx: number; dy: number; dz: number }> = [];
  for (const mark of marks) {
    const img = imageById.get(mark.imageId);
    if (!img) continue;

    const { tanHalfX, tanHalfZ } = getCameraHalfFovRatios(img);
    const rxPerDy = (mark.u - 0.5) * 2 * tanHalfX;
    const rzPerDy = (mark.v - 0.5) * 2 * tanHalfZ;
    const rad = (img.kappaDeg * Math.PI) / 180;
    const cosK = Math.cos(rad);
    const sinK = Math.sin(rad);

    const vx = rxPerDy * cosK - rzPerDy * sinK;
    const vy = -1;
    const vz = rxPerDy * sinK + rzPerDy * cosK;
    const len = Math.hypot(vx, vy, vz);
    if (len < 1e-9) continue;

    rays.push({
      cx: img.localX,
      cy: img.localY,
      cz: img.localZ,
      dx: vx / len,
      dy: vy / len,
      dz: vz / len,
    });
  }

  if (rays.length < 2) return null;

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

    a00 += m00;
    a01 += m01;
    a02 += m02;
    a11 += m11;
    a12 += m12;
    a22 += m22;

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

  if (Math.abs(det) > 1e-5) {
    const px = (c00 * b0 + c01 * b1 + c02 * b2) / det;
    const py = (c01 * b0 + c11 * b1 + c12 * b2) / det;
    const pz = (c02 * b0 + c12 * b1 + c22 * b2) / det;

    const minCamY = Math.min(...rays.map((r) => r.cy));
    if (
      Number.isFinite(px) &&
      Number.isFinite(py) &&
      Number.isFinite(pz) &&
      py < minCamY - 3 &&
      py > fallbackY - 150 &&
      py < fallbackY + 150
    ) {
      return { localX: px, localY: py, localZ: pz };
    }
  }

  // Fallback for nearly-parallel rays: intersect each ray with horizontal plane Y = fallbackY
  let sumX = 0;
  let sumZ = 0;
  let count = 0;
  for (const r of rays) {
    if (Math.abs(r.dy) < 1e-6) continue;
    const t = (fallbackY - r.cy) / r.dy;
    if (t <= 0) continue;
    sumX += r.cx + r.dx * t;
    sumZ += r.cz + r.dz * t;
    count++;
  }

  if (count === 0) return null;
  return {
    localX: sumX / count,
    localY: fallbackY,
    localZ: sumZ / count,
  };
}

/**
 * Fallback renderer for a drone image tile when an image snapshot has no cached previewUrl
 * (e.g., reopened from a saved localStorage project without re-attaching original JPEGs).
 */
export function renderDroneImageCanvas(
  canvas: HTMLCanvasElement,
  img: DroneImage,
  terrain: TerrainDataset,
  gcps: GroundControlPoint[]
): void {
  renderDroneImagePatch(canvas, img, terrain, gcps, 0, 1, 0, 1);
}

/**
 * Fallback zoomed sub-window renderer when previewUrl is unavailable.
 */
export function renderDroneImagePatch(
  canvas: HTMLCanvasElement,
  img: DroneImage,
  terrain: TerrainDataset,
  _gcps: GroundControlPoint[],
  uMin: number,
  uMax: number,
  vMin: number,
  vMax: number
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = '#0d1117';
  ctx.fillRect(0, 0, w, h);

  if (!terrain.hasReconstructedSurface) {
    ctx.fillStyle = '#64748b';
    ctx.font = '12px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(img.filename, w / 2, h / 2 - 6);
    ctx.fillStyle = '#475569';
    ctx.font = '11px sans-serif';
    ctx.fillText('Re-import image file to display original pixels', w / 2, h / 2 + 12);
    return;
  }

  const uSpan = Math.max(0.001, uMax - uMin);
  const vSpan = Math.max(0.001, vMax - vMin);
  const imgData = ctx.createImageData(w, h);
  const data = imgData.data;

  const groundH = sampleTerrainElevation(terrain, img.localX, img.localZ);
  const dy = Math.max(10, img.localY - groundH);
  const { tanHalfX, tanHalfZ } = getCameraHalfFovRatios(img);
  const halfFootprintX = dy * tanHalfX;
  const halfFootprintZ = dy * tanHalfZ;
  const rad = (img.kappaDeg * Math.PI) / 180;
  const cosK = Math.cos(rad);
  const sinK = Math.sin(rad);

  const { widthM, depthM, gridCols, gridRows, rgbColors, coverageMask } = terrain;
  const maxC = gridCols - 1;
  const maxR = gridRows - 1;

  for (let py = 0; py < h; py++) {
    const v = vMin + (py / Math.max(1, h - 1)) * vSpan;
    const localRz = (v - 0.5) * 2 * halfFootprintZ;
    for (let px = 0; px < w; px++) {
      const u = uMin + (px / Math.max(1, w - 1)) * uSpan;
      const outIdx = (py * w + px) * 4;
      if (u < 0 || u > 1 || v < 0 || v > 1) {
        data[outIdx] = 10;
        data[outIdx + 1] = 14;
        data[outIdx + 2] = 20;
        data[outIdx + 3] = 255;
        continue;
      }

      const localRx = (u - 0.5) * 2 * halfFootprintX;
      const wx = img.localX + localRx * cosK - localRz * sinK;
      const wz = img.localZ + localRx * sinK + localRz * cosK;

      const fx = Math.max(0, Math.min(maxC, ((wx + widthM / 2) / widthM) * maxC));
      const fz = Math.max(0, Math.min(maxR, ((wz + depthM / 2) / depthM) * maxR));
      const c0 = Math.min(maxC - 1, Math.floor(fx));
      const r0 = Math.min(maxR - 1, Math.floor(fz));
      const idx = r0 * gridCols + c0;

      if (coverageMask && !coverageMask[idx]) {
        data[outIdx] = 14;
        data[outIdx + 1] = 18;
        data[outIdx + 2] = 26;
        data[outIdx + 3] = 255;
        continue;
      }

      data[outIdx] = rgbColors[idx * 3];
      data[outIdx + 1] = rgbColors[idx * 3 + 1];
      data[outIdx + 2] = rgbColors[idx * 3 + 2];
      data[outIdx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

/**
 * Generates an HTMLCanvasElement containing the reconstructed high-res 2D True Orthomosaic
 * or DSM/Hillshade, respecting true alpha transparency outside reconstructed drone coverage.
 */
export function renderOrthomosaicCanvas(
  terrain: TerrainDataset,
  mode: 'rgb' | 'dsm' | 'hillshade',
  width = 1024,
  height = 854
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return canvas;

  // Use the real Step 3 high-resolution orthorectified RGBA buffer directly for RGB mode!
  if (mode === 'rgb' && terrain.orthoRgba && terrain.orthoWidth && terrain.orthoHeight) {
    const srcCanvas = document.createElement('canvas');
    srcCanvas.width = terrain.orthoWidth;
    srcCanvas.height = terrain.orthoHeight;
    const srcCtx = srcCanvas.getContext('2d');
    if (srcCtx) {
      const srcImg = new ImageData(
        new Uint8ClampedArray(terrain.orthoRgba),
        terrain.orthoWidth,
        terrain.orthoHeight
      );
      srcCtx.putImageData(srcImg, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(srcCanvas, 0, 0, width, height);
      return canvas;
    }
  }

  const imgData = ctx.createImageData(width, height);
  const data = imgData.data;
  const { gridCols, gridRows, rgbColors, elevations, coverageMask, minElevM, maxElevM } = terrain;
  const elevSpan = Math.max(0.01, maxElevM - minElevM);

  for (let py = 0; py < height; py++) {
    const fy = (py / Math.max(1, height - 1)) * (gridRows - 1);
    const r0 = Math.floor(fy);
    const r1 = Math.min(gridRows - 1, r0 + 1);
    const ty = fy - r0;

    for (let px = 0; px < width; px++) {
      const fx = (px / Math.max(1, width - 1)) * (gridCols - 1);
      const c0 = Math.floor(fx);
      const c1 = Math.min(gridCols - 1, c0 + 1);
      const tx = fx - c0;

      const i00 = r0 * gridCols + c0;
      const i10 = r0 * gridCols + c1;
      const i01 = r1 * gridCols + c0;
      const i11 = r1 * gridCols + c1;

      const outIdx = (py * width + px) * 4;

      if (coverageMask) {
        const cov =
          (coverageMask[i00] * (1 - tx) + coverageMask[i10] * tx) * (1 - ty) +
          (coverageMask[i01] * (1 - tx) + coverageMask[i11] * tx) * ty;
        if (cov < 0.35) {
          data[outIdx] = 0;
          data[outIdx + 1] = 0;
          data[outIdx + 2] = 0;
          data[outIdx + 3] = 0;
          continue;
        }
      }

      const hVal =
        (elevations[i00] * (1 - tx) + elevations[i10] * tx) * (1 - ty) +
        (elevations[i01] * (1 - tx) + elevations[i11] * tx) * ty;

      // Directional hillshade
      const hL = elevations[r0 * gridCols + Math.max(0, c0 - 1)];
      const hR = elevations[r0 * gridCols + Math.min(gridCols - 1, c0 + 1)];
      const hU = elevations[Math.max(0, r0 - 1) * gridCols + c0];
      const hD = elevations[Math.min(gridRows - 1, r0 + 1) * gridCols + c0];
      const shade = Math.max(0.58, Math.min(1.22, 0.96 + (hL - hR) * 0.18 + (hU - hD) * 0.18));

      let r = 0;
      let g = 0;
      let b = 0;

      if (mode === 'rgb') {
        const cr =
          (rgbColors[i00 * 3] * (1 - tx) + rgbColors[i10 * 3] * tx) * (1 - ty) +
          (rgbColors[i01 * 3] * (1 - tx) + rgbColors[i11 * 3] * tx) * ty;
        const cg =
          (rgbColors[i00 * 3 + 1] * (1 - tx) + rgbColors[i10 * 3 + 1] * tx) * (1 - ty) +
          (rgbColors[i01 * 3 + 1] * (1 - tx) + rgbColors[i11 * 3 + 1] * tx) * ty;
        const cb =
          (rgbColors[i00 * 3 + 2] * (1 - tx) + rgbColors[i10 * 3 + 2] * tx) * (1 - ty) +
          (rgbColors[i01 * 3 + 2] * (1 - tx) + rgbColors[i11 * 3 + 2] * tx) * ty;
        r = Math.min(255, Math.round(cr));
        g = Math.min(255, Math.round(cg));
        b = Math.min(255, Math.round(cb));
      } else if (mode === 'dsm') {
        const t = Math.max(0, Math.min(1, (hVal - minElevM) / elevSpan));
        const [rr, gg, bb] = hypsometricColor(t);
        r = Math.min(255, Math.round(rr * (0.76 + 0.24 * shade)));
        g = Math.min(255, Math.round(gg * (0.76 + 0.24 * shade)));
        b = Math.min(255, Math.round(bb * (0.76 + 0.24 * shade)));
      } else {
        const lum = Math.max(0, Math.min(255, Math.round(145 * shade)));
        r = lum;
        g = lum;
        b = Math.min(255, Math.round(lum * 1.04));
      }

      data[outIdx] = r;
      data[outIdx + 1] = g;
      data[outIdx + 2] = b;
      data[outIdx + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return canvas;
}

export function hypsometricColor(t: number): [number, number, number] {
  const stops: [number, number, number, number][] = [
    [0.0, 30, 58, 138],
    [0.25, 13, 148, 136],
    [0.5, 132, 169, 92],
    [0.75, 217, 146, 54],
    [1.0, 226, 232, 240],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, r0, g0, b0] = stops[i];
    const [t1, r1, g1, b1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const f = (t - t0) / (t1 - t0);
      return [
        Math.round(r0 + (r1 - r0) * f),
        Math.round(g0 + (g1 - g0) * f),
        Math.round(b0 + (b1 - b0) * f),
      ];
    }
  }
  return [226, 232, 240];
}
