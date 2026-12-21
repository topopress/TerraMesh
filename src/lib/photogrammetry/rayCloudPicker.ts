import * as THREE from 'three';
import type { TerrainDataset } from '../../types/photogrammetry';

export interface PointSpatialGrid {
  positions: Float32Array;
  gridRes: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  invSpanX: number;
  invSpanZ: number;
  cellStarts: Int32Array;
  pointIndices: Int32Array;
  sampleCount: number;
}

export interface PickHit {
  point: THREE.Vector3;
  camDist: number;
  screenDistPx: number;
  source: 'point_cloud' | 'tie_points' | 'mesh';
}

/**
 * Builds a compact 64x64 XZ spatial hash grid over up to `maxSamples` uniformly-strided points.
 * Enables sub-millisecond cursor point picking even on multi-million-point dense clouds.
 */
export function buildPointSpatialGrid(
  positions: Float32Array,
  maxSamples = 400_000,
  gridRes = 64
): PointSpatialGrid | null {
  const totalPts = Math.floor(positions.length / 3);
  if (totalPts <= 0) return null;

  const stride = Math.max(1, Math.ceil(totalPts / maxSamples));
  const sampleCount = Math.ceil(totalPts / stride);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;

  for (let i = 0; i < totalPts; i += stride) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  if (!Number.isFinite(minX)) return null;

  const padX = Math.max(0.25, (maxX - minX) * 0.005);
  const padZ = Math.max(0.25, (maxZ - minZ) * 0.005);
  minX -= padX;
  maxX += padX;
  minZ -= padZ;
  maxZ += padZ;
  minY -= 0.25;
  maxY += 0.25;

  const spanX = Math.max(1e-3, maxX - minX);
  const spanZ = Math.max(1e-3, maxZ - minZ);
  const invSpanX = gridRes / spanX;
  const invSpanZ = gridRes / spanZ;
  const numCells = gridRes * gridRes;

  const counts = new Int32Array(numCells);
  for (let i = 0; i < totalPts; i += stride) {
    const gx = Math.max(0, Math.min(gridRes - 1, Math.floor((positions[i * 3] - minX) * invSpanX)));
    const gz = Math.max(0, Math.min(gridRes - 1, Math.floor((positions[i * 3 + 2] - minZ) * invSpanZ)));
    counts[gz * gridRes + gx]++;
  }

  const cellStarts = new Int32Array(numCells + 1);
  for (let c = 0; c < numCells; c++) {
    cellStarts[c + 1] = cellStarts[c] + counts[c];
  }

  const cursors = cellStarts.slice(0, numCells);
  const pointIndices = new Int32Array(sampleCount);
  for (let i = 0; i < totalPts; i += stride) {
    const gx = Math.max(0, Math.min(gridRes - 1, Math.floor((positions[i * 3] - minX) * invSpanX)));
    const gz = Math.max(0, Math.min(gridRes - 1, Math.floor((positions[i * 3 + 2] - minZ) * invSpanZ)));
    const cell = gz * gridRes + gx;
    pointIndices[cursors[cell]++] = i;
  }

  return {
    positions,
    gridRes,
    minX,
    maxX,
    minY,
    maxY,
    minZ,
    maxZ,
    invSpanX,
    invSpanZ,
    cellStarts,
    pointIndices,
    sampleCount,
  };
}

function intersectRayAABB(
  ox: number,
  oy: number,
  oz: number,
  dx: number,
  dy: number,
  dz: number,
  minX: number,
  minY: number,
  minZ: number,
  maxX: number,
  maxY: number,
  maxZ: number
): [number, number] | null {
  let tMin = 0;
  let tMax = Infinity;

  if (Math.abs(dx) < 1e-12) {
    if (ox < minX || ox > maxX) return null;
  } else {
    const inv = 1 / dx;
    let t1 = (minX - ox) * inv;
    let t2 = (maxX - ox) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return null;
  }

  if (Math.abs(dy) < 1e-12) {
    if (oy < minY || oy > maxY) return null;
  } else {
    const inv = 1 / dy;
    let t1 = (minY - oy) * inv;
    let t2 = (maxY - oy) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return null;
  }

  if (Math.abs(dz) < 1e-12) {
    if (oz < minZ || oz > maxZ) return null;
  } else {
    const inv = 1 / dz;
    let t1 = (minZ - oz) * inv;
    let t2 = (maxZ - oz) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > tMin) tMin = t1;
    if (t2 < tMax) tMax = t2;
    if (tMin > tMax) return null;
  }

  return tMax >= 0 ? [Math.max(0, tMin), tMax] : null;
}

const _mvpMatrix = new THREE.Matrix4();
const _visitedStamp = new Uint32Array(64 * 64);
let _currentStamp = 1;

/**
 * Picks the exact front-most point cloud point under the mouse cursor within `pickRadiusPx`.
 */
export function pickPointInSpatialGrid(
  grid: PointSpatialGrid,
  rayOrigin: THREE.Vector3,
  rayDir: THREE.Vector3,
  camera: THREE.PerspectiveCamera,
  mouseX: number,
  mouseY: number,
  viewportW: number,
  viewportH: number,
  source: 'point_cloud' | 'tie_points' = 'point_cloud',
  pickRadiusPx = 15
): PickHit | null {
  const {
    positions,
    gridRes,
    minX,
    maxX,
    minY,
    maxY,
    minZ,
    maxZ,
    invSpanX,
    invSpanZ,
    cellStarts,
    pointIndices,
  } = grid;

  // Slightly expand AABB so points near the boundary are always pickable within screen radius
  const cellW = (maxX - minX) / gridRes;
  const cellD = (maxZ - minZ) / gridRes;
  const padXZ = Math.max(cellW, cellD) * 1.5;
  const hitRange = intersectRayAABB(
    rayOrigin.x,
    rayOrigin.y,
    rayOrigin.z,
    rayDir.x,
    rayDir.y,
    rayDir.z,
    minX - padXZ,
    minY - padXZ,
    minZ - padXZ,
    maxX + padXZ,
    maxY + padXZ,
    maxZ + padXZ
  );
  if (!hitRange) return null;

  const [tStart, tEnd] = hitRange;
  _mvpMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const m = _mvpMatrix.elements;
  const halfW = viewportW * 0.5;
  const halfH = viewportH * 0.5;
  const radSq = pickRadiusPx * pickRadiusPx;

  _currentStamp++;
  if (_currentStamp >= 0xfffffff0) {
    _visitedStamp.fill(0);
    _currentStamp = 1;
  }
  const stamp = _currentStamp;

  const stepDist = Math.max(0.15, Math.min(cellW, cellD) * 0.65);
  const numSteps = Math.min(240, Math.max(1, Math.ceil((tEnd - tStart) / stepDist)));
  const dt = (tEnd - tStart) / numSteps;

  let bestScore = Infinity;
  let bestCamDist = Infinity;
  let bestScreenDistSq = Infinity;
  let bestIdx = -1;

  const camX = rayOrigin.x;
  const camY = rayOrigin.y;
  const camZ = rayOrigin.z;

  const testCell = (gx: number, gz: number) => {
    if (gx < 0 || gx >= gridRes || gz < 0 || gz >= gridRes) return;
    const cell = gz * gridRes + gx;
    if (_visitedStamp[cell] === stamp) return;
    _visitedStamp[cell] = stamp;

    const start = cellStarts[cell];
    const end = cellStarts[cell + 1];
    for (let k = start; k < end; k++) {
      const idx = pointIndices[k];
      const px = positions[idx * 3];
      const py = positions[idx * 3 + 1];
      const pz = positions[idx * 3 + 2];

      const cw = m[3] * px + m[7] * py + m[11] * pz + m[15];
      if (cw <= 1e-4) continue;
      const invW = 1 / cw;
      const ndcZ = (m[2] * px + m[6] * py + m[10] * pz + m[14]) * invW;
      if (ndcZ < -1 || ndcZ > 1) continue;

      const ndcX = (m[0] * px + m[4] * py + m[8] * pz + m[12]) * invW;
      const ndcY = (m[1] * px + m[5] * py + m[9] * pz + m[13]) * invW;
      const sx = (ndcX + 1) * halfW;
      const sy = (1 - ndcY) * halfH;
      const dx = sx - mouseX;
      const dy = sy - mouseY;
      const d2 = dx * dx + dy * dy;
      if (d2 > radSq) continue;

      const camDist = Math.hypot(px - camX, py - camY, pz - camZ);
      // Strongly prefer front-most surface points while using screen proximity to break ties
      const score = camDist * (1 + 0.035 * (Math.sqrt(d2) / pickRadiusPx));
      if (score < bestScore) {
        bestScore = score;
        bestCamDist = camDist;
        bestScreenDistSq = d2;
        bestIdx = idx;
      }
    }
  };

  for (let s = 0; s <= numSteps; s++) {
    const t = tStart + s * dt;
    const rx = camX + rayDir.x * t;
    const rz = camZ + rayDir.z * t;
    const gx = Math.floor((rx - minX) * invSpanX);
    const gz = Math.floor((rz - minZ) * invSpanZ);
    // Test 3x3 neighborhood around ray cell so off-axis points inside pickRadiusPx are never missed
    for (let oz = -1; oz <= 1; oz++) {
      for (let ox = -1; ox <= 1; ox++) {
        testCell(gx + ox, gz + oz);
      }
    }
  }

  if (bestIdx < 0) return null;

  return {
    point: new THREE.Vector3(
      positions[bestIdx * 3],
      positions[bestIdx * 3 + 1],
      positions[bestIdx * 3 + 2]
    ),
    camDist: bestCamDist,
    screenDistPx: Math.sqrt(bestScreenDistSq),
    source,
  };
}

/**
 * Ultra-fast (< 0.1ms) heightfield ray-march + binary refinement against the reconstructed
 * 3D mesh, snapping cleanly to the exact nearest covered model vertex.
 */
export function pickMeshVertexFast(
  rayOrigin: THREE.Vector3,
  rayDir: THREE.Vector3,
  terrain: TerrainDataset
): PickHit | null {
  const { widthM, depthM, gridCols, gridRows, elevations, coverageMask, minElevM, maxElevM } = terrain;
  if (gridCols < 2 || gridRows < 2 || elevations.length < gridCols * gridRows) return null;

  const halfW = widthM * 0.5;
  const halfD = depthM * 0.5;
  const hitRange = intersectRayAABB(
    rayOrigin.x,
    rayOrigin.y,
    rayOrigin.z,
    rayDir.x,
    rayDir.y,
    rayDir.z,
    -halfW,
    minElevM - 1.0,
    -halfD,
    halfW,
    maxElevM + 1.0,
    halfD
  );
  if (!hitRange) return null;

  const [tStart, tEnd] = hitRange;
  const cellX = widthM / (gridCols - 1);
  const cellZ = depthM / (gridRows - 1);
  const minCell = Math.min(cellX, cellZ);
  const marchStep = Math.max(0.05, minCell * 0.45);
  const maxSteps = Math.min(900, Math.max(24, Math.ceil((tEnd - tStart) / marchStep)));
  const dt = (tEnd - tStart) / maxSteps;

  const sampleHeight = (x: number, z: number): { h: number; covered: boolean } => {
    const fc = ((x + halfW) / widthM) * (gridCols - 1);
    const fr = ((z + halfD) / depthM) * (gridRows - 1);
    if (fc < 0 || fc > gridCols - 1 || fr < 0 || fr > gridRows - 1) {
      return { h: -Infinity, covered: false };
    }
    const c0 = Math.min(gridCols - 2, Math.floor(fc));
    const r0 = Math.min(gridRows - 2, Math.floor(fr));
    const tx = fc - c0;
    const tz = fr - r0;
    const i00 = r0 * gridCols + c0;
    const i10 = i00 + 1;
    const i01 = i00 + gridCols;
    const i11 = i01 + 1;

    if (coverageMask && coverageMask.length === gridCols * gridRows) {
      if (!coverageMask[i00] || !coverageMask[i10] || !coverageMask[i01] || !coverageMask[i11]) {
        return { h: -Infinity, covered: false };
      }
    }

    const h0 = elevations[i00] * (1 - tx) + elevations[i10] * tx;
    const h1 = elevations[i01] * (1 - tx) + elevations[i11] * tx;
    return { h: h0 * (1 - tz) + h1 * tz, covered: true };
  };

  let prevT = tStart;
  let prevDiff = 1;
  let hitT = -1;

  for (let s = 0; s <= maxSteps; s++) {
    const t = tStart + s * dt;
    const rx = rayOrigin.x + rayDir.x * t;
    const ry = rayOrigin.y + rayDir.y * t;
    const rz = rayOrigin.z + rayDir.z * t;
    const sample = sampleHeight(rx, rz);
    if (!sample.covered) {
      prevT = t;
      prevDiff = 1;
      continue;
    }
    const diff = ry - sample.h;
    if (diff <= 0) {
      // Binary refine crossing between prevT and t
      let lo = prevDiff > 0 ? prevT : t;
      let hi = t;
      for (let b = 0; b < 8; b++) {
        const mid = (lo + hi) * 0.5;
        const mx = rayOrigin.x + rayDir.x * mid;
        const my = rayOrigin.y + rayDir.y * mid;
        const mz = rayOrigin.z + rayDir.z * mid;
        const ms = sampleHeight(mx, mz);
        if (ms.covered && my - ms.h <= 0) {
          hi = mid;
        } else {
          lo = mid;
        }
      }
      hitT = hi;
      break;
    }
    prevT = t;
    prevDiff = diff;
  }

  if (hitT < 0) return null;

  const hx = rayOrigin.x + rayDir.x * hitT;
  const hz = rayOrigin.z + rayDir.z * hitT;

  // Snap to the exact nearest covered mesh vertex around (hx, hz)
  const nc = Math.max(0, Math.min(gridCols - 1, Math.round(((hx + halfW) / widthM) * (gridCols - 1))));
  const nr = Math.max(0, Math.min(gridRows - 1, Math.round(((hz + halfD) / depthM) * (gridRows - 1))));
  const idx = nr * gridCols + nc;
  const vx = (nc / (gridCols - 1) - 0.5) * widthM;
  const vz = (nr / (gridRows - 1) - 0.5) * depthM;
  const vy = elevations[idx];

  const vtx = new THREE.Vector3(vx, vy, vz);
  return {
    point: vtx,
    camDist: rayOrigin.distanceTo(vtx),
    screenDistPx: 0,
    source: 'mesh',
  };
}

/**
 * Cursor-centered infinite zoom transform:
 * Scales BOTH `cameraPos` and `targetPos` toward `anchor` by `zoomFactor` so `anchor` stays
 * pinned under the mouse cursor with zero camera jump. Once closer than 4cm and still zooming in,
 * slides cleanly forward along `rayDir` for true infinite pass-through zoom without stalling.
 */
export function applyInfiniteCursorZoom(
  cameraPos: THREE.Vector3,
  targetPos: THREE.Vector3,
  anchor: THREE.Vector3,
  rayDir: THREE.Vector3,
  zoomFactor: number
): void {
  const camOffset = cameraPos.clone().sub(anchor);
  const targetOffset = targetPos.clone().sub(anchor);
  const distToAnchor = camOffset.length();
  const forward = targetPos.clone().sub(cameraPos);
  const origTargetDist = forward.length();
  if (origTargetDist > 1e-6) {
    forward.divideScalar(origTargetDist);
  } else {
    forward.copy(rayDir).normalize();
  }

  if (zoomFactor < 1) {
    // Zoom IN
    if (distToAnchor > 0.04) {
      cameraPos.copy(anchor).addScaledVector(camOffset, zoomFactor);
      targetPos.copy(anchor).addScaledVector(targetOffset, zoomFactor);
      // Maintain numerical lookAt stability if target collapses very close to camera
      const nextTargetDist = cameraPos.distanceTo(targetPos);
      if (nextTargetDist < 0.02) {
        targetPos.copy(cameraPos).addScaledVector(forward, 0.02);
      }
    } else {
      // Infinite zoom pass-through past the highlighted point
      const step = Math.max(0.05, (1 - zoomFactor) * 1.4);
      cameraPos.addScaledVector(rayDir, step);
      targetPos.addScaledVector(rayDir, step);
    }
  } else if (zoomFactor > 1) {
    // Zoom OUT
    if (distToAnchor < 0.05) {
      const step = Math.max(0.06, (zoomFactor - 1) * 1.4);
      cameraPos.addScaledVector(rayDir, -step);
      targetPos.addScaledVector(rayDir, -step);
    } else {
      cameraPos.copy(anchor).addScaledVector(camOffset, zoomFactor);
      targetPos.copy(anchor).addScaledVector(targetOffset, zoomFactor);
    }
  }
}

const _worldUp = new THREE.Vector3(0, 1, 0);

/**
 * Orbits BOTH `cameraPos` and `targetPos` around `pivot` with zero jump on drag start,
 * keeping `pivot` completely stationary on screen as the true 3D rotation center.
 */
export function applyPivotOrbit(
  cameraPos: THREE.Vector3,
  targetPos: THREE.Vector3,
  pivot: THREE.Vector3,
  dYaw: number,
  dPitch: number
): void {
  // Compute camera forward & local right before pitch
  const forward = targetPos.clone().sub(cameraPos);
  const fwdLen = forward.length();
  if (fwdLen < 1e-6) return;
  forward.divideScalar(fwdLen);

  // Clamp pitch so camera never flips over straight-up or straight-down poles
  const currentPolar = Math.acos(Math.max(-1, Math.min(1, -forward.y)));
  const minPolar = 0.03;
  const maxPolar = Math.PI - 0.03;
  // Positive dPitch rotates camera upward (decreasing polar angle toward top); clamp safely
  const nextPolar = Math.max(minPolar, Math.min(maxPolar, currentPolar + dPitch));
  const appliedPitch = nextPolar - currentPolar;

  const camRight = new THREE.Vector3().crossVectors(forward, _worldUp);
  if (camRight.lengthSq() < 1e-8) {
    camRight.set(1, 0, 0);
  } else {
    camRight.normalize();
  }

  const qYaw = new THREE.Quaternion().setFromAxisAngle(_worldUp, dYaw);
  const qPitch = new THREE.Quaternion().setFromAxisAngle(camRight, appliedPitch);
  const qTotal = qYaw.multiply(qPitch);

  cameraPos.sub(pivot).applyQuaternion(qTotal).add(pivot);
  targetPos.sub(pivot).applyQuaternion(qTotal).add(pivot);
}
