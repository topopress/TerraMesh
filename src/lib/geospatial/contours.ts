import type { ContourLine, ContourSettings, TerrainDataset, UnitSystem } from '../../types/photogrammetry';
import { METERS_TO_US_FT } from './crsDatabase';
import { isCellCovered, sampleTerrainElevation } from './terrainEngine';

interface Segment {
  x1: number;
  z1: number;
  x2: number;
  z2: number;
}

/**
 * Extracts real iso-elevation contour polylines using Marching Squares at the user's
 * specified contour interval and grid resolution, snapped cleanly to exact multiples
 * in the active project unit system (US Survey Feet or Meters) relative to baseElevationM,
 * restricted to cells covered by reconstructed photogrammetry imagery.
 */
export function generateContours(
  terrain: TerrainDataset,
  settings: ContourSettings,
  unitSystem: UnitSystem = 'metric'
): ContourLine[] {
  if (!terrain.hasReconstructedSurface) {
    return [];
  }

  const isFeet = unitSystem === 'us_ft';
  const intervalM = Math.max(0.05, settings.intervalM);
  const resolution = Math.max(0.25, Math.min(25, settings.resolutionM));
  const majorEvery = Math.max(1, Math.round(settings.majorIndexEvery));
  const baseElevM = settings.baseElevationM ?? 0;

  const cols = Math.max(8, Math.min(260, Math.round(terrain.widthM / resolution) + 1));
  const rows = Math.max(8, Math.min(260, Math.round(terrain.depthM / resolution) + 1));

  const grid = new Float32Array(cols * rows);
  const valid = new Uint8Array(cols * rows);
  const xs = new Float32Array(cols);
  const zs = new Float32Array(rows);

  for (let c = 0; c < cols; c++) {
    xs[c] = -terrain.widthM / 2 + (c / (cols - 1)) * terrain.widthM;
  }
  for (let r = 0; r < rows; r++) {
    zs[r] = -terrain.depthM / 2 + (r / (rows - 1)) * terrain.depthM;
  }

  let minAbs = Infinity;
  let maxAbs = -Infinity;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      if (!isCellCovered(terrain, xs[c], zs[r])) {
        valid[idx] = 0;
        continue;
      }
      valid[idx] = 1;
      const h = terrain.baseElevationM + sampleTerrainElevation(terrain, xs[c], zs[r]);
      grid[idx] = h;
      if (h < minAbs) minAbs = h;
      if (h > maxAbs) maxAbs = h;
    }
  }

  if (!Number.isFinite(minAbs) || !Number.isFinite(maxAbs) || maxAbs - minAbs < intervalM * 0.5) {
    return [];
  }

  // Step contour levels cleanly in the project's active unit system (US Survey Feet or Meters)
  const scaleToUnit = isFeet ? METERS_TO_US_FT : 1;
  const intervalUnit = Math.max(0.1, Number((intervalM * scaleToUnit).toFixed(4)));
  const baseUnit = baseElevM * scaleToUnit;
  const minUnit = minAbs * scaleToUnit;
  const maxUnit = maxAbs * scaleToUnit;

  const startStepIdx = Math.ceil((minUnit - baseUnit) / intervalUnit);
  const endStepIdx = Math.floor((maxUnit - baseUnit) / intervalUnit);
  const contours: ContourLine[] = [];

  for (let stepIdx = startStepIdx; stepIdx <= endStepIdx; stepIdx++) {
    const levelUnit = baseUnit + stepIdx * intervalUnit;
    const levelRounded = Number((levelUnit / scaleToUnit).toFixed(6));
    const isMajor = ((stepIdx % majorEvery) + majorEvery) % majorEvery === 0;

    const segments: Segment[] = [];

    for (let r = 0; r < rows - 1; r++) {
      const z0 = zs[r];
      const z1 = zs[r + 1];
      for (let c = 0; c < cols - 1; c++) {
        const i0 = r * cols + c;
        const i1 = r * cols + (c + 1);
        const i2 = (r + 1) * cols + (c + 1);
        const i3 = (r + 1) * cols + c;
        if (!valid[i0] || !valid[i1] || !valid[i2] || !valid[i3]) continue;

        const x0 = xs[c];
        const x1 = xs[c + 1];

        const v0 = grid[i0]; // TL
        const v1 = grid[i1]; // TR
        const v2 = grid[i2]; // BR
        const v3 = grid[i3]; // BL

        let mask = 0;
        if (v0 >= levelRounded) mask |= 8;
        if (v1 >= levelRounded) mask |= 4;
        if (v2 >= levelRounded) mask |= 2;
        if (v3 >= levelRounded) mask |= 1;

        if (mask === 0 || mask === 15) continue;

        const interp = (a: number, b: number) => {
          const denom = b - a;
          if (Math.abs(denom) < 1e-7) return 0.5;
          return Math.max(0, Math.min(1, (levelRounded - a) / denom));
        };

        // Edge points: Top (0), Right (1), Bottom (2), Left (3)
        const top = { x: x0 + interp(v0, v1) * (x1 - x0), z: z0 };
        const right = { x: x1, z: z0 + interp(v1, v2) * (z1 - z0) };
        const bottom = { x: x0 + interp(v3, v2) * (x1 - x0), z: z1 };
        const left = { x: x0, z: z0 + interp(v0, v3) * (z1 - z0) };

        const addSeg = (p: { x: number; z: number }, q: { x: number; z: number }) => {
          segments.push({ x1: p.x, z1: p.z, x2: q.x, z2: q.z });
        };

        switch (mask) {
          case 1:
          case 14:
            addSeg(left, bottom);
            break;
          case 2:
          case 13:
            addSeg(bottom, right);
            break;
          case 3:
          case 12:
            addSeg(left, right);
            break;
          case 4:
          case 11:
            addSeg(top, right);
            break;
          case 5: {
            const center = (v0 + v1 + v2 + v3) * 0.25;
            if (center >= levelRounded) {
              addSeg(left, top);
              addSeg(bottom, right);
            } else {
              addSeg(left, bottom);
              addSeg(top, right);
            }
            break;
          }
          case 6:
          case 9:
            addSeg(top, bottom);
            break;
          case 7:
          case 8:
            addSeg(left, top);
            break;
          case 10: {
            const center = (v0 + v1 + v2 + v3) * 0.25;
            if (center >= levelRounded) {
              addSeg(left, bottom);
              addSeg(top, right);
            } else {
              addSeg(left, top);
              addSeg(bottom, right);
            }
            break;
          }
        }
      }
    }

    // Chain adjacent segments into continuous polylines
    const polylines = chainSegments(segments);
    for (const poly of polylines) {
      if (poly.length < Math.max(2, settings.minVertices)) continue;
      const smoothed = smoothPolyline(poly, settings.smoothingPasses);
      contours.push({
        elevationM: levelRounded,
        isMajor,
        points: smoothed,
      });
    }
  }

  return contours;
}

function keyPt(x: number, z: number): string {
  return `${Math.round(x * 100)},${Math.round(z * 100)}`;
}

function chainSegments(segments: Segment[]): { x: number; z: number }[][] {
  if (segments.length === 0) return [];
  const adj = new Map<string, number[]>();

  const register = (k: string, idx: number) => {
    const arr = adj.get(k);
    if (arr) arr.push(idx);
    else adj.set(k, [idx]);
  };

  for (let i = 0; i < segments.length; i++) {
    const s = segments[i];
    register(keyPt(s.x1, s.z1), i);
    register(keyPt(s.x2, s.z2), i);
  }

  const used = new Uint8Array(segments.length);
  const chains: { x: number; z: number }[][] = [];

  for (let i = 0; i < segments.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    const s = segments[i];
    const chain: { x: number; z: number }[] = [
      { x: s.x1, z: s.z1 },
      { x: s.x2, z: s.z2 },
    ];

    // Extend forward
    let growing = true;
    while (growing) {
      growing = false;
      const tail = chain[chain.length - 1];
      const candidates = adj.get(keyPt(tail.x, tail.z));
      if (!candidates) break;
      for (const ci of candidates) {
        if (used[ci]) continue;
        used[ci] = 1;
        const ns = segments[ci];
        const kTail = keyPt(tail.x, tail.z);
        if (keyPt(ns.x1, ns.z1) === kTail) {
          chain.push({ x: ns.x2, z: ns.z2 });
        } else {
          chain.push({ x: ns.x1, z: ns.z1 });
        }
        growing = true;
        break;
      }
    }

    // Extend backward
    growing = true;
    while (growing) {
      growing = false;
      const head = chain[0];
      const candidates = adj.get(keyPt(head.x, head.z));
      if (!candidates) break;
      for (const ci of candidates) {
        if (used[ci]) continue;
        used[ci] = 1;
        const ns = segments[ci];
        const kHead = keyPt(head.x, head.z);
        if (keyPt(ns.x1, ns.z1) === kHead) {
          chain.unshift({ x: ns.x2, z: ns.z2 });
        } else {
          chain.unshift({ x: ns.x1, z: ns.z1 });
        }
        growing = true;
        break;
      }
    }

    chains.push(chain);
  }

  return chains;
}

function smoothPolyline(
  pts: { x: number; z: number }[],
  passes: number
): { x: number; z: number }[] {
  let current = pts;
  const closed =
    pts.length > 3 &&
    Math.hypot(pts[0].x - pts[pts.length - 1].x, pts[0].z - pts[pts.length - 1].z) < 0.05;

  for (let p = 0; p < Math.min(3, passes); p++) {
    if (current.length < 3) break;
    const next: { x: number; z: number }[] = [];
    for (let i = 0; i < current.length; i++) {
      if (!closed && (i === 0 || i === current.length - 1)) {
        next.push(current[i]);
        continue;
      }
      const prev = current[(i - 1 + current.length) % current.length];
      const curr = current[i];
      const nxt = current[(i + 1) % current.length];
      next.push({
        x: prev.x * 0.22 + curr.x * 0.56 + nxt.x * 0.22,
        z: prev.z * 0.22 + curr.z * 0.56 + nxt.z * 0.22,
      });
    }
    current = next;
  }
  return current;
}
