import type {
  MeasurementItem,
  SurveyPoint3D,
  TerrainDataset,
  VolumeBasePlane,
} from '../../types/photogrammetry';
import { sampleTerrainElevation } from './terrainEngine';

function pointInPolygon2D(x: number, z: number, poly: SurveyPoint3D[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x;
    const zi = poly[i].z;
    const xj = poly[j].x;
    const zj = poly[j].z;
    const intersect = zi > z !== zj > z && x < ((xj - xi) * (z - zi)) / (zj - zi + 1e-12) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Fits a least-squares best-fit plane (y = a*x + b*z + c) to the boundary vertices
 * for the "Triangulated / Best-Fit Base Plane" volume mode.
 */
function fitBasePlane(points: SurveyPoint3D[]): (x: number, z: number) => number {
  const n = points.length;
  if (n < 3) {
    const avgY = points.reduce((s, p) => s + p.y, 0) / Math.max(1, n);
    return () => avgY;
  }

  // Solve 3x3 normal equations for y = a*x + b*z + c
  let sXX = 0,
    sXZ = 0,
    sX = 0,
    sZZ = 0,
    sZ = 0,
    sXY = 0,
    sZY = 0,
    sY = 0;

  for (const p of points) {
    sXX += p.x * p.x;
    sXZ += p.x * p.z;
    sX += p.x;
    sZZ += p.z * p.z;
    sZ += p.z;
    sXY += p.x * p.y;
    sZY += p.z * p.y;
    sY += p.y;
  }

  const m = [
    [sXX, sXZ, sX, sXY],
    [sXZ, sZZ, sZ, sZY],
    [sX, sZ, n, sY],
  ];

  // Gaussian elimination
  for (let i = 0; i < 3; i++) {
    let pivot = i;
    for (let j = i + 1; j < 3; j++) {
      if (Math.abs(m[j][i]) > Math.abs(m[pivot][i])) pivot = j;
    }
    [m[i], m[pivot]] = [m[pivot], m[i]];
    const diag = m[i][i];
    if (Math.abs(diag) < 1e-9) {
      const meanY = sY / n;
      return () => meanY;
    }
    for (let k = i; k < 4; k++) m[i][k] /= diag;
    for (let j = 0; j < 3; j++) {
      if (j === i) continue;
      const factor = m[j][i];
      for (let k = i; k < 4; k++) m[j][k] -= factor * m[i][k];
    }
  }

  const a = m[0][3];
  const b = m[1][3];
  const c = m[2][3];
  return (x: number, z: number) => a * x + b * z + c;
}

/**
 * Computes exact 2D/3D polyline distance, grade %, 2D/3D surface area, perimeter,
 * and numerical Cut/Fill/Net stockpile volume over the actual 3D terrain mesh!
 */
export function computeMeasurementMetrics(
  item: Pick<MeasurementItem, 'type' | 'points' | 'basePlane' | 'customBaseElevationM'>,
  terrain: TerrainDataset
): Omit<MeasurementItem, 'id' | 'name' | 'type' | 'points' | 'color' | 'basePlane' | 'customBaseElevationM'> {
  const pts = item.points;
  let distance2DM = 0;
  let distance3DM = 0;

  for (let i = 1; i < pts.length; i++) {
    const dx = pts[i].x - pts[i - 1].x;
    const dy = pts[i].y - pts[i - 1].y;
    const dz = pts[i].z - pts[i - 1].z;
    distance2DM += Math.hypot(dx, dz);
    distance3DM += Math.hypot(dx, dy, dz);
  }

  const elevationDeltaM = pts.length >= 2 ? pts[pts.length - 1].y - pts[0].y : 0;
  const gradePct = distance2DM > 0.001 ? (elevationDeltaM / distance2DM) * 100 : 0;

  let perimeterM = distance2DM;
  let area2DM2 = 0;
  let area3DM2 = 0;
  let cutVolumeM3 = 0;
  let fillVolumeM3 = 0;
  let netVolumeM3 = 0;
  let baseElevationUsedM = terrain.baseElevationM;

  if ((item.type === 'area' || item.type === 'volume') && pts.length >= 3) {
    // Close perimeter
    const last = pts[pts.length - 1];
    const first = pts[0];
    perimeterM = distance2DM + Math.hypot(last.x - first.x, last.z - first.z);

    // Shoelace formula for 2D planimetric area
    let shoelace = 0;
    for (let i = 0; i < pts.length; i++) {
      const p1 = pts[i];
      const p2 = pts[(i + 1) % pts.length];
      shoelace += p1.x * p2.z - p2.x * p1.z;
    }
    area2DM2 = Math.abs(shoelace) * 0.5;

    // Bounding box for high-precision numerical surface & volume integration
    let minX = Infinity,
      maxX = -Infinity,
      minZ = Infinity,
      maxZ = -Infinity;
    let minY = Infinity,
      maxY = -Infinity,
      sumY = 0;

    for (const p of pts) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.z < minZ) minZ = p.z;
      if (p.z > maxZ) maxZ = p.z;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
      sumY += p.y;
    }
    const meanY = sumY / pts.length;

    let baseFn: (x: number, z: number) => number;
    switch (item.basePlane) {
      case 'lowest':
        baseFn = () => minY;
        baseElevationUsedM = terrain.baseElevationM + minY;
        break;
      case 'highest':
        baseFn = () => maxY;
        baseElevationUsedM = terrain.baseElevationM + maxY;
        break;
      case 'mean':
        baseFn = () => meanY;
        baseElevationUsedM = terrain.baseElevationM + meanY;
        break;
      case 'custom': {
        const localCustom = item.customBaseElevationM - terrain.baseElevationM;
        baseFn = () => localCustom;
        baseElevationUsedM = item.customBaseElevationM;
        break;
      }
      case 'triangulated':
      default:
        baseFn = fitBasePlane(pts);
        baseElevationUsedM = terrain.baseElevationM + meanY;
        break;
    }

    const spanX = Math.max(0.5, maxX - minX);
    const spanZ = Math.max(0.5, maxZ - minZ);
    const steps = 64;
    const dx = spanX / steps;
    const dz = spanZ / steps;
    const cellArea = dx * dz;

    for (let r = 0; r < steps; r++) {
      const z = minZ + (r + 0.5) * dz;
      for (let c = 0; c < steps; c++) {
        const x = minX + (c + 0.5) * dx;
        if (!pointInPolygon2D(x, z, pts)) continue;

        const surfY = sampleTerrainElevation(terrain, x, z);
        const surfXR = sampleTerrainElevation(terrain, x + dx * 0.5, z);
        const surfZD = sampleTerrainElevation(terrain, x, z + dz * 0.5);
        const gx = (surfXR - surfY) / (dx * 0.5);
        const gz = (surfZD - surfY) / (dz * 0.5);
        area3DM2 += cellArea * Math.sqrt(1 + gx * gx + gz * gz);

        const baseY = baseFn(x, z);
        const diff = surfY - baseY;
        if (diff > 0) {
          cutVolumeM3 += diff * cellArea;
        } else {
          fillVolumeM3 += -diff * cellArea;
        }
      }
    }

    netVolumeM3 = cutVolumeM3 - fillVolumeM3;
  }

  return {
    distance2DM,
    distance3DM,
    elevationDeltaM,
    gradePct,
    area2DM2,
    area3DM2: area3DM2 || area2DM2,
    perimeterM,
    cutVolumeM3,
    fillVolumeM3,
    netVolumeM3,
    baseElevationUsedM,
  };
}

/**
 * Creates 2 ready-to-inspect realistic measurements on the quarry site:
 * 1) North Aggregate Stockpile Volume
 * 2) Main Haul Road Slope & Distance
 */
export function buildDefaultMeasurements(terrain: TerrainDataset): MeasurementItem[] {
  // Ring around North Aggregate Stockpile (center at x=16, z=-24, radius ~21x18)
  const stockPts: SurveyPoint3D[] = [];
  const count = 10;
  for (let i = 0; i < count; i++) {
    const a = (i / count) * Math.PI * 2;
    const x = 16 + Math.cos(a) * 20.5;
    const z = -24 + Math.sin(a) * 17.5;
    const y = sampleTerrainElevation(terrain, x, z);
    stockPts.push({ x, y, z });
  }

  const baseStock = {
    type: 'volume' as const,
    points: stockPts,
    basePlane: 'triangulated' as VolumeBasePlane,
    customBaseElevationM: terrain.baseElevationM + 5.0,
  };

  const roadCoords = [
    { x: -16, z: -50 },
    { x: -10, z: -20 },
    { x: 2, z: 12 },
    { x: 11, z: 46 },
  ];
  const roadPts: SurveyPoint3D[] = roadCoords.map((p) => ({
    x: p.x,
    y: sampleTerrainElevation(terrain, p.x, p.z),
    z: p.z,
  }));

  const baseRoad = {
    type: 'distance' as const,
    points: roadPts,
    basePlane: 'triangulated' as VolumeBasePlane,
    customBaseElevationM: terrain.baseElevationM,
  };

  return [
    {
      id: 'meas-stockpile-1',
      name: 'North Limestone Stockpile',
      color: '#14b8a6',
      ...baseStock,
      ...computeMeasurementMetrics(baseStock, terrain),
    },
    {
      id: 'meas-haulroad-1',
      name: 'Primary Haul Road Grade',
      color: '#f59e0b',
      ...baseRoad,
      ...computeMeasurementMetrics(baseRoad, terrain),
    },
  ];
}
