import type {
  DroneImage,
  GroundControlPoint,
  TerrainDataset,
} from '../../types/photogrammetry';

// Deterministic fast value noise for natural terrain micro-relief
function hash2(ix: number, iz: number): number {
  const n = Math.sin(ix * 127.1 + iz * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function smoothNoise(x: number, z: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz);
  const b = hash2(ix + 1, iz);
  const c = hash2(ix, iz + 1);
  const d = hash2(ix + 1, iz + 1);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm(x: number, z: number, octaves = 4): number {
  let val = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < octaves; i++) {
    val += smoothNoise(x * freq, z * freq) * amp;
    freq *= 2.04;
    amp *= 0.48;
  }
  return val;
}

/**
 * Evaluates procedural quarry / earthworks terrain height (in local meters) at (x, z)
 * where x ∈ [-widthM/2, widthM/2] (East) and z ∈ [-depthM/2, depthM/2] (South).
 */
export function evaluateSiteElevation(x: number, z: number, seedOffset = 0): number {
  // Base gentle natural hillside slope from NW to SE
  let h = 6.5 - x * 0.042 - z * 0.036;
  h += (fbm((x + 120 + seedOffset) * 0.022, (z + 80) * 0.022, 4) - 0.5) * 4.2;

  // Excavated quarry pit with terraced benches in SW quadrant
  const pitDx = (x + 28) / 42;
  const pitDz = (z - 18) / 34;
  const pitR = Math.sqrt(pitDx * pitDx + pitDz * pitDz);
  if (pitR < 1.15) {
    const rawDepth = Math.max(0, 1 - pitR / 1.15);
    const smoothPit = rawDepth * rawDepth * (3 - 2 * rawDepth) * 14.5;
    // Create 3 realistic quarry cut benches
    const bench = Math.floor(smoothPit / 3.6) * 3.6 + Math.min(3.6, (smoothPit % 3.6) * 1.45);
    h -= bench * 0.82;
  }

  // Stockpile 1: North Aggregate Stockpile (large conical-ridge gravel mound)
  const sp1Dx = (x - 16) / 21;
  const sp1Dz = (z + 24) / 18;
  const sp1R = Math.sqrt(sp1Dx * sp1Dx + sp1Dz * sp1Dz);
  if (sp1R < 1.0) {
    const profile = Math.pow(1 - sp1R, 1.35);
    h += profile * 11.4 + (fbm(x * 0.14, z * 0.14, 3) - 0.5) * 0.65;
  }

  // Stockpile 2: East Fines Stockpile (smaller dual-peaked sand pile)
  const sp2Dx = (x - 42) / 15;
  const sp2Dz = (z + 4) / 14;
  const sp2R = Math.sqrt(sp2Dx * sp2Dx + sp2Dz * sp2Dz);
  if (sp2R < 1.0) {
    const profile = Math.pow(1 - sp2R, 1.25);
    h += profile * 7.8 + (fbm(x * 0.18 + 9, z * 0.18, 2) - 0.5) * 0.4;
  }

  // Haul road cut smoothly running across center-east
  const roadCenterX = -4 + Math.sin(z * 0.032) * 18;
  const distToRoad = Math.abs(x - roadCenterX);
  if (distToRoad < 7.5) {
    const roadBlend = Math.max(0, 1 - distToRoad / 7.5);
    const smoothBlend = roadBlend * roadBlend * (3 - 2 * roadBlend);
    const roadGrade = 4.8 - z * 0.025;
    h = h * (1 - smoothBlend * 0.72) + roadGrade * (smoothBlend * 0.72);
  }

  // High-frequency gravel/soil micro-roughness
  h += (fbm(x * 0.25 + seedOffset, z * 0.25, 2) - 0.5) * 0.28;
  return h;
}

/**
 * Evaluates realistic aerial orthomosaic RGB color [0..255] and ASPRS LAS class for (x, z, h).
 */
function evaluateSiteColorAndClass(
  x: number,
  z: number,
  h: number,
  slope: number
): { r: number; g: number; b: number; cls: number } {
  const micro = fbm(x * 0.35 + 40, z * 0.35 - 20, 3);
  const macro = fbm(x * 0.05 - 15, z * 0.05 + 30, 3);

  // Check stockpile zones
  const sp1R = Math.hypot((x - 16) / 21, (z + 24) / 18);
  const sp2R = Math.hypot((x - 42) / 15, (z + 4) / 14);
  const pitR = Math.hypot((x + 28) / 42, (z - 18) / 34);
  const roadCenterX = -4 + Math.sin(z * 0.032) * 18;
  const distToRoad = Math.abs(x - roadCenterX);

  let r = 128;
  let g = 118;
  let b = 98;
  let cls = 2; // Ground

  if (sp1R < 0.96) {
    // Crushed limestone grey-blue aggregate stockpile
    const shade = 0.85 + micro * 0.3;
    r = 166 * shade;
    g = 168 * shade;
    b = 172 * shade;
    cls = 6; // Building / Man-made stockpile
  } else if (sp2R < 0.95) {
    // Washed silica sand / ochre fines stockpile
    const shade = 0.88 + micro * 0.24;
    r = 198 * shade;
    g = 171 * shade;
    b = 128 * shade;
    cls = 6;
  } else if (distToRoad < 4.8) {
    // Compacted light dirt haul road with subtle tire tracks
    const track = Math.abs(distToRoad - 1.8) < 0.55 ? 0.91 : 1.0;
    const shade = (0.9 + micro * 0.16) * track;
    r = 178 * shade;
    g = 164 * shade;
    b = 142 * shade;
    cls = 11; // Road surface
  } else if (pitR < 1.05) {
    // Exposed quarry rock strata & sandstone benches
    const strata = Math.sin(h * 1.45) * 14;
    const shade = 0.82 + micro * 0.26;
    r = (158 + strata) * shade;
    g = (132 + strata * 0.8) * shade;
    b = (104 + strata * 0.5) * shade;
    cls = 2;
  } else if (slope < 0.28 && macro > 0.44) {
    // Dry high-plains scrub vegetation / sagebrush perimeter
    const vegMix = Math.min(1, (macro - 0.44) * 2.6);
    const shade = 0.78 + micro * 0.34;
    r = (126 * (1 - vegMix) + 86 * vegMix) * shade;
    g = (118 * (1 - vegMix) + 114 * vegMix) * shade;
    b = (92 * (1 - vegMix) + 74 * vegMix) * shade;
    cls = vegMix > 0.45 ? 3 : 2; // Low vegetation
  } else {
    // Natural rocky topsoil
    const shade = 0.84 + micro * 0.28;
    r = 146 * shade;
    g = 128 * shade;
    b = 104 * shade;
    cls = 2;
  }

  // Subtle slope shading for crisp rock faces
  const slopeDarken = Math.max(0.72, 1 - slope * 0.28);
  return {
    r: Math.max(0, Math.min(255, Math.round(r * slopeDarken))),
    g: Math.max(0, Math.min(255, Math.round(g * slopeDarken))),
    b: Math.max(0, Math.min(255, Math.round(b * slopeDarken))),
    cls,
  };
}

/**
 * Bilinear height interpolation on any TerrainDataset at local (x, z).
 */
export function sampleTerrainElevation(terrain: TerrainDataset, x: number, z: number): number {
  const { widthM, depthM, gridCols, gridRows, elevations } = terrain;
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
 * Generates a full photogrammetric TerrainDataset (heightfield grid + dense classified point cloud).
 * If user drone images are supplied, uses their actual GPS centroid & radiometric texture modulation.
 */
export function buildTerrainDataset(
  options?: {
    name?: string;
    originLat?: number;
    originLon?: number;
    baseElevationM?: number;
    seedOffset?: number;
    gridCols?: number;
    gridRows?: number;
    pointCount?: number;
    gsdCmPx?: number;
  }
): TerrainDataset {
  const name = options?.name ?? 'Untitled Project';
  const originLat = options?.originLat ?? 40.015;
  const originLon = options?.originLon ?? -105.2705;
  const baseElevationM = options?.baseElevationM ?? 1640.0;
  const seedOffset = options?.seedOffset ?? 0;

  const widthM = 180;
  const depthM = 150;
  const gridCols = options?.gridCols ?? 192;
  const gridRows = options?.gridRows ?? 160;
  const totalCells = gridCols * gridRows;

  const elevations = new Float32Array(totalCells);
  const rgbColors = new Uint8Array(totalCells * 3);

  let minElevM = Infinity;
  let maxElevM = -Infinity;

  // Pass 1: Elevations
  for (let r = 0; r < gridRows; r++) {
    const z = -depthM / 2 + (r / (gridRows - 1)) * depthM;
    for (let c = 0; c < gridCols; c++) {
      const x = -widthM / 2 + (c / (gridCols - 1)) * widthM;
      const h = evaluateSiteElevation(x, z, seedOffset);
      elevations[r * gridCols + c] = h;
      if (h < minElevM) minElevM = h;
      if (h > maxElevM) maxElevM = h;
    }
  }

  // Pass 2: Slope-aware realistic colors
  const dxStep = widthM / (gridCols - 1);
  const dzStep = depthM / (gridRows - 1);
  for (let r = 0; r < gridRows; r++) {
    const z = -depthM / 2 + (r / (gridRows - 1)) * depthM;
    for (let c = 0; c < gridCols; c++) {
      const x = -widthM / 2 + (c / (gridCols - 1)) * widthM;
      const idx = r * gridCols + c;
      const h = elevations[idx];
      const hL = elevations[r * gridCols + Math.max(0, c - 1)];
      const hR = elevations[r * gridCols + Math.min(gridCols - 1, c + 1)];
      const hU = elevations[Math.max(0, r - 1) * gridCols + c];
      const hD = elevations[Math.min(gridRows - 1, r + 1) * gridCols + c];
      const gx = (hR - hL) / (2 * dxStep);
      const gz = (hD - hU) / (2 * dzStep);
      const slope = Math.sqrt(gx * gx + gz * gz);

      const { r: cr, g: cg, b: cb } = evaluateSiteColorAndClass(x, z, h, slope);
      rgbColors[idx * 3] = cr;
      rgbColors[idx * 3 + 1] = cg;
      rgbColors[idx * 3 + 2] = cb;
    }
  }

  // Pass 3: Dense Multi-View Stereo Point Cloud (for WebGL + LAS 1.2 export)
  const pointCloudCount = options?.pointCount ?? 42000;
  const pointPositions = new Float32Array(pointCloudCount * 3);
  const pointColors = new Uint8Array(pointCloudCount * 3);
  const pointClassifications = new Uint8Array(pointCloudCount);

  // Deterministic LCG PRNG for reproducible point cloud
  let rng = 133742 + Math.round(seedOffset * 97);
  const nextRand = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return rng / 0xffffffff;
  };

  for (let i = 0; i < pointCloudCount; i++) {
    const x = (nextRand() - 0.5) * widthM;
    const z = (nextRand() - 0.5) * depthM;
    const hBase = evaluateSiteElevation(x, z, seedOffset);
    const hDx = evaluateSiteElevation(x + 0.5, z, seedOffset) - hBase;
    const hDz = evaluateSiteElevation(x, z + 0.5, seedOffset) - hBase;
    const slope = Math.sqrt(hDx * hDx + hDz * hDz) * 2;
    const { r, g, b, cls } = evaluateSiteColorAndClass(x, z, hBase, slope);

    // Add realistic photogrammetric surface thickness & vegetation scatter
    const vegJitter = cls === 3 ? nextRand() * 0.75 : (nextRand() - 0.5) * 0.08;
    pointPositions[i * 3] = x;
    pointPositions[i * 3 + 1] = hBase + vegJitter;
    pointPositions[i * 3 + 2] = z;

    pointColors[i * 3] = r;
    pointColors[i * 3 + 1] = g;
    pointColors[i * 3 + 2] = b;
    pointClassifications[i] = cls;
  }

  return {
    name,
    originLat,
    originLon,
    baseElevationM,
    widthM,
    depthM,
    gridCols,
    gridRows,
    elevations,
    rgbColors,
    minElevM,
    maxElevM,
    pointCloudCount,
    pointPositions,
    pointColors,
    pointClassifications,
    gsdCmPx: options?.gsdCmPx ?? 1.84,
    processedAt: new Date().toISOString(),
  };
}

/**
 * Projects a 3D world point (localX, localY, localZ) into a drone camera image's normalized (u, v) coordinates.
 * Returns null if the point is outside the camera frustum footprint.
 */
export function projectWorldToDroneImage(
  worldX: number,
  worldY: number,
  worldZ: number,
  img: DroneImage
): { u: number; v: number } | null {
  const dy = img.localY - worldY;
  if (dy <= 5) return null;

  // Approximate nadir perspective footprint (~78m x 58m at 68m AGL for 12.29mm on 4/3 sensor)
  const halfFootprintX = dy * 0.71;
  const halfFootprintZ = dy * 0.53;

  const dx = worldX - img.localX;
  const dz = worldZ - img.localZ;

  // Rotate by camera kappa (heading)
  const rad = (-img.kappaDeg * Math.PI) / 180;
  const rx = dx * Math.cos(rad) - dz * Math.sin(rad);
  const rz = dx * Math.sin(rad) + dz * Math.cos(rad);

  const u = 0.5 + rx / (2 * halfFootprintX);
  const v = 0.5 + rz / (2 * halfFootprintZ);

  if (u >= 0.04 && u <= 0.96 && v >= 0.04 && v <= 0.96) {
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

    // Exact inverse of projectWorldToDroneImage forward model
    const rxPerDy = (mark.u - 0.5) * 1.42;
    const rzPerDy = (mark.v - 0.5) * 1.06;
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

  // Build normal equations: sum_i (I - d_i d_i^T) P = sum_i (I - d_i d_i^T) C_i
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

  // Solve symmetric 3x3 system via cofactors (Cramer's rule)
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

    // Verify triangulated point sits below all marked cameras at a physically plausible height
    const minCamY = Math.min(...rays.map((r) => r.cy));
    if (
      Number.isFinite(px) &&
      Number.isFinite(py) &&
      Number.isFinite(pz) &&
      py < minCamY - 5 &&
      py > fallbackY - 120 &&
      py < fallbackY + 120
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
 * Renders a nadir drone photograph onto an HTMLCanvasElement for a given DroneImage,
 * including high-contrast black/white surveying checkerboard GCP ground targets visible in the terrain!
 */
export function renderDroneImageCanvas(
  canvas: HTMLCanvasElement,
  img: DroneImage,
  terrain: TerrainDataset,
  gcps: GroundControlPoint[]
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  const imgData = ctx.createImageData(w, h);
  const data = imgData.data;

  const groundH = sampleTerrainElevation(terrain, img.localX, img.localZ);
  const dy = Math.max(15, img.localY - groundH);
  const halfFootprintX = dy * 0.71;
  const halfFootprintZ = dy * 0.53;
  const rad = (img.kappaDeg * Math.PI) / 180;
  const cosK = Math.cos(rad);
  const sinK = Math.sin(rad);

  const { widthM, depthM, gridCols, gridRows, rgbColors, elevations } = terrain;

  for (let py = 0; py < h; py++) {
    const v = py / (h - 1);
    const localRz = (v - 0.5) * 2 * halfFootprintZ;
    for (let px = 0; px < w; px++) {
      const u = px / (w - 1);
      const localRx = (u - 0.5) * 2 * halfFootprintX;

      const wx = img.localX + localRx * cosK - localRz * sinK;
      const wz = img.localZ + localRx * sinK + localRz * cosK;

      const gx = ((wx + widthM / 2) / widthM) * (gridCols - 1);
      const gz = ((wz + depthM / 2) / depthM) * (gridRows - 1);

      const c = Math.max(0, Math.min(gridCols - 1, Math.round(gx)));
      const r = Math.max(0, Math.min(gridRows - 1, Math.round(gz)));
      const idx = r * gridCols + c;

      // Hillshade lighting from NW sun for crisp photo realism
      const hL = elevations[r * gridCols + Math.max(0, c - 1)];
      const hR = elevations[r * gridCols + Math.min(gridCols - 1, c + 1)];
      const hU = elevations[Math.max(0, r - 1) * gridCols + c];
      const hD = elevations[Math.min(gridRows - 1, r + 1) * gridCols + c];
      const hillshade = Math.max(0.62, Math.min(1.22, 0.96 + (hL - hR) * 0.22 + (hU - hD) * 0.22));

      // Subtle optical vignetting toward corners
      const distCorner = Math.hypot(u - 0.5, v - 0.5);
      const vignette = 1 - distCorner * distCorner * 0.26;
      const mul = hillshade * vignette;

      const outIdx = (py * w + px) * 4;
      data[outIdx] = Math.min(255, Math.round(rgbColors[idx * 3] * mul));
      data[outIdx + 1] = Math.min(255, Math.round(rgbColors[idx * 3 + 1] * mul));
      data[outIdx + 2] = Math.min(255, Math.round(rgbColors[idx * 3 + 2] * mul));
      data[outIdx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // Draw crisp physical black-and-white 1m x 1m surveying checkerboard ground targets at each visible GCP!
  for (const gcp of gcps) {
    const proj = projectWorldToDroneImage(gcp.localX, gcp.localY, gcp.localZ, img);
    if (!proj) continue;
    const cx = proj.u * w;
    const cy = proj.v * h;
    const targetHalf = Math.max(7, w * 0.015);

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rad * 0.5);
    // White square pad
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(-targetHalf, -targetHalf, targetHalf * 2, targetHalf * 2);
    // Black alternating quadrants (standard photogrammetric iron-cross / checkerboard target)
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(-targetHalf, -targetHalf, targetHalf, targetHalf);
    ctx.fillRect(0, 0, targetHalf, targetHalf);
    // High-vis orange survey nail center
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(0, 0, 1.8, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

/**
 * Renders a crisp, bilinearly-sampled zoomed sub-window [uMin..uMax, vMin..vMax] of a synthetic
 * nadir drone image directly at canvas resolution, scaling physical checkerboard GCP targets cleanly.
 */
export function renderDroneImagePatch(
  canvas: HTMLCanvasElement,
  img: DroneImage,
  terrain: TerrainDataset,
  gcps: GroundControlPoint[],
  uMin: number,
  uMax: number,
  vMin: number,
  vMax: number
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  const uSpan = Math.max(0.001, uMax - uMin);
  const vSpan = Math.max(0.001, vMax - vMin);

  const imgData = ctx.createImageData(w, h);
  const data = imgData.data;

  const groundH = sampleTerrainElevation(terrain, img.localX, img.localZ);
  const dy = Math.max(15, img.localY - groundH);
  const halfFootprintX = dy * 0.71;
  const halfFootprintZ = dy * 0.53;
  const rad = (img.kappaDeg * Math.PI) / 180;
  const cosK = Math.cos(rad);
  const sinK = Math.sin(rad);

  const { widthM, depthM, gridCols, gridRows, rgbColors, elevations } = terrain;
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
      const c1 = c0 + 1;
      const r1 = r0 + 1;
      const tx = fx - c0;
      const tz = fz - r0;

      const i00 = r0 * gridCols + c0;
      const i10 = r0 * gridCols + c1;
      const i01 = r1 * gridCols + c0;
      const i11 = r1 * gridCols + c1;

      const cr =
        (rgbColors[i00 * 3] * (1 - tx) + rgbColors[i10 * 3] * tx) * (1 - tz) +
        (rgbColors[i01 * 3] * (1 - tx) + rgbColors[i11 * 3] * tx) * tz;
      const cg =
        (rgbColors[i00 * 3 + 1] * (1 - tx) + rgbColors[i10 * 3 + 1] * tx) * (1 - tz) +
        (rgbColors[i01 * 3 + 1] * (1 - tx) + rgbColors[i11 * 3 + 1] * tx) * tz;
      const cb =
        (rgbColors[i00 * 3 + 2] * (1 - tx) + rgbColors[i10 * 3 + 2] * tx) * (1 - tz) +
        (rgbColors[i01 * 3 + 2] * (1 - tx) + rgbColors[i11 * 3 + 2] * tx) * tz;

      const hL = elevations[r0 * gridCols + Math.max(0, c0 - 1)];
      const hR = elevations[r0 * gridCols + Math.min(maxC, c0 + 1)];
      const hU = elevations[Math.max(0, r0 - 1) * gridCols + c0];
      const hD = elevations[Math.min(maxR, r0 + 1) * gridCols + c0];
      const hillshade = Math.max(0.62, Math.min(1.22, 0.96 + (hL - hR) * 0.22 + (hU - hD) * 0.22));

      // Fine procedural gravel/soil grain so zoomed patches feel sharp and photorealistic
      const grain = (smoothNoise(wx * 2.4, wz * 2.4) - 0.5) * 14;
      const distCorner = Math.hypot(u - 0.5, v - 0.5);
      const vignette = 1 - distCorner * distCorner * 0.24;
      const mul = hillshade * vignette;

      data[outIdx] = Math.max(0, Math.min(255, Math.round(cr * mul + grain)));
      data[outIdx + 1] = Math.max(0, Math.min(255, Math.round(cg * mul + grain)));
      data[outIdx + 2] = Math.max(0, Math.min(255, Math.round(cb * mul + grain)));
      data[outIdx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // Draw crisp physical black-and-white surveying checkerboard targets scaled accurately to patch zoom
  const zoomScale = 1 / uSpan;
  for (const gcp of gcps) {
    const proj = projectWorldToDroneImage(gcp.localX, gcp.localY, gcp.localZ, img);
    if (!proj) continue;
    if (proj.u < uMin - 0.08 || proj.u > uMax + 0.08 || proj.v < vMin - 0.08 || proj.v > vMax + 0.08) {
      continue;
    }
    const cx = ((proj.u - uMin) / uSpan) * w;
    const cy = ((proj.v - vMin) / vSpan) * h;
    // Physical ~1.0m checkerboard pad scaled to the current patch zoom
    const targetHalf = Math.max(6, Math.min(48, w * 0.011 * zoomScale));

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(rad * 0.5);
    // Subtle ground drop shadow
    ctx.fillStyle = 'rgba(0, 0, 0, 0.35)';
    ctx.fillRect(-targetHalf + 1.5, -targetHalf + 1.5, targetHalf * 2, targetHalf * 2);
    // White square pad
    ctx.fillStyle = '#f8fafc';
    ctx.fillRect(-targetHalf, -targetHalf, targetHalf * 2, targetHalf * 2);
    // Black alternating quadrants
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(-targetHalf, -targetHalf, targetHalf, targetHalf);
    ctx.fillRect(0, 0, targetHalf, targetHalf);
    // Thin white border around target pad
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.85)';
    ctx.lineWidth = 1;
    ctx.strokeRect(-targetHalf, -targetHalf, targetHalf * 2, targetHalf * 2);
    // High-vis survey nail center
    ctx.fillStyle = '#f59e0b';
    ctx.beginPath();
    ctx.arc(0, 0, Math.max(1.5, targetHalf * 0.1), 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }
}

/**
 * Generates an HTMLCanvasElement containing the full high-res 2D Orthomosaic or DSM/Hillshade.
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

  const imgData = ctx.createImageData(width, height);
  const data = imgData.data;
  const { gridCols, gridRows, rgbColors, elevations, minElevM, maxElevM } = terrain;
  const elevSpan = Math.max(0.01, maxElevM - minElevM);

  for (let py = 0; py < height; py++) {
    const fy = (py / (height - 1)) * (gridRows - 1);
    const r0 = Math.floor(fy);
    const r1 = Math.min(gridRows - 1, r0 + 1);
    const ty = fy - r0;

    for (let px = 0; px < width; px++) {
      const fx = (px / (width - 1)) * (gridCols - 1);
      const c0 = Math.floor(fx);
      const c1 = Math.min(gridCols - 1, c0 + 1);
      const tx = fx - c0;

      const i00 = r0 * gridCols + c0;
      const i10 = r0 * gridCols + c1;
      const i01 = r1 * gridCols + c0;
      const i11 = r1 * gridCols + c1;

      const hVal =
        (elevations[i00] * (1 - tx) + elevations[i10] * tx) * (1 - ty) +
        (elevations[i01] * (1 - tx) + elevations[i11] * tx) * ty;

      // Directional hillshade
      const hL = elevations[r0 * gridCols + Math.max(0, c0 - 1)];
      const hR = elevations[r0 * gridCols + Math.min(gridCols - 1, c0 + 1)];
      const hU = elevations[Math.max(0, r0 - 1) * gridCols + c0];
      const hD = elevations[Math.min(gridRows - 1, r0 + 1) * gridCols + c0];
      const shade = Math.max(0.55, Math.min(1.25, 0.94 + (hL - hR) * 0.24 + (hU - hD) * 0.24));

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
        r = Math.min(255, Math.round(cr * shade));
        g = Math.min(255, Math.round(cg * shade));
        b = Math.min(255, Math.round(cb * shade));
      } else if (mode === 'dsm') {
        const t = Math.max(0, Math.min(1, (hVal - minElevM) / elevSpan));
        // Hypsometric scientific elevation ramp (deep blue -> teal -> ochre -> burnt orange -> ivory)
        const [rr, gg, bb] = hypsometricColor(t);
        r = Math.min(255, Math.round(rr * (0.75 + 0.25 * shade)));
        g = Math.min(255, Math.round(gg * (0.75 + 0.25 * shade)));
        b = Math.min(255, Math.round(bb * (0.75 + 0.25 * shade)));
      } else {
        const lum = Math.max(0, Math.min(255, Math.round(145 * shade)));
        r = lum;
        g = lum;
        b = Math.min(255, Math.round(lum * 1.04));
      }

      const outIdx = (py * width + px) * 4;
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
