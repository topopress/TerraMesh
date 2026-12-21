import JSZip from 'jszip';
import type { CRSDefinition, TerrainDataset } from '../../types/photogrammetry';
import { localToWGS84 } from '../geospatial/crsDatabase';
import { isCellCovered, renderOrthomosaicCanvas } from '../geospatial/terrainEngine';

/**
 * Exports the reconstructed 3D textured terrain mesh as a spec-compliant ESRI I3S 1.7
 * IntegratedMesh Scene Layer Package (.slpk).
 *
 * Uses uncompressed ZIP STORE mode as required by the ESRI SLPK specification for direct
 * ingestion into ArcGIS Pro, ArcGIS Online, TerraSLPK, QGIS, and loaders.gl:
 *  - 3dSceneLayer.json (I3S 1.7 IntegratedMesh metadata, WGS84 spatialReference, material & geometry schemas)
 *  - nodepages/0.json (Root leaf node 0 with tight OBB/MBS referencing resource 0)
 *  - nodes/0/3dNodeIndexDocument.json (I3S 1.6/1.7 compatibility node index)
 *  - nodes/0/geometries/0.bin (Binary I3S PerAttributeArray: header[vertexCount, featureCount=0],
 *      degree-relative WGS84 positions + CCW East-North-Up normals + uv0 + RGBA vertex colors)
 *  - nodes/0/textures/0.jpg & nodes/0/textures/0_0.jpg (2048x2048 embedded orthomosaic JPEG texture)
 *  - metadata.json (SLPK archive descriptor)
 */
export type SlpkLodLevel = 'ultra' | 'high' | 'medium' | 'low';

export interface SlpkLodPreset {
  id: SlpkLodLevel;
  label: string;
  shortLabel: string;
  subtitle: string;
  maxGridDim: number;
  textureDim: number;
  jpegQuality: number;
}

export const SLPK_LOD_PRESETS: SlpkLodPreset[] = [
  {
    id: 'ultra',
    label: 'LoD 4 — Ultra Detail',
    shortLabel: 'Ultra',
    subtitle: 'Best for small sites & rock detail (full mesh + 4K texture)',
    maxGridDim: 640,
    textureDim: 4096,
    jpegQuality: 0.95,
  },
  {
    id: 'high',
    label: 'LoD 3 — High Detail',
    shortLabel: 'High',
    subtitle: 'Detailed mesh for standard sites (4K texture)',
    maxGridDim: 384,
    textureDim: 4096,
    jpegQuality: 0.92,
  },
  {
    id: 'medium',
    label: 'LoD 2 — Medium Balanced',
    shortLabel: 'Medium',
    subtitle: 'Balanced file size for larger projects (2K texture)',
    maxGridDim: 224,
    textureDim: 2048,
    jpegQuality: 0.88,
  },
  {
    id: 'low',
    label: 'LoD 1 — Low / Compact',
    shortLabel: 'Low',
    subtitle: 'Smallest file size for very large sites (1K texture)',
    maxGridDim: 128,
    textureDim: 1024,
    jpegQuality: 0.82,
  },
];

export function estimateSlpkLodStats(
  terrain: TerrainDataset,
  lod: SlpkLodLevel
): { cols: number; rows: number; approxTris: number; textureDim: number } {
  const preset = SLPK_LOD_PRESETS.find((p) => p.id === lod) ?? SLPK_LOD_PRESETS[1];
  const srcCols = Math.max(2, terrain.gridCols);
  const srcRows = Math.max(2, terrain.gridRows);
  const scale = Math.min(1, preset.maxGridDim / Math.max(srcCols, srcRows));
  const cols = Math.max(2, Math.round(srcCols * scale));
  const rows = Math.max(2, Math.round(srcRows * scale));
  return {
    cols,
    rows,
    approxTris: (cols - 1) * (rows - 1) * 2,
    textureDim: preset.textureDim,
  };
}

export async function exportMeshToSLPK(
  terrain: TerrainDataset,
  crs: CRSDefinition,
  lodLevel: SlpkLodLevel = 'high'
): Promise<Blob> {
  const zip = new JSZip();
  const preset = SLPK_LOD_PRESETS.find((p) => p.id === lodLevel) ?? SLPK_LOD_PRESETS[1];

  // Resample reconstructed mesh cleanly to the chosen LoD grid density (never upsampling beyond native mesh)
  const scale = Math.min(1, preset.maxGridDim / Math.max(2, terrain.gridCols, terrain.gridRows));
  const cols = Math.max(2, Math.round(terrain.gridCols * scale));
  const rows = Math.max(2, Math.round(terrain.gridRows * scale));

  interface MeshVert {
    lon: number;
    lat: number;
    elevM: number;
    lx: number;
    ly: number;
    lz: number;
    u: number;
    v: number;
    r: number;
    g: number;
    b: number;
    covered: boolean;
  }

  // Precompute grid vertices in WGS84 + local ENU and measure tight covered bounds
  const gridVerts: MeshVert[] = new Array(rows * cols);
  let minLon = Infinity;
  let maxLon = -Infinity;
  let minLat = Infinity;
  let maxLat = -Infinity;
  let minElevM = Infinity;
  let maxElevM = -Infinity;
  let minLx = Infinity;
  let maxLx = -Infinity;
  let minLz = Infinity;
  let maxLz = -Infinity;
  let anyCovered = false;

  for (let rr = 0; rr < rows; rr++) {
    const vf = rr / Math.max(1, rows - 1);
    const srcR = Math.min(terrain.gridRows - 1, Math.round(vf * (terrain.gridRows - 1)));
    const lz = -terrain.depthM / 2 + vf * terrain.depthM;

    for (let rc = 0; rc < cols; rc++) {
      const uf = rc / Math.max(1, cols - 1);
      const srcC = Math.min(terrain.gridCols - 1, Math.round(uf * (terrain.gridCols - 1)));
      const lx = -terrain.widthM / 2 + uf * terrain.widthM;

      const srcIdx = srcR * terrain.gridCols + srcC;
      const ly = terrain.elevations[srcIdx] || 0;
      const covered = isCellCovered(terrain, lx, lz);
      const wgs = localToWGS84(
        lx,
        ly,
        lz,
        terrain.originLat,
        terrain.originLon,
        terrain.baseElevationM
      );

      const cr = terrain.rgbColors[srcIdx * 3] ?? 160;
      const cg = terrain.rgbColors[srcIdx * 3 + 1] ?? 160;
      const cb = terrain.rgbColors[srcIdx * 3 + 2] ?? 160;

      gridVerts[rr * cols + rc] = {
        lon: wgs.lon,
        lat: wgs.lat,
        elevM: wgs.elevationM,
        lx,
        ly,
        lz,
        u: uf,
        // I3S texture UV origin (0,0) is top-left of JPEG; row 0 is North (top of ortho canvas)
        v: vf,
        r: cr,
        g: cg,
        b: cb,
        covered,
      };

      if (covered) {
        anyCovered = true;
        if (wgs.lon < minLon) minLon = wgs.lon;
        if (wgs.lon > maxLon) maxLon = wgs.lon;
        if (wgs.lat < minLat) minLat = wgs.lat;
        if (wgs.lat > maxLat) maxLat = wgs.lat;
        if (wgs.elevationM < minElevM) minElevM = wgs.elevationM;
        if (wgs.elevationM > maxElevM) maxElevM = wgs.elevationM;
        if (lx < minLx) minLx = lx;
        if (lx > maxLx) maxLx = lx;
        if (lz < minLz) minLz = lz;
        if (lz > maxLz) maxLz = lz;
      }
    }
  }

  // Fallback if coverageMask was unset or empty
  if (!anyCovered) {
    for (let i = 0; i < gridVerts.length; i++) {
      const gv = gridVerts[i];
      gv.covered = true;
      if (gv.lon < minLon) minLon = gv.lon;
      if (gv.lon > maxLon) maxLon = gv.lon;
      if (gv.lat < minLat) minLat = gv.lat;
      if (gv.lat > maxLat) maxLat = gv.lat;
      if (gv.elevM < minElevM) minElevM = gv.elevM;
      if (gv.elevM > maxElevM) maxElevM = gv.elevM;
      if (gv.lx < minLx) minLx = gv.lx;
      if (gv.lx > maxLx) maxLx = gv.lx;
      if (gv.lz < minLz) minLz = gv.lz;
      if (gv.lz > maxLz) maxLz = gv.lz;
    }
  }

  // Count covered quads so we only emit reconstructed terrain (no flat empty border skirt!)
  const quadIndices: number[] = [];
  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const i00 = r * cols + c;
      const i10 = i00 + 1;
      const i01 = i00 + cols;
      const i11 = i01 + 1;
      if (
        gridVerts[i00].covered &&
        gridVerts[i10].covered &&
        gridVerts[i01].covered &&
        gridVerts[i11].covered
      ) {
        quadIndices.push(i00, i10, i01, i11);
      }
    }
  }

  // If sparse coverage left zero fully-covered quads, include quads with >= 2 covered corners
  if (quadIndices.length === 0) {
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const i00 = r * cols + c;
        const i10 = i00 + 1;
        const i01 = i00 + cols;
        const i11 = i01 + 1;
        const covCnt =
          (gridVerts[i00].covered ? 1 : 0) +
          (gridVerts[i10].covered ? 1 : 0) +
          (gridVerts[i01].covered ? 1 : 0) +
          (gridVerts[i11].covered ? 1 : 0);
        if (covCnt >= 2) {
          quadIndices.push(i00, i10, i01, i11);
        }
      }
    }
  }

  const numQuads = quadIndices.length / 4;
  const numTris = numQuads * 2;
  const vertexCount = numTris * 3;

  // Tight node OBB center in WGS84 [lon, lat, elevM] and halfSize in meters [halfX, halfY, halfZ]
  const centerLon = (minLon + maxLon) * 0.5;
  const centerLat = (minLat + maxLat) * 0.5;
  const centerElevM = (minElevM + maxElevM) * 0.5;
  const halfX = Math.max(1.0, (maxLx - minLx) * 0.5);
  const halfY = Math.max(1.0, (maxLz - minLz) * 0.5);
  const halfZ = Math.max(0.5, (maxElevM - minElevM) * 0.5);
  const radius = Math.hypot(halfX, halfY, halfZ);

  // I3S 1.7 IntegratedMesh PerAttributeArray binary geometry buffer:
  // Header (8 bytes): vertexCount (UInt32), featureCount = 0 (UInt32)
  // Attributes: position (Float32 x3), normal (Float32 x3), uv0 (Float32 x2), color (UInt8 x4)
  const headerBytes = 8;
  const posBytes = vertexCount * 12;
  const normBytes = vertexCount * 12;
  const uvBytes = vertexCount * 8;
  const colBytes = vertexCount * 4;
  const geomBuffer = new ArrayBuffer(headerBytes + posBytes + normBytes + uvBytes + colBytes);
  const geomView = new DataView(geomBuffer);
  geomView.setUint32(0, vertexCount, true);
  geomView.setUint32(4, 0, true); // featureCount = 0 for IntegratedMesh (no per-feature id/faceRange block)

  const posArr = new Float32Array(geomBuffer, headerBytes, vertexCount * 3);
  const normArr = new Float32Array(geomBuffer, headerBytes + posBytes, vertexCount * 3);
  const uvArr = new Float32Array(geomBuffer, headerBytes + posBytes + normBytes, vertexCount * 2);
  const colArr = new Uint8Array(
    geomBuffer,
    headerBytes + posBytes + normBytes + uvBytes,
    vertexCount * 4
  );

  let vIdx = 0;
  const pushTri = (a: MeshVert, b: MeshVert, c: MeshVert) => {
    // Compute metric East-North-Up face normal so slopes light accurately (X=East, Y=North=-lz, Z=Up=ly)
    const ax = a.lx,
      ay = -a.lz,
      az = a.ly;
    const bx = b.lx,
      by = -b.lz,
      bz = b.ly;
    const cx = c.lx,
      cy = -c.lz,
      cz = c.ly;

    const ux = bx - ax,
      uy = by - ay,
      uz = bz - az;
    const vx = cx - ax,
      vy = cy - ay,
      vz = cz - az;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    // Guarantee upward-facing normal (+Z)
    if (nz < 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }

    const verts = [a, b, c];
    for (let k = 0; k < 3; k++) {
      const p = verts[k];
      const o3 = vIdx * 3;
      const o2 = vIdx * 2;
      const o4 = vIdx * 4;

      // I3S 1.7 WGS84 (wkid 4326): vertex positions are relative to node OBB center:
      // X = delta longitude (deg), Y = delta latitude (deg), Z = delta elevation (meters)
      posArr[o3] = p.lon - centerLon;
      posArr[o3 + 1] = p.lat - centerLat;
      posArr[o3 + 2] = p.elevM - centerElevM;

      normArr[o3] = nx;
      normArr[o3 + 1] = ny;
      normArr[o3 + 2] = nz;

      uvArr[o2] = p.u;
      uvArr[o2 + 1] = p.v;

      colArr[o4] = p.r;
      colArr[o4 + 1] = p.g;
      colArr[o4 + 2] = p.b;
      colArr[o4 + 3] = 255;

      vIdx++;
    }
  };

  // Emit counterclockwise (CCW) upward-facing triangles:
  // p00=(West,North), p10=(East,North), p01=(West,South), p11=(East,South)
  // Tri 1: p00 -> p01 -> p11 (+Z normal), Tri 2: p00 -> p11 -> p10 (+Z normal)
  for (let q = 0; q < quadIndices.length; q += 4) {
    const p00 = gridVerts[quadIndices[q]];
    const p10 = gridVerts[quadIndices[q + 1]];
    const p01 = gridVerts[quadIndices[q + 2]];
    const p11 = gridVerts[quadIndices[q + 3]];
    pushTri(p00, p01, p11);
    pushTri(p00, p11, p10);
  }

  // Generate JPEG texture matched to the selected LoD preset (graceful fallback in headless Node)
  let texBytes: ArrayBuffer;
  if (typeof document !== 'undefined') {
    const texDim = preset.textureDim;
    const orthoCanvas = renderOrthomosaicCanvas(terrain, 'rgb', texDim, texDim);
    const texBlob: Blob = await new Promise((resolve) =>
      orthoCanvas.toBlob((b) => resolve(b || new Blob()), 'image/jpeg', preset.jpegQuality)
    );
    texBytes = await texBlob.arrayBuffer();
  } else {
    texBytes = new ArrayBuffer(0);
  }

  const wkid = parseInt(crs.epsg.replace(/\D/g, ''), 10) || 4326;

  const nodeObb = {
    center: [centerLon, centerLat, centerElevM],
    halfSize: [halfX, halfY, halfZ],
    quaternion: [0, 0, 0, 1],
  };
  const nodeMbs = [centerLon, centerLat, centerElevM, radius];

  const sceneLayerJson = {
    id: 0,
    version: '1.7',
    name: terrain.name,
    alias: terrain.name,
    layerType: 'IntegratedMesh',
    capabilities: ['View', 'Query'],
    spatialReference: {
      wkid: 4326,
      latestWkid: 4326,
      vcsWkid: 5773,
      latestVcsWkid: 5773,
      sourceProjectWkid: wkid,
      sourceProjectCRS: crs.name,
    },
    heightModelInfo: {
      heightModel: 'gravity_related_height',
      vertCRS: 'EGM96_Geoid',
      heightUnit: 'meter',
    },
    fullExtent: {
      xmin: minLon,
      ymin: minLat,
      xmax: maxLon,
      ymax: maxLat,
      zmin: minElevM,
      zmax: maxElevM,
      spatialReference: { wkid: 4326 },
    },
    store: {
      id: 'terramesh-i3s-store',
      profile: 'meshpyramids',
      version: '1.7',
      rootNode: './nodes/0',
      extent: [minLon, minLat, maxLon, maxLat],
      indexCRS: 'http://www.opengis.net/def/crs/EPSG/0/4326',
      vertexCRS: 'http://www.opengis.net/def/crs/EPSG/0/4326',
      normalReferenceFrame: 'east-north-up',
      defaultGeometrySchema: {
        geometryType: 'triangles',
        header: [
          { property: 'vertexCount', type: 'UInt32' },
          { property: 'featureCount', type: 'UInt32' },
        ],
        topology: 'PerAttributeArray',
        ordering: ['position', 'normal', 'uv0', 'color'],
        vertexAttributes: {
          position: { valueType: 'Float32', valuesPerElement: 3 },
          normal: { valueType: 'Float32', valuesPerElement: 3 },
          uv0: { valueType: 'Float32', valuesPerElement: 2 },
          color: { valueType: 'UInt8', valuesPerElement: 4 },
        },
        featureAttributeOrder: [],
        featureAttributes: {},
      },
    },
    nodePages: {
      nodesPerPage: 64,
      rootIndex: 0,
      lodSelectionMetricType: 'maxScreenThresholdSQ',
    },
    materialDefinitions: [
      {
        pbrMetallicRoughness: {
          baseColorTexture: { textureSetDefinitionId: 0 },
          metallicFactor: 0.0,
          roughnessFactor: 0.92,
        },
        doubleSided: true,
      },
    ],
    textureSetDefinitions: [
      {
        formats: [{ name: '0', format: 'jpg' }],
      },
    ],
    geometryDefinitions: [
      {
        topology: 'triangle',
        geometryBuffers: [
          {
            offset: 8,
            position: { type: 'Float32', component: 3 },
            normal: { type: 'Float32', component: 3 },
            uv0: { type: 'Float32', component: 2 },
            color: { type: 'UInt8', component: 4 },
          },
        ],
      },
    ],
  };

  const nodePage0 = {
    nodes: [
      {
        index: 0,
        obb: nodeObb,
        mbs: nodeMbs,
        mesh: {
          material: { definition: 0, resource: 0 },
          geometry: { definition: 0, resource: 0, vertexCount },
        },
      },
    ],
  };

  // Compatibility 3dNodeIndexDocument for viewers that inspect nodes/0 directly
  const node0IndexDoc = {
    id: '0',
    level: 0,
    obb: nodeObb,
    mbs: nodeMbs,
    lodSelection: [{ metricType: 'maxScreenThresholdSQ', maxError: 0 }],
    geometryData: [{ href: './geometries/0' }],
    textureData: [{ href: './textures/0' }],
  };

  const slpkMetadata = {
    I3SVersion: '1.7',
    folderPattern: 'BASIC',
    archiveCompressionType: 'STORE',
    generator: 'TerraMesh Photogrammetry Workstation',
    generatedAt: new Date().toISOString(),
    lodLevel: preset.id,
    lodLabel: preset.label,
    textureResolutionPx: preset.textureDim,
    nodeCount: 1,
    triangleCount: numTris,
    vertexCount,
    crs: crs.epsg,
  };

  zip.file('3dSceneLayer.json', JSON.stringify(sceneLayerJson, null, 2));
  zip.file('metadata.json', JSON.stringify(slpkMetadata, null, 2));
  zip.file('nodepages/0.json', JSON.stringify(nodePage0, null, 2));
  zip.file('nodes/0/3dNodeIndexDocument.json', JSON.stringify(node0IndexDoc, null, 2));
  zip.file('nodes/0/geometries/0.bin', geomBuffer);
  zip.file('nodes/0/textures/0.jpg', texBytes);
  zip.file('nodes/0/textures/0_0.jpg', texBytes);

  // ESRI SLPK spec requires uncompressed STORE entries inside the archive
  return zip.generateAsync({
    type: 'blob',
    compression: 'STORE',
    mimeType: 'application/octet-stream',
  });
}
