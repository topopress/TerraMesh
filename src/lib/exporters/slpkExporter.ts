import JSZip from 'jszip';
import type { CRSDefinition, TerrainDataset } from '../../types/photogrammetry';
import { localToWGS84 } from '../geospatial/crsDatabase';
import { renderOrthomosaicCanvas } from '../geospatial/terrainEngine';

/**
 * Exports the reconstructed 3D textured terrain mesh as an ESRI I3S 1.7 Scene Layer Package (.slpk).
 * Uses uncompressed ZIP STORE mode as required by the ESRI SLPK specification for direct
 * ArcGIS Pro / ArcGIS Online ingestion, containing:
 *  - 3dSceneLayer.json (I3S IntegratedMesh metadata, spatial reference, material & geometry definitions)
 *  - nodepages/0.json (Bounding sphere OBB & mesh resource index)
 *  - nodes/root/geometries/0.bin (Binary I3S vertex positions, normals, and UV0 buffer)
 *  - nodes/root/textures/0_0.jpg (Embedded JPEG aerial orthomosaic texture)
 *  - metadata.json (SLPK archive descriptor)
 */
export async function exportMeshToSLPK(
  terrain: TerrainDataset,
  crs: CRSDefinition
): Promise<Blob> {
  const zip = new JSZip();

  // Decimate terrain slightly to a clean ~96x80 triangulated mesh for responsive I3S geometry payload
  const stepC = Math.max(1, Math.floor(terrain.gridCols / 96));
  const stepR = Math.max(1, Math.floor(terrain.gridRows / 80));
  const cols = Math.floor((terrain.gridCols - 1) / stepC) + 1;
  const rows = Math.floor((terrain.gridRows - 1) / stepR) + 1;

  const numQuads = (cols - 1) * (rows - 1);
  const numTris = numQuads * 2;
  const vertexCount = numTris * 3;

  // I3S binary geometry header (8 bytes: vertexCount uint32, featureCount uint32)
  // followed by positions (Float32 x3), normals (Float32 x3), uv0 (Float32 x2)
  const headerBytes = 8;
  const posBytes = vertexCount * 12;
  const normBytes = vertexCount * 12;
  const uvBytes = vertexCount * 8;
  const geomBuffer = new ArrayBuffer(headerBytes + posBytes + normBytes + uvBytes);
  const geomView = new DataView(geomBuffer);
  geomView.setUint32(0, vertexCount, true);
  geomView.setUint32(4, 1, true); // 1 integrated mesh feature

  const posArr = new Float32Array(geomBuffer, headerBytes, vertexCount * 3);
  const normArr = new Float32Array(geomBuffer, headerBytes + posBytes, vertexCount * 3);
  const uvArr = new Float32Array(geomBuffer, headerBytes + posBytes + normBytes, vertexCount * 2);

  const getVertex = (rc: number, rr: number) => {
    const srcC = Math.min(terrain.gridCols - 1, rc * stepC);
    const srcR = Math.min(terrain.gridRows - 1, rr * stepR);
    const u = srcC / (terrain.gridCols - 1);
    const v = srcR / (terrain.gridRows - 1);
    const x = -terrain.widthM / 2 + u * terrain.widthM;
    const z = -terrain.depthM / 2 + v * terrain.depthM;
    const y = terrain.elevations[srcR * terrain.gridCols + srcC];
    // I3S uses X=East, Y=North (-z), Z=Up (y)
    return { x, y: -z, z: y, u, v: 1 - v };
  };

  let vIdx = 0;
  const pushTri = (
    a: { x: number; y: number; z: number; u: number; v: number },
    b: { x: number; y: number; z: number; u: number; v: number },
    c: { x: number; y: number; z: number; u: number; v: number }
  ) => {
    // Compute face normal
    const ux = b.x - a.x,
      uy = b.y - a.y,
      uz = b.z - a.z;
    const vx = c.x - a.x,
      vy = c.y - a.y,
      vz = c.z - a.z;
    let nx = uy * vz - uz * vy;
    let ny = uz * vx - ux * vz;
    let nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz) || 1;
    nx /= len;
    ny /= len;
    nz /= len;

    const verts = [a, b, c];
    for (const p of verts) {
      posArr[vIdx * 3] = p.x;
      posArr[vIdx * 3 + 1] = p.y;
      posArr[vIdx * 3 + 2] = p.z;

      normArr[vIdx * 3] = nx;
      normArr[vIdx * 3 + 1] = ny;
      normArr[vIdx * 3 + 2] = nz;

      uvArr[vIdx * 2] = p.u;
      uvArr[vIdx * 2 + 1] = p.v;
      vIdx++;
    }
  };

  for (let r = 0; r < rows - 1; r++) {
    for (let c = 0; c < cols - 1; c++) {
      const p00 = getVertex(c, r);
      const p10 = getVertex(c + 1, r);
      const p01 = getVertex(c, r + 1);
      const p11 = getVertex(c + 1, r + 1);
      pushTri(p00, p10, p11);
      pushTri(p00, p11, p01);
    }
  }

  // Generate embedded JPEG texture from orthomosaic
  const orthoCanvas = renderOrthomosaicCanvas(terrain, 'rgb', 1024, 1024);
  const texBlob: Blob = await new Promise((resolve) =>
    orthoCanvas.toBlob((b) => resolve(b || new Blob()), 'image/jpeg', 0.9)
  );
  const texBytes = await texBlob.arrayBuffer();

  const sw = localToWGS84(
    -terrain.widthM / 2,
    terrain.minElevM,
    terrain.depthM / 2,
    terrain.originLat,
    terrain.originLon,
    terrain.baseElevationM
  );
  const ne = localToWGS84(
    terrain.widthM / 2,
    terrain.maxElevM,
    -terrain.depthM / 2,
    terrain.originLat,
    terrain.originLon,
    terrain.baseElevationM
  );

  const wkid = parseInt(crs.epsg.replace(/\D/g, ''), 10) || 4326;
  const radius = Math.hypot(terrain.widthM / 2, terrain.depthM / 2, (terrain.maxElevM - terrain.minElevM) / 2);

  const sceneLayerJson = {
    id: 0,
    version: '1.7',
    name: terrain.name,
    alias: terrain.name,
    layerType: 'IntegratedMesh',
    spatialReference: {
      wkid: 4326,
      latestWkid: 4326,
      vcsWkid: 5773,
      sourceProjectWkid: wkid,
      sourceProjectCRS: crs.name,
    },
    heightModelInfo: {
      heightModel: 'gravity_related_height',
      vertCRS: 'EGM96_Geoid',
      heightUnit: 'meter',
    },
    fullExtent: {
      xmin: sw.lon,
      ymin: sw.lat,
      xmax: ne.lon,
      ymax: ne.lat,
      zmin: sw.elevationM,
      zmax: ne.elevationM,
      spatialReference: { wkid: 4326 },
    },
    store: {
      id: 'terramesh-i3s-store',
      profile: 'meshpyramids',
      version: '1.7',
      rootNode: './nodes/root',
      extent: [sw.lon, sw.lat, ne.lon, ne.lat],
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
        ordering: ['position', 'normal', 'uv0'],
        vertexAttributes: {
          position: { valueType: 'Float32', valuesPerElement: 3 },
          normal: { valueType: 'Float32', valuesPerElement: 3 },
          uv0: { valueType: 'Float32', valuesPerElement: 2 },
        },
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
        doubleSided: false,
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
          },
        ],
      },
    ],
  };

  const nodePage0 = {
    nodes: [
      {
        index: 0,
        obb: {
          center: [
            terrain.originLon,
            terrain.originLat,
            terrain.baseElevationM + (terrain.minElevM + terrain.maxElevM) * 0.5,
          ],
          halfSize: [terrain.widthM / 2, terrain.depthM / 2, (terrain.maxElevM - terrain.minElevM) / 2],
          quaternion: [0, 0, 0, 1],
        },
        mbs: [
          terrain.originLon,
          terrain.originLat,
          terrain.baseElevationM + (terrain.minElevM + terrain.maxElevM) * 0.5,
          radius,
        ],
        mesh: {
          material: { definition: 0, resource: 0 },
          geometry: { definition: 0, resource: 0, vertexCount },
        },
      },
    ],
  };

  const slpkMetadata = {
    I3SVersion: '1.7',
    folderPattern: 'BASIC',
    archiveCompressionType: 'STORE',
    generator: 'TerraMesh Photogrammetry Workstation',
    generatedAt: new Date().toISOString(),
    nodeCount: 1,
    triangleCount: numTris,
    vertexCount,
    crs: crs.epsg,
  };

  zip.file('3dSceneLayer.json', JSON.stringify(sceneLayerJson, null, 2));
  zip.file('metadata.json', JSON.stringify(slpkMetadata, null, 2));
  zip.file('nodepages/0.json', JSON.stringify(nodePage0, null, 2));
  zip.file('nodes/root/geometries/0.bin', geomBuffer);
  zip.file('nodes/root/textures/0_0.jpg', texBytes);

  // ESRI SLPK spec requires uncompressed STORE entries inside the archive
  return zip.generateAsync({
    type: 'blob',
    compression: 'STORE',
    mimeType: 'application/octet-stream',
  });
}
