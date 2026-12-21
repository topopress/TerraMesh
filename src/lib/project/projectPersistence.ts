import JSZip from 'jszip';
import type {
  AllProcessingOptions,
  CameraIntrinsics,
  ContourLine,
  ContourSettings,
  CRSDefinition,
  DroneImage,
  GroundControlPoint,
  LocalSiteCalibration,
  MeasurementItem,
  ProcessingTemplateId,
  RollingShutterState,
  StepCompletion,
  TerrainDataset,
  UnitSystem,
} from '../../types/photogrammetry';
import { DEFAULT_PROCESSING_OPTIONS } from '../../types/photogrammetry';
import { DEFAULT_CRS, METERS_TO_US_FT } from '../geospatial/crsDatabase';
import { CAMERA_PRESETS, DEFAULT_ROLLING_SHUTTER } from '../geospatial/cameraCalibration';
import { buildEmptyTerrainDataset } from '../geospatial/terrainEngine';
import { syncGcpsToTerrainDatum } from '../photogrammetry/sfmEngine';
import { triggerFileDownload } from '../exporters/orthoExporter';

export interface FullProjectState {
  id: string;
  name: string;
  projectDir: string;
  locationPath: string;
  template: ProcessingTemplateId;
  crs: CRSDefinition;
  unitSystem: UnitSystem;
  siteCalibration: LocalSiteCalibration;
  camera: CameraIntrinsics;
  rollingShutter: RollingShutterState;
  processingOptions: AllProcessingOptions;
  contourSettings: ContourSettings;
  completedSteps: StepCompletion;
  images: DroneImage[];
  gcps: GroundControlPoint[];
  measurements: MeasurementItem[];
  terrain: TerrainDataset;
  contours: ContourLine[];
  savedAt?: string;
}

export interface WorkspaceArtifactFile {
  relPath: string;
  data: Uint8Array;
}

export interface WorkspaceManifestV2 {
  format: 'TerraMeshProject';
  version: '2.0';
  id: string;
  name: string;
  projectDir: string;
  locationPath: string;
  template: ProcessingTemplateId;
  crs: CRSDefinition;
  unitSystem: UnitSystem;
  siteCalibration: LocalSiteCalibration;
  camera: CameraIntrinsics;
  rollingShutter: RollingShutterState;
  processingOptions: AllProcessingOptions;
  contourSettings: ContourSettings;
  completedSteps: StepCompletion;
  terrainMeta: {
    name: string;
    originLat: number;
    originLon: number;
    baseElevationM: number;
    widthM: number;
    depthM: number;
    gridCols: number;
    gridRows: number;
    minElevM: number;
    maxElevM: number;
    hasReconstructedSurface: boolean;
    tiePointCount: number;
    pointCloudCount: number;
    orthoWidth: number;
    orthoHeight: number;
    gsdCmPx: number;
    reoptimizedWithGcps: boolean;
    matchedPairsCount?: number;
    meanReprojErrorPx?: number;
    processedAt: string;
  };
  images: Array<Omit<DroneImage, 'previewUrl'>>;
  imageFiles: Array<{
    imageId: string;
    relPath: string;
    mimeType: string;
  }>;
  gcps: GroundControlPoint[];
  measurements: MeasurementItem[];
  artifacts: {
    tiePoints?: string;
    tieTracks?: string;
    pointCloud?: string;
    meshSurface?: string;
    dsm?: string;
    orthomosaic?: string;
    contours?: string;
  };
  savedAt: string;
}

interface DesktopWorkspaceBridge {
  isDesktop?: boolean;
  getDefaultProjectsDir?: () => Promise<string>;
  selectProjectFolder?: (defaultPath?: string) => Promise<string | null>;
  openProjectDialog?: (defaultPath?: string) => Promise<string | null>;
  saveProjectWorkspace?: (payload: {
    projectDir: string;
    manifestFileName: string;
    manifestJson: string;
    files: WorkspaceArtifactFile[];
  }) => Promise<{
    ok: boolean;
    projectDir?: string;
    projectFilePath?: string;
    sizeBytes?: number;
    error?: string;
  }>;
  loadProjectWorkspace?: (projectFilePath: string) => Promise<{
    ok: boolean;
    isZipArchive?: boolean;
    projectDir?: string;
    projectFilePath?: string;
    manifest?: Record<string, unknown>;
    files?: Record<string, Uint8Array>;
    zipBytes?: Uint8Array;
    error?: string;
  }>;
}

function getDesktopBridge(): DesktopWorkspaceBridge | undefined {
  if (typeof window === 'undefined') return undefined;
  return (window as Window & { terrameshDesktop?: DesktopWorkspaceBridge }).terrameshDesktop;
}

export function isDesktopEnvironment(): boolean {
  return Boolean(getDesktopBridge()?.isDesktop);
}

export function sanitizeProjectSlug(name: string): string {
  const clean = name.trim().replace(/[<>:"/\\|?*]+/g, '_');
  return clean || 'Untitled_Project';
}

// ---------- Binary Encoders / Decoders ----------

function writeMagic(view: DataView, magic: string): void {
  for (let i = 0; i < 4; i++) {
    view.setUint8(i, magic.charCodeAt(i));
  }
}

function readMagic(view: DataView): string {
  return String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3)
  );
}

function encodeTiePointsBin(terrain: TerrainDataset): Uint8Array {
  const count = terrain.tiePointCount;
  const posBytes = new Uint8Array(
    terrain.tiePointPositions.buffer,
    terrain.tiePointPositions.byteOffset,
    count * 3 * 4
  );
  const colBytes = new Uint8Array(
    terrain.tiePointColors.buffer,
    terrain.tiePointColors.byteOffset,
    count * 3
  );
  const out = new Uint8Array(12 + posBytes.byteLength + colBytes.byteLength);
  const dv = new DataView(out.buffer);
  writeMagic(dv, 'TMTP');
  dv.setUint32(4, 1, true);
  dv.setUint32(8, count, true);
  out.set(posBytes, 12);
  out.set(colBytes, 12 + posBytes.byteLength);
  return out;
}

function decodeTiePointsBin(bytes: Uint8Array): {
  tiePointCount: number;
  tiePointPositions: Float32Array;
  tiePointColors: Uint8Array;
} | null {
  if (bytes.byteLength < 12) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (readMagic(dv) !== 'TMTP') return null;
  const count = dv.getUint32(8, true);
  const posLen = count * 3 * 4;
  const colLen = count * 3;
  if (bytes.byteLength < 12 + posLen + colLen) return null;
  const posSlice = bytes.slice(12, 12 + posLen);
  const colSlice = bytes.slice(12 + posLen, 12 + posLen + colLen);
  return {
    tiePointCount: count,
    tiePointPositions: new Float32Array(posSlice.buffer),
    tiePointColors: colSlice,
  };
}

function encodePointCloudBin(terrain: TerrainDataset): Uint8Array {
  const count = terrain.pointCloudCount;
  const hasMask = Boolean(terrain.pointDisabledMask && terrain.pointDisabledMask.length === count);
  const posBytes = new Uint8Array(
    terrain.pointPositions.buffer,
    terrain.pointPositions.byteOffset,
    count * 3 * 4
  );
  const colBytes = new Uint8Array(
    terrain.pointColors.buffer,
    terrain.pointColors.byteOffset,
    count * 3
  );
  const clsBytes = new Uint8Array(
    terrain.pointClassifications.buffer,
    terrain.pointClassifications.byteOffset,
    count
  );
  const maskLen = hasMask ? count : 0;
  const totalLen = 16 + posBytes.byteLength + colBytes.byteLength + clsBytes.byteLength + maskLen;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  writeMagic(dv, 'TMPC');
  dv.setUint32(4, 1, true);
  dv.setUint32(8, count, true);
  dv.setUint32(12, hasMask ? 1 : 0, true);
  let off = 16;
  out.set(posBytes, off);
  off += posBytes.byteLength;
  out.set(colBytes, off);
  off += colBytes.byteLength;
  out.set(clsBytes, off);
  off += clsBytes.byteLength;
  if (hasMask && terrain.pointDisabledMask) {
    out.set(terrain.pointDisabledMask.subarray(0, count), off);
  }
  return out;
}

function decodePointCloudBin(bytes: Uint8Array): {
  pointCloudCount: number;
  pointPositions: Float32Array;
  pointColors: Uint8Array;
  pointClassifications: Uint8Array;
  pointDisabledMask: Uint8Array;
} | null {
  if (bytes.byteLength < 16) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (readMagic(dv) !== 'TMPC') return null;
  const count = dv.getUint32(8, true);
  const flags = dv.getUint32(12, true);
  const hasMask = (flags & 1) !== 0;
  const posLen = count * 3 * 4;
  const colLen = count * 3;
  const clsLen = count;
  const maskLen = hasMask ? count : 0;
  if (bytes.byteLength < 16 + posLen + colLen + clsLen + maskLen) return null;

  let off = 16;
  const posSlice = bytes.slice(off, off + posLen);
  off += posLen;
  const colSlice = bytes.slice(off, off + colLen);
  off += colLen;
  const clsSlice = bytes.slice(off, off + clsLen);
  off += clsLen;
  const maskSlice = hasMask ? bytes.slice(off, off + maskLen) : new Uint8Array(count);

  return {
    pointCloudCount: count,
    pointPositions: new Float32Array(posSlice.buffer),
    pointColors: colSlice,
    pointClassifications: clsSlice,
    pointDisabledMask: maskSlice,
  };
}

function encodeMeshSurfaceBin(terrain: TerrainDataset): Uint8Array {
  const cols = terrain.gridCols;
  const rows = terrain.gridRows;
  const n = cols * rows;
  const hasCov = Boolean(terrain.coverageMask && terrain.coverageMask.length === n);
  const flags = (hasCov ? 1 : 0) | (terrain.hasReconstructedSurface ? 2 : 0);

  const elevBytes = new Uint8Array(
    terrain.elevations.buffer,
    terrain.elevations.byteOffset,
    n * 4
  );
  const rgbBytes = new Uint8Array(
    terrain.rgbColors.buffer,
    terrain.rgbColors.byteOffset,
    n * 3
  );
  const covLen = hasCov ? n : 0;

  const out = new Uint8Array(20 + elevBytes.byteLength + rgbBytes.byteLength + covLen);
  const dv = new DataView(out.buffer);
  writeMagic(dv, 'TMMS');
  dv.setUint32(4, 1, true);
  dv.setUint32(8, cols, true);
  dv.setUint32(12, rows, true);
  dv.setUint32(16, flags, true);
  let off = 20;
  out.set(elevBytes, off);
  off += elevBytes.byteLength;
  out.set(rgbBytes, off);
  off += rgbBytes.byteLength;
  if (hasCov && terrain.coverageMask) {
    out.set(terrain.coverageMask.subarray(0, n), off);
  }
  return out;
}

function decodeMeshSurfaceBin(bytes: Uint8Array): {
  gridCols: number;
  gridRows: number;
  elevations: Float32Array;
  rgbColors: Uint8Array;
  coverageMask?: Uint8Array;
  hasReconstructedSurface: boolean;
} | null {
  if (bytes.byteLength < 20) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (readMagic(dv) !== 'TMMS') return null;
  const cols = dv.getUint32(8, true);
  const rows = dv.getUint32(12, true);
  const flags = dv.getUint32(16, true);
  const hasCov = (flags & 1) !== 0;
  const hasSurface = (flags & 2) !== 0;
  const n = cols * rows;
  const elevLen = n * 4;
  const rgbLen = n * 3;
  const covLen = hasCov ? n : 0;
  if (bytes.byteLength < 20 + elevLen + rgbLen + covLen) return null;

  let off = 20;
  const elevSlice = bytes.slice(off, off + elevLen);
  off += elevLen;
  const rgbSlice = bytes.slice(off, off + rgbLen);
  off += rgbLen;
  const covSlice = hasCov ? bytes.slice(off, off + covLen) : undefined;

  return {
    gridCols: cols,
    gridRows: rows,
    elevations: new Float32Array(elevSlice.buffer),
    rgbColors: rgbSlice,
    coverageMask: covSlice,
    hasReconstructedSurface: hasSurface,
  };
}

function encodeDsmBin(terrain: TerrainDataset): Uint8Array {
  const cols = terrain.gridCols;
  const rows = terrain.gridRows;
  const n = cols * rows;
  const hasCov = Boolean(terrain.coverageMask && terrain.coverageMask.length === n);
  const elevBytes = new Uint8Array(
    terrain.elevations.buffer,
    terrain.elevations.byteOffset,
    n * 4
  );
  const covLen = hasCov ? n : 0;

  const out = new Uint8Array(32 + elevBytes.byteLength + covLen);
  const dv = new DataView(out.buffer);
  writeMagic(dv, 'TMDS');
  dv.setUint32(4, 1, true);
  dv.setUint32(8, cols, true);
  dv.setUint32(12, rows, true);
  dv.setUint32(16, hasCov ? 1 : 0, true);
  dv.setFloat32(20, terrain.baseElevationM, true);
  dv.setFloat32(24, terrain.minElevM, true);
  dv.setFloat32(28, terrain.maxElevM, true);
  out.set(elevBytes, 32);
  if (hasCov && terrain.coverageMask) {
    out.set(terrain.coverageMask.subarray(0, n), 32 + elevBytes.byteLength);
  }
  return out;
}

function decodeDsmBin(bytes: Uint8Array): {
  gridCols: number;
  gridRows: number;
  baseElevationM: number;
  minElevM: number;
  maxElevM: number;
  elevations: Float32Array;
  coverageMask?: Uint8Array;
} | null {
  if (bytes.byteLength < 32) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (readMagic(dv) !== 'TMDS') return null;
  const cols = dv.getUint32(8, true);
  const rows = dv.getUint32(12, true);
  const hasCov = (dv.getUint32(16, true) & 1) !== 0;
  const baseElevationM = dv.getFloat32(20, true);
  const minElevM = dv.getFloat32(24, true);
  const maxElevM = dv.getFloat32(28, true);
  const n = cols * rows;
  const elevLen = n * 4;
  const covLen = hasCov ? n : 0;
  if (bytes.byteLength < 32 + elevLen + covLen) return null;

  const elevSlice = bytes.slice(32, 32 + elevLen);
  const covSlice = hasCov ? bytes.slice(32 + elevLen, 32 + elevLen + covLen) : undefined;
  return {
    gridCols: cols,
    gridRows: rows,
    baseElevationM,
    minElevM,
    maxElevM,
    elevations: new Float32Array(elevSlice.buffer),
    coverageMask: covSlice,
  };
}

function encodeOrthoBin(terrain: TerrainDataset): Uint8Array | null {
  if (!terrain.orthoRgba || !terrain.orthoWidth || !terrain.orthoHeight) return null;
  const w = terrain.orthoWidth;
  const h = terrain.orthoHeight;
  const byteLen = w * h * 4;
  if (terrain.orthoRgba.byteLength < byteLen) return null;

  const out = new Uint8Array(16 + byteLen);
  const dv = new DataView(out.buffer);
  writeMagic(dv, 'TMOR');
  dv.setUint32(4, 1, true);
  dv.setUint32(8, w, true);
  dv.setUint32(12, h, true);
  out.set(
    new Uint8Array(terrain.orthoRgba.buffer, terrain.orthoRgba.byteOffset, byteLen),
    16
  );
  return out;
}

function decodeOrthoBin(bytes: Uint8Array): {
  orthoWidth: number;
  orthoHeight: number;
  orthoRgba: Uint8ClampedArray;
} | null {
  if (bytes.byteLength < 16) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (readMagic(dv) !== 'TMOR') return null;
  const w = dv.getUint32(8, true);
  const h = dv.getUint32(12, true);
  const len = w * h * 4;
  if (bytes.byteLength < 16 + len) return null;
  const rgbaSlice = bytes.slice(16, 16 + len);
  return {
    orthoWidth: w,
    orthoHeight: h,
    orthoRgba: new Uint8ClampedArray(rgbaSlice.buffer),
  };
}

// ---------- Data URL <-> Binary Helpers ----------

function dataUrlToBinary(dataUrl: string): { mimeType: string; bytes: Uint8Array } | null {
  const match = /^data:([^;]+);base64,(.+)$/.exec(dataUrl);
  if (!match) return null;
  const mimeType = match[1] || 'image/jpeg';
  const b64 = match[2];
  if (typeof atob === 'function') {
    const binStr = atob(b64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) {
      bytes[i] = binStr.charCodeAt(i);
    }
    return { mimeType, bytes };
  }
  // Node / tsx fallback
  const buf = Buffer.from(b64, 'base64');
  return { mimeType, bytes: new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength) };
}

function binaryToDataUrl(bytes: Uint8Array, mimeType: string): string {
  if (typeof btoa === 'function') {
    const chunkSize = 0x4000;
    const chunks: string[] = [];
    for (let i = 0; i < bytes.length; i += chunkSize) {
      const sub = bytes.subarray(i, Math.min(bytes.length, i + chunkSize));
      let s = '';
      for (let j = 0; j < sub.length; j++) s += String.fromCharCode(sub[j]);
      chunks.push(s);
    }
    return `data:${mimeType};base64,${btoa(chunks.join(''))}`;
  }
  const buf = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return `data:${mimeType};base64,${buf.toString('base64')}`;
}

function mimeToExt(mimeType: string): string {
  if (mimeType.includes('png')) return 'png';
  if (mimeType.includes('webp')) return 'webp';
  return 'jpg';
}

// ---------- Structured Workspace Pack & Unpack ----------

export function packProjectWorkspaceFiles(state: FullProjectState): {
  manifestFileName: string;
  manifest: WorkspaceManifestV2;
  manifestJson: string;
  files: WorkspaceArtifactFile[];
} {
  const slug = sanitizeProjectSlug(state.name);
  const manifestFileName = `${slug}.tmproj`;
  const files: WorkspaceArtifactFile[] = [];
  const artifacts: WorkspaceManifestV2['artifacts'] = {};
  const textEncoder = new TextEncoder();

  // 1_initial/
  if (state.terrain.tiePointCount > 0 && state.terrain.tiePointPositions.length > 0) {
    const relPath = '1_initial/tie_points.bin';
    files.push({ relPath, data: encodeTiePointsBin(state.terrain) });
    artifacts.tiePoints = relPath;
  }
  if (state.terrain.tiePointTracks && state.terrain.tiePointTracks.length > 0) {
    const relPath = '1_initial/tie_tracks.json';
    files.push({
      relPath,
      data: textEncoder.encode(JSON.stringify(state.terrain.tiePointTracks)),
    });
    artifacts.tieTracks = relPath;
  }

  // 2_densification/
  if (state.terrain.pointCloudCount > 0 && state.terrain.pointPositions.length > 0) {
    const relPath = '2_densification/point_cloud.bin';
    files.push({ relPath, data: encodePointCloudBin(state.terrain) });
    artifacts.pointCloud = relPath;
  }
  if (
    state.terrain.gridCols > 0 &&
    state.terrain.gridRows > 0 &&
    state.terrain.elevations.length === state.terrain.gridCols * state.terrain.gridRows &&
    (state.terrain.hasReconstructedSurface || state.completedSteps.step2 || state.completedSteps.step3)
  ) {
    const relPath = '2_densification/mesh_surface.bin';
    files.push({ relPath, data: encodeMeshSurfaceBin(state.terrain) });
    artifacts.meshSurface = relPath;
  }

  // 3_dsm_ortho/
  if (
    state.terrain.gridCols > 0 &&
    state.terrain.gridRows > 0 &&
    state.terrain.elevations.length === state.terrain.gridCols * state.terrain.gridRows &&
    (state.completedSteps.step3 || state.terrain.hasReconstructedSurface)
  ) {
    const relPath = '3_dsm_ortho/dsm.bin';
    files.push({ relPath, data: encodeDsmBin(state.terrain) });
    artifacts.dsm = relPath;
  }
  const orthoBin = encodeOrthoBin(state.terrain);
  if (orthoBin) {
    const relPath = '3_dsm_ortho/orthomosaic.bin';
    files.push({ relPath, data: orthoBin });
    artifacts.orthomosaic = relPath;
  }
  if (state.contours.length > 0 || state.completedSteps.step3) {
    const relPath = '3_dsm_ortho/contours.json';
    files.push({
      relPath,
      data: textEncoder.encode(
        JSON.stringify({
          settings: state.contourSettings,
          unitSystem: state.unitSystem,
          contours: state.contours,
        })
      ),
    });
    artifacts.contours = relPath;
  }

  // images/ — persist attached drone photo binaries so reopening allows immediate GCP marking & re-processing
  const imageFiles: WorkspaceManifestV2['imageFiles'] = [];
  const cleanImages: Array<Omit<DroneImage, 'previewUrl'>> = state.images.map((im, idx) => {
    const { previewUrl, ...rest } = im;
    if (previewUrl) {
      const bin = dataUrlToBinary(previewUrl);
      if (bin) {
        const ext = mimeToExt(bin.mimeType);
        const relPath = `images/img_${String(idx).padStart(4, '0')}.${ext}`;
        files.push({ relPath, data: bin.bytes });
        imageFiles.push({ imageId: im.id, relPath, mimeType: bin.mimeType });
      }
    }
    return rest;
  });

  const savedAt = new Date().toISOString();
  const manifest: WorkspaceManifestV2 = {
    format: 'TerraMeshProject',
    version: '2.0',
    id: state.id,
    name: state.name,
    projectDir: state.projectDir,
    locationPath: state.locationPath,
    template: state.template,
    crs: state.crs,
    unitSystem: state.unitSystem,
    siteCalibration: state.siteCalibration,
    camera: state.camera,
    rollingShutter: state.rollingShutter,
    processingOptions: state.processingOptions,
    contourSettings: state.contourSettings,
    completedSteps: state.completedSteps,
    terrainMeta: {
      name: state.terrain.name,
      originLat: state.terrain.originLat,
      originLon: state.terrain.originLon,
      baseElevationM: state.terrain.baseElevationM,
      widthM: state.terrain.widthM,
      depthM: state.terrain.depthM,
      gridCols: state.terrain.gridCols,
      gridRows: state.terrain.gridRows,
      minElevM: state.terrain.minElevM,
      maxElevM: state.terrain.maxElevM,
      hasReconstructedSurface: Boolean(state.terrain.hasReconstructedSurface),
      tiePointCount: state.terrain.tiePointCount,
      pointCloudCount: state.terrain.pointCloudCount,
      orthoWidth: state.terrain.orthoWidth ?? 0,
      orthoHeight: state.terrain.orthoHeight ?? 0,
      gsdCmPx: state.terrain.gsdCmPx,
      reoptimizedWithGcps: Boolean(state.terrain.reoptimizedWithGcps),
      matchedPairsCount: state.terrain.matchedPairsCount,
      meanReprojErrorPx: state.terrain.meanReprojErrorPx,
      processedAt: state.terrain.processedAt,
    },
    images: cleanImages,
    imageFiles,
    gcps: state.gcps,
    measurements: state.measurements,
    artifacts,
    savedAt,
  };

  return {
    manifestFileName,
    manifest,
    manifestJson: JSON.stringify(manifest, null, 2),
    files,
  };
}

export function unpackProjectWorkspaceFiles(
  manifestRaw: Record<string, unknown>,
  filesMap: Record<string, Uint8Array>,
  overridePaths?: { projectDir?: string; locationPath?: string }
): FullProjectState {
  const textDecoder = new TextDecoder();
  const isV2 = manifestRaw.version === '2.0' && Boolean(manifestRaw.terrainMeta);

  const unitSystem: UnitSystem =
    manifestRaw.unitSystem === 'metric' || manifestRaw.unitSystem === 'us_ft'
      ? manifestRaw.unitSystem
      : 'us_ft';
  const crs: CRSDefinition = (manifestRaw.crs as CRSDefinition) || DEFAULT_CRS;
  const name = String(manifestRaw.name || 'Untitled Project');
  const id = String(manifestRaw.id || `proj_${Date.now()}`);
  const projectDir = overridePaths?.projectDir || String(manifestRaw.projectDir || '');
  const locationPath =
    overridePaths?.locationPath || String(manifestRaw.locationPath || `${name}.tmproj`);
  const template: ProcessingTemplateId =
    (manifestRaw.template as ProcessingTemplateId) || '3d_maps';

  const defaultContourSettings: ContourSettings = {
    enabled: true,
    intervalM: unitSystem === 'us_ft' ? 1 / METERS_TO_US_FT : 0.5,
    resolutionM: unitSystem === 'us_ft' ? 0.5 / METERS_TO_US_FT : 0.25,
    baseElevationM: 0,
    majorIndexEvery: 5,
    minVertices: 4,
    smoothingPasses: 0,
    includeLabels: true,
  };

  const contourSettings: ContourSettings = manifestRaw.contourSettings
    ? { ...defaultContourSettings, ...(manifestRaw.contourSettings as Partial<ContourSettings>) }
    : defaultContourSettings;

  const camera: CameraIntrinsics = (manifestRaw.camera as CameraIntrinsics) || CAMERA_PRESETS[0];
  const rollingShutter: RollingShutterState =
    (manifestRaw.rollingShutter as RollingShutterState) || DEFAULT_ROLLING_SHUTTER;

  const savedOpts = manifestRaw.processingOptions as Partial<AllProcessingOptions> | undefined;
  const processingOptions: AllProcessingOptions = {
    step1: { ...DEFAULT_PROCESSING_OPTIONS.step1, ...(savedOpts?.step1 || {}) },
    step2: { ...DEFAULT_PROCESSING_OPTIONS.step2, ...(savedOpts?.step2 || {}) },
    step3: { ...DEFAULT_PROCESSING_OPTIONS.step3, ...(savedOpts?.step3 || {}) },
  };

  // Reattach binary image previews from images/ folder
  const imageFileIndex = new Map<string, { relPath: string; mimeType: string }>();
  if (Array.isArray(manifestRaw.imageFiles)) {
    for (const entry of manifestRaw.imageFiles as Array<{
      imageId?: string;
      relPath?: string;
      mimeType?: string;
    }>) {
      if (entry?.imageId && entry.relPath) {
        imageFileIndex.set(entry.imageId, {
          relPath: entry.relPath,
          mimeType: entry.mimeType || 'image/jpeg',
        });
      }
    }
  }

  const rawImages: DroneImage[] = Array.isArray(manifestRaw.images)
    ? (manifestRaw.images as DroneImage[]).map((im) => {
        const ref = imageFileIndex.get(im.id);
        const bytes = ref ? filesMap[ref.relPath] : undefined;
        return bytes
          ? { ...im, previewUrl: binaryToDataUrl(bytes, ref!.mimeType) }
          : { ...im };
      })
    : [];

  // Reconstruct TerrainDataset from v2 structured artifacts or legacy v1 metadata
  const tm = (manifestRaw.terrainMeta || {}) as Partial<WorkspaceManifestV2['terrainMeta']>;
  const originLat = isV2
    ? Number(tm.originLat ?? 40.015)
    : Number(manifestRaw.originLat ?? 40.015);
  const originLon = isV2
    ? Number(tm.originLon ?? -105.2705)
    : Number(manifestRaw.originLon ?? -105.2705);
  const baseElevationM = isV2
    ? Number(tm.baseElevationM ?? 0)
    : Number(manifestRaw.baseElevationM ?? 0);

  const terrain = buildEmptyTerrainDataset({
    name,
    originLat,
    originLon,
    baseElevationM,
    images: rawImages,
  });

  if (isV2) {
    if (typeof tm.widthM === 'number' && tm.widthM > 0) terrain.widthM = tm.widthM;
    if (typeof tm.depthM === 'number' && tm.depthM > 0) terrain.depthM = tm.depthM;
    if (typeof tm.minElevM === 'number') terrain.minElevM = tm.minElevM;
    if (typeof tm.maxElevM === 'number') terrain.maxElevM = tm.maxElevM;
    if (typeof tm.gsdCmPx === 'number') terrain.gsdCmPx = tm.gsdCmPx;
    if (typeof tm.reoptimizedWithGcps === 'boolean') {
      terrain.reoptimizedWithGcps = tm.reoptimizedWithGcps;
    }
    if (typeof tm.matchedPairsCount === 'number') {
      terrain.matchedPairsCount = tm.matchedPairsCount;
    }
    if (typeof tm.meanReprojErrorPx === 'number') {
      terrain.meanReprojErrorPx = tm.meanReprojErrorPx;
    }
    if (typeof tm.processedAt === 'string') terrain.processedAt = tm.processedAt;
  }

  const artifacts = (manifestRaw.artifacts || {}) as WorkspaceManifestV2['artifacts'];

  // 1_initial/tie_points.bin
  if (artifacts.tiePoints && filesMap[artifacts.tiePoints]) {
    const tp = decodeTiePointsBin(filesMap[artifacts.tiePoints]);
    if (tp) {
      terrain.tiePointCount = tp.tiePointCount;
      terrain.tiePointPositions = tp.tiePointPositions;
      terrain.tiePointColors = tp.tiePointColors;
    }
  }

  // 1_initial/tie_tracks.json
  if (artifacts.tieTracks && filesMap[artifacts.tieTracks]) {
    try {
      const tracks = JSON.parse(textDecoder.decode(filesMap[artifacts.tieTracks]));
      if (Array.isArray(tracks)) {
        terrain.tiePointTracks = tracks;
      }
    } catch {
      // Ignore corrupt tracks
    }
  }

  // 2_densification/point_cloud.bin
  if (artifacts.pointCloud && filesMap[artifacts.pointCloud]) {
    const pc = decodePointCloudBin(filesMap[artifacts.pointCloud]);
    if (pc) {
      terrain.pointCloudCount = pc.pointCloudCount;
      terrain.pointPositions = pc.pointPositions;
      terrain.pointColors = pc.pointColors;
      terrain.pointClassifications = pc.pointClassifications;
      terrain.pointDisabledMask = pc.pointDisabledMask;
    }
  }

  // 2_densification/mesh_surface.bin
  if (artifacts.meshSurface && filesMap[artifacts.meshSurface]) {
    const ms = decodeMeshSurfaceBin(filesMap[artifacts.meshSurface]);
    if (ms) {
      terrain.gridCols = ms.gridCols;
      terrain.gridRows = ms.gridRows;
      terrain.elevations = ms.elevations;
      terrain.rgbColors = ms.rgbColors;
      terrain.coverageMask = ms.coverageMask;
      terrain.hasReconstructedSurface = ms.hasReconstructedSurface;
    }
  }

  // 3_dsm_ortho/dsm.bin (overrides DSM elevation bounds if mesh wasn't saved or DSM was updated)
  if (artifacts.dsm && filesMap[artifacts.dsm]) {
    const dsm = decodeDsmBin(filesMap[artifacts.dsm]);
    if (dsm) {
      terrain.gridCols = dsm.gridCols;
      terrain.gridRows = dsm.gridRows;
      terrain.baseElevationM = dsm.baseElevationM;
      terrain.minElevM = dsm.minElevM;
      terrain.maxElevM = dsm.maxElevM;
      terrain.elevations = dsm.elevations;
      if (dsm.coverageMask) terrain.coverageMask = dsm.coverageMask;
      if (!terrain.rgbColors || terrain.rgbColors.length !== dsm.gridCols * dsm.gridRows * 3) {
        terrain.rgbColors = new Uint8Array(dsm.gridCols * dsm.gridRows * 3);
      }
      terrain.hasReconstructedSurface = true;
    }
  }

  // 3_dsm_ortho/orthomosaic.bin
  if (artifacts.orthomosaic && filesMap[artifacts.orthomosaic]) {
    const ortho = decodeOrthoBin(filesMap[artifacts.orthomosaic]);
    if (ortho) {
      terrain.orthoWidth = ortho.orthoWidth;
      terrain.orthoHeight = ortho.orthoHeight;
      terrain.orthoRgba = ortho.orthoRgba;
    }
  }

  // 3_dsm_ortho/contours.json
  let contours: ContourLine[] = [];
  if (artifacts.contours && filesMap[artifacts.contours]) {
    try {
      const parsedContours = JSON.parse(textDecoder.decode(filesMap[artifacts.contours]));
      if (Array.isArray(parsedContours?.contours)) {
        contours = parsedContours.contours;
      }
    } catch {
      // Contours can always be regenerated from DSM
    }
  }

  const rawCompleted = manifestRaw.completedSteps as Partial<StepCompletion> | undefined;
  const completedSteps: StepCompletion = isV2
    ? {
        step1: Boolean(rawCompleted?.step1 || terrain.tiePointCount > 0),
        step2: Boolean(rawCompleted?.step2 || terrain.pointCloudCount > 0),
        step3: Boolean(rawCompleted?.step3 || (terrain.orthoWidth && terrain.orthoHeight)),
      }
    : { step1: false, step2: false, step3: false };

  const gcps: GroundControlPoint[] = syncGcpsToTerrainDatum(
    Array.isArray(manifestRaw.gcps) ? (manifestRaw.gcps as GroundControlPoint[]) : [],
    terrain.originLat,
    terrain.originLon,
    terrain.baseElevationM
  );
  const measurements: MeasurementItem[] = Array.isArray(manifestRaw.measurements)
    ? (manifestRaw.measurements as MeasurementItem[])
    : [];

  const siteCalibration: LocalSiteCalibration = manifestRaw.siteCalibration
    ? (manifestRaw.siteCalibration as LocalSiteCalibration)
    : {
        enabled: false,
        originLat: terrain.originLat,
        originLon: terrain.originLon,
        falseEasting: 50000,
        falseNorthing: 50000,
        rotationDeg: 0,
        scaleFactor: 1.0,
        geoidOffsetM: 0,
      };

  return {
    id,
    name,
    projectDir,
    locationPath,
    template,
    crs,
    unitSystem,
    siteCalibration,
    camera,
    rollingShutter,
    processingOptions,
    contourSettings,
    completedSteps,
    images: rawImages,
    gcps,
    measurements,
    terrain,
    contours,
    savedAt: typeof manifestRaw.savedAt === 'string' ? manifestRaw.savedAt : undefined,
  };
}

// ---------- IndexedDB Local Workspace Cache (Web + Desktop Recent Fast-Resume) ----------

const IDB_NAME = 'terramesh_workspaces_v2';
const IDB_STORE = 'workspaces';

interface CachedWorkspaceRecord {
  id: string;
  manifest: WorkspaceManifestV2;
  files: Record<string, Uint8Array>;
  savedAt: string;
}

function openWorkspaceDb(): Promise<IDBDatabase | null> {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  return new Promise((resolve) => {
    try {
      const req = indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE, { keyPath: 'id' });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function putWorkspaceCache(
  id: string,
  manifest: WorkspaceManifestV2,
  files: WorkspaceArtifactFile[]
): Promise<void> {
  const db = await openWorkspaceDb();
  if (!db) return;
  const filesObj: Record<string, Uint8Array> = {};
  for (const f of files) filesObj[f.relPath] = f.data;
  const rec: CachedWorkspaceRecord = {
    id,
    manifest,
    files: filesObj,
    savedAt: manifest.savedAt,
  };
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).put(rec);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export async function loadProjectByIdFromCache(projectId: string): Promise<FullProjectState | null> {
  const db = await openWorkspaceDb();
  if (!db) return null;
  const rec = await new Promise<CachedWorkspaceRecord | null>((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readonly');
      const req = tx.objectStore(IDB_STORE).get(projectId);
      req.onsuccess = () => resolve((req.result as CachedWorkspaceRecord) || null);
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  if (!rec || !rec.manifest) return null;
  return unpackProjectWorkspaceFiles(
    rec.manifest as unknown as Record<string, unknown>,
    rec.files || {}
  );
}

export async function deleteProjectFromCache(projectId: string): Promise<void> {
  const db = await openWorkspaceDb();
  if (!db) return;
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(IDB_STORE, 'readwrite');
      tx.objectStore(IDB_STORE).delete(projectId);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

// ---------- Browser ZIP Archive Pack / Unpack (Identical Folder Hierarchy) ----------

export async function packProjectToZipBlob(state: FullProjectState): Promise<{
  blob: Blob;
  fileName: string;
  sizeBytes: number;
}> {
  const packed = packProjectWorkspaceFiles(state);
  const zip = new JSZip();
  zip.file(packed.manifestFileName, packed.manifestJson, { compression: 'STORE' });
  // Ensure empty folders exist even before Steps 1-3 finish
  zip.folder('1_initial');
  zip.folder('2_densification');
  zip.folder('3_dsm_ortho');
  for (const entry of packed.files) {
    zip.file(entry.relPath, entry.data, { compression: 'STORE' });
  }
  const blob = await zip.generateAsync({
    type: 'blob',
    compression: 'STORE',
  });
  return {
    blob,
    fileName: packed.manifestFileName,
    sizeBytes: blob.size,
  };
}

export async function unpackProjectFromZipBytes(
  zipBytes: Uint8Array | ArrayBuffer,
  overridePaths?: { projectDir?: string; locationPath?: string }
): Promise<FullProjectState> {
  const zip = await JSZip.loadAsync(zipBytes);
  const tmprojEntry = Object.values(zip.files).find(
    (f) => !f.dir && f.name.toLowerCase().endsWith('.tmproj')
  );
  if (!tmprojEntry) {
    throw new Error('Archive does not contain a .tmproj project manifest.');
  }
  const manifestText = await tmprojEntry.async('text');
  const manifest = JSON.parse(manifestText) as Record<string, unknown>;

  const filesMap: Record<string, Uint8Array> = {};
  for (const [entryName, entry] of Object.entries(zip.files)) {
    if (entry.dir || entryName === tmprojEntry.name) continue;
    const normalized = entryName.replace(/\\/g, '/').replace(/^\/+/, '');
    filesMap[normalized] = await entry.async('uint8array');
  }

  return unpackProjectWorkspaceFiles(manifest, filesMap, overridePaths);
}

// ---------- High-Level Save / Open API for App.tsx ----------

export async function saveProjectWorkspace(
  state: FullProjectState,
  triggerBrowserDownload: boolean
): Promise<{
  ok: boolean;
  savedPath: string;
  mode: 'desktop' | 'browser';
  sizeBytes: number;
  error?: string;
}> {
  const packed = packProjectWorkspaceFiles(state);
  let totalBytes = new TextEncoder().encode(packed.manifestJson).byteLength;
  for (const f of packed.files) totalBytes += f.data.byteLength;

  // Always cache full workspace in IndexedDB for instant Recent Projects resume
  await putWorkspaceCache(state.id, packed.manifest, packed.files);

  const bridge = getDesktopBridge();
  if (bridge?.isDesktop && bridge.saveProjectWorkspace) {
    let targetDir = state.projectDir;
    if (!targetDir) {
      const base = bridge.getDefaultProjectsDir
        ? await bridge.getDefaultProjectsDir()
        : 'C:\\Users\\Public\\Documents\\TerraMesh\\Projects';
      const sep = base.includes('/') && !base.includes('\\') ? '/' : '\\';
      targetDir = `${base.replace(/[\\/]+$/, '')}${sep}${sanitizeProjectSlug(state.name)}`;
    }

    const res = await bridge.saveProjectWorkspace({
      projectDir: targetDir,
      manifestFileName: packed.manifestFileName,
      manifestJson: packed.manifestJson,
      files: packed.files,
    });

    if (!res.ok) {
      return {
        ok: false,
        savedPath: state.locationPath,
        mode: 'desktop',
        sizeBytes: totalBytes,
        error: res.error || 'Failed to save workspace to disk.',
      };
    }

    return {
      ok: true,
      savedPath: res.projectFilePath || state.locationPath,
      mode: 'desktop',
      sizeBytes: res.sizeBytes ?? totalBytes,
    };
  }

  if (triggerBrowserDownload) {
    const { blob, fileName, sizeBytes } = await packProjectToZipBlob(state);
    triggerFileDownload(blob, fileName);
    return {
      ok: true,
      savedPath: fileName,
      mode: 'browser',
      sizeBytes,
    };
  }

  return {
    ok: true,
    savedPath: state.locationPath,
    mode: 'browser',
    sizeBytes: totalBytes,
  };
}

export async function loadProjectFromDesktopPath(
  tmprojPath: string
): Promise<FullProjectState | null> {
  const bridge = getDesktopBridge();
  if (!bridge?.isDesktop || !bridge.loadProjectWorkspace) return null;
  const res = await bridge.loadProjectWorkspace(tmprojPath);
  if (!res.ok) return null;

  if (res.isZipArchive && res.zipBytes) {
    return unpackProjectFromZipBytes(res.zipBytes, {
      projectDir: res.projectDir,
      locationPath: res.projectFilePath,
    });
  }

  if (!res.manifest) return null;
  return unpackProjectWorkspaceFiles(res.manifest, res.files || {}, {
    projectDir: res.projectDir,
    locationPath: res.projectFilePath,
  });
}

export async function openDesktopProjectDialog(defaultPath?: string): Promise<string | null> {
  const bridge = getDesktopBridge();
  if (!bridge?.isDesktop || !bridge.openProjectDialog) return null;
  return bridge.openProjectDialog(defaultPath);
}

export async function loadProjectFromBrowserFile(file: File): Promise<FullProjectState> {
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  const isZip =
    bytes.length >= 4 &&
    bytes[0] === 0x50 &&
    bytes[1] === 0x4b &&
    bytes[2] === 0x03 &&
    bytes[3] === 0x04;

  if (isZip) {
    return unpackProjectFromZipBytes(bytes, {
      locationPath: file.name,
    });
  }

  const text = new TextDecoder().decode(bytes);
  const parsed = JSON.parse(text) as Record<string, unknown>;
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Invalid .tmproj file format.');
  }
  return unpackProjectWorkspaceFiles(parsed, {}, { locationPath: file.name });
}
