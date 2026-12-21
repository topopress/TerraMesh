export type WorkspaceTab = 'raycloud' | 'orthomosaic' | 'gcps' | 'images' | 'calibration' | 'export';

export type UnitSystem = 'metric' | 'us_ft';

export type MeasurementMode = 'orbit' | 'distance' | 'area' | 'volume';

export type ShadingMode = 'rgb' | 'elevation' | 'slope';

export type VolumeBasePlane = 'triangulated' | 'lowest' | 'highest' | 'mean' | 'custom';

export interface CRSDefinition {
  id: string;
  epsg: string;
  name: string;
  state?: string;
  zone?: string;
  category: 'state_plane_m' | 'state_plane_ft' | 'utm' | 'geographic' | 'custom';
  units: 'm' | 'us-ft' | 'ft' | 'deg';
  proj4: string;
  wkt?: string;
  datum: string;
}

export interface LocalSiteCalibration {
  enabled: boolean;
  originLat: number;
  originLon: number;
  falseEasting: number;
  falseNorthing: number;
  rotationDeg: number;
  scaleFactor: number;
  geoidOffsetM: number;
}

export interface CameraIntrinsics {
  id: string;
  name: string;
  make: string;
  model: string;
  sensorWidthMm: number;
  sensorHeightMm: number;
  imageWidthPx: number;
  imageHeightPx: number;
  focalLengthMm: number;
  focalLengthPx: number;
  cxPx: number;
  cyPx: number;
  r1: number;
  r2: number;
  r3: number;
  t1: number;
  t2: number;
  shutterModel: 'global' | 'linear_rolling';
  readoutTimeMs: number;
  calibrated: boolean;
  initialReprojErrorPx: number;
  optimizedReprojErrorPx: number;
}

export interface RollingShutterState {
  enabled: boolean;
  readoutTimeMs: number;
  droneSpeedMs: number;
  flightHeadingDeg: number;
  yawRateDegS: number;
  pitchRateDegS: number;
  rollRateDegS: number;
  avgPixelShiftBefore: number;
  avgPixelShiftAfter: number;
}

export interface DroneImage {
  id: string;
  filename: string;
  width: number;
  height: number;
  lat: number;
  lon: number;
  altitudeM: number;
  // Local scene meters relative to survey center
  localX: number;
  localY: number; // elevation up in Three.js
  localZ: number;
  omegaDeg: number;
  phiDeg: number;
  kappaDeg: number;
  focalLengthMm: number;
  focalLength35mm?: number;
  sensorWidthMm?: number;
  relativeAltitudeM?: number;
  cameraModel: string;
  timestamp: string;
  enabled?: boolean; // Defaults to true when omitted; false excludes image from Steps 1-3 & Reoptimize
  calibrated: boolean;
  previewUrl?: string; // Data URL for uploaded real drone image
  isUserUpload?: boolean;
  keypointsCount: number;
}

export interface GCPImageMark {
  imageId: string;
  u: number; // normalized 0..1 across image width
  v: number; // normalized 0..1 across image height
  reprojectionErrorPx: number;
  verified: boolean;
}

export interface GroundControlPoint {
  id: string;
  label: string;
  type: '3d_gcp' | '2d_gcp' | 'checkpoint';
  // Stored in WGS84 + elevation in meters for cross-CRS reprojection & local scene alignment
  lat: number;
  lon: number;
  elevationM: number;
  // Original coordinates in the CRS the GCP was imported/entered in (prevents double conversion & drift)
  sourceCoords?: {
    crsId: string;
    easting: number;
    northing: number;
    elevation: number;
    unitLabel: string;
  };
  // True surveyed local scene coordinates (meters relative to survey center & terrain.baseElevationM)
  localX: number;
  localY: number;
  localZ: number;
  // Live triangulated 3D position computed from 2+ image target clicks (shown in rayCloud before/after Reoptimize)
  computedLocalX?: number;
  computedLocalY?: number;
  computedLocalZ?: number;
  accuracyHorizM: number;
  accuracyVertM: number;
  errorXm: number;
  errorYm: number;
  errorZm: number;
  marks: GCPImageMark[];
}

export interface SurveyPoint3D {
  x: number; // local meters East (+X)
  y: number; // local meters Elevation (+Y)
  z: number; // local meters South (+Z in Three.js, so North = -Z)
}

export interface MeasurementItem {
  id: string;
  name: string;
  type: 'distance' | 'area' | 'volume';
  points: SurveyPoint3D[];
  color: string;
  // Computed metrics (in meters / m^2 / m^3)
  distance2DM: number;
  distance3DM: number;
  elevationDeltaM: number;
  gradePct: number;
  area2DM2: number;
  area3DM2: number;
  perimeterM: number;
  // Volume-specific
  basePlane: VolumeBasePlane;
  customBaseElevationM: number;
  cutVolumeM3: number;
  fillVolumeM3: number;
  netVolumeM3: number;
  baseElevationUsedM: number;
}

export interface ContourSettings {
  enabled: boolean;
  intervalM: number;
  resolutionM: number;
  baseElevationM?: number; // optional base contour offset in meters (default 0)
  majorIndexEvery: number;
  minVertices: number;
  smoothingPasses: number;
  includeLabels: boolean;
}

export interface ContourLine {
  elevationM: number;
  isMajor: boolean;
  points: { x: number; z: number }[]; // local meters
}

export interface TerrainDataset {
  name: string;
  originLat: number;
  originLon: number;
  baseElevationM: number;
  widthM: number; // East-West span in meters
  depthM: number; // North-South span in meters
  gridCols: number;
  gridRows: number;
  elevations: Float32Array; // length gridCols * gridRows, meters relative to 0 (absolute = baseElevationM + val)
  rgbColors: Uint8Array; // length gridCols * gridRows * 3
  coverageMask?: Uint8Array; // length gridCols * gridRows (1 = covered by real imagery/points, 0 = outside coverage)
  hasReconstructedSurface?: boolean;
  minElevM: number;
  maxElevM: number;
  // Step 1: Sparse SfM 3D Automatic Tie Points
  tiePointCount: number;
  tiePointPositions: Float32Array; // length tiePointCount * 3 (localX, localY, localZ)
  tiePointColors: Uint8Array; // length tiePointCount * 3
  // In-memory Step 1 sparse track graph retained for Pix4Dmapper-style Reoptimize LM bundle adjustment
  tiePointTracks?: Array<{
    x: number;
    y: number;
    z: number;
    r: number;
    g: number;
    b: number;
    reprojPx: number;
    active: boolean;
    obs: Array<{ imgIdx: number; u: number; v: number; active: boolean }>;
  }>;
  reoptimizedWithGcps?: boolean;
  matchedPairsCount?: number;
  meanReprojErrorPx?: number;
  // Step 2: Dense MVS Classified Point Cloud
  pointCloudCount: number;
  pointPositions: Float32Array; // length pointCloudCount * 3 (localX, localY, localZ)
  pointColors: Uint8Array; // length pointCloudCount * 3
  pointClassifications: Uint8Array; // ASPRS LAS class (2=Ground, 3=LowVeg, 5=HighVeg, 6=Building/Structure, 7=Disabled/Noise)
  pointDisabledMask?: Uint8Array; // length pointCloudCount (0=Active/Enabled, 1=Disabled — excluded from DSM, Mesh & Contours)
  // Step 3: High-resolution True Orthorectified Mosaic (RGBA with alpha=0 outside real coverage)
  orthoRgba?: Uint8ClampedArray;
  orthoWidth?: number;
  orthoHeight?: number;
  gsdCmPx: number;
  processedAt: string;
}

export interface GPUInfo {
  backend: 'WebGPU' | 'WebGL2' | 'Software WebGL';
  rendererName: string;
  accelerated: boolean;
  maxTextureSize: number;
}

export interface ProcessingStage {
  id: string;
  label: string;
  status: 'idle' | 'running' | 'done';
  progress: number;
  detail: string;
}

export type ProcessingStepKey = 'step1' | 'step2' | 'step3';

export interface StepSelection {
  step1: boolean; // 1. Initial point matching & camera calibration
  step2: boolean; // 2. Dense point cloud matching & 3D mesh generation
  step3: boolean; // 3. Orthomosaic, DSM & contour creation
}

export interface StepCompletion {
  step1: boolean;
  step2: boolean;
  step3: boolean;
}

export type ProcessingTemplateId = '3d_maps' | '3d_models' | 'rapid' | 'ag_ortho';

// Pix4Dmapper Step 1: Initial Processing Options
export interface Step1Options {
  keypointsImageScale: 2 | 1 | 0.5 | 0.25; // 1 = Full (Default), 0.5 = Rapid/Half, 0.25 = Quarter, 2 = Double
  matchingPairsMode: 'aerial_grid' | 'free_flight' | 'exhaustive';
  geometricallyVerifiedMatching: boolean; // Essential Matrix RANSAC geometric verification
  targetedKeypointsMode: 'automatic' | 'custom';
  targetedKeypointsCount: number; // Used when custom (default 10000)
  calibrationMethod: 'standard' | 'alternative' | 'accurate_geo';
  internalParamsOpt: 'all' | 'all_prior' | 'leading' | 'none';
  externalParamsOpt: 'all' | 'none';
  rematch: 'auto' | 'custom' | 'disabled'; // Epipolar-guided dense tie-point expansion pass
}

// Pix4Dmapper Step 2: Point Cloud and Mesh Options
export interface DenseCloudOptions {
  imageScale: 1 | 0.5 | 0.25 | 0.125; // Pix4D Image Scale (1 = Original, 0.5 = Half [Default], 0.25 = Quarter, 0.125 = Eighth)
  multiscale: boolean; // Coarse-to-fine pyramid depth initialization
  pointDensity: 'low' | 'optimal' | 'high'; // Pix4D Point Density (Optimal default, High = Million+ points, Low = Fast)
  minMatches: 2 | 3 | 4 | 5 | 6; // Minimum number of agreeing views (Pix4D default = 3)
  matchingWindow: 7 | 9; // Correlation window size (7x7 nadir default, 9x9 oblique)
  noiseFiltering: 'mild' | 'standard' | 'strict'; // Depth-map + 3D SOR noise filtering strength
  classifyPointCloud: boolean; // Automatic ASPRS ground / vegetation / structure classification
  generateMesh: boolean; // Generate 3D Textured Mesh in Step 2
  meshResolution: 'low' | 'medium' | 'high'; // Controls DSM/3D Mesh resolution
}

// Pix4Dmapper Step 3: DSM, Orthomosaic and Index Options
export interface Step3Options {
  resolutionMode: 'automatic' | 'custom';
  customResolutionCmPx: number; // Used when resolutionMode === 'custom'
  dsmNoiseFiltering: boolean; // Filter residual spikes before DSM rasterization
  dsmSurfaceSmoothing: boolean; // Edge-preserving surface smoothing
  dsmSmoothingType: 'sharp' | 'medium' | 'smooth';
  dsmMethod: 'idw' | 'triangulation'; // Inverse Distance Weighting vs Triangulation
  generateOrthomosaic: boolean;
  orthoTransparency: boolean; // GeoTIFF alpha NoData outside flight coverage
  generateContours: boolean;
}

export interface AllProcessingOptions {
  step1: Step1Options;
  step2: DenseCloudOptions;
  step3: Step3Options;
}

export const DEFAULT_STEP1_OPTIONS: Step1Options = {
  keypointsImageScale: 1,
  matchingPairsMode: 'aerial_grid',
  geometricallyVerifiedMatching: true,
  targetedKeypointsMode: 'automatic',
  targetedKeypointsCount: 10000,
  calibrationMethod: 'standard',
  internalParamsOpt: 'all',
  externalParamsOpt: 'all',
  rematch: 'auto',
};

export const DEFAULT_DENSE_CLOUD_OPTIONS: DenseCloudOptions = {
  imageScale: 0.5,
  multiscale: true,
  pointDensity: 'optimal',
  minMatches: 3,
  matchingWindow: 7,
  noiseFiltering: 'standard',
  classifyPointCloud: true,
  generateMesh: true,
  meshResolution: 'medium',
};

export const DEFAULT_STEP3_OPTIONS: Step3Options = {
  resolutionMode: 'automatic',
  customResolutionCmPx: 2.5,
  dsmNoiseFiltering: true,
  dsmSurfaceSmoothing: true,
  dsmSmoothingType: 'medium',
  dsmMethod: 'idw',
  generateOrthomosaic: true,
  orthoTransparency: true,
  generateContours: true,
};

export const DEFAULT_PROCESSING_OPTIONS: AllProcessingOptions = {
  step1: DEFAULT_STEP1_OPTIONS,
  step2: DEFAULT_DENSE_CLOUD_OPTIONS,
  step3: DEFAULT_STEP3_OPTIONS,
};

export interface ProjectSummary {
  id: string;
  name: string;
  locationPath: string;
  createdAt: string;
  modifiedAt: string;
  imageCount: number;
  crsEpsg: string;
  crsName: string;
  unitSystem: UnitSystem;
  template: ProcessingTemplateId;
  completedSteps: StepCompletion;
}

