export type WorkspaceTab = 'raycloud' | 'orthomosaic' | 'gcps' | 'calibration' | 'export';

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
  // Local scene coordinates (meters relative to survey center)
  localX: number;
  localY: number;
  localZ: number;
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
  matchedPairsCount?: number;
  meanReprojErrorPx?: number;
  // Step 2: Dense MVS Classified Point Cloud
  pointCloudCount: number;
  pointPositions: Float32Array; // length pointCloudCount * 3 (localX, localY, localZ)
  pointColors: Uint8Array; // length pointCloudCount * 3
  pointClassifications: Uint8Array; // ASPRS LAS class (2=Ground, 3=LowVeg, 5=HighVeg, 6=Building/Structure)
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

export interface DenseCloudOptions {
  imageScale: 1 | 0.5 | 0.25; // Pix4D Image Scale (1 = Original, 0.5 = Half [Default], 0.25 = Quarter)
  multiscale: boolean; // Coarse-to-fine pyramid depth initialization
  minMatches: 2 | 3 | 4 | 5 | 6; // Minimum number of agreeing views (Pix4D default = 3)
  matchingWindow: 7 | 9; // Correlation window size (7x7 nadir default, 9x9 oblique)
  noiseFiltering: 'mild' | 'standard' | 'strict'; // Depth-map + 3D SOR noise filtering strength
}

export const DEFAULT_DENSE_CLOUD_OPTIONS: DenseCloudOptions = {
  imageScale: 0.5,
  multiscale: true,
  minMatches: 3,
  matchingWindow: 7,
  noiseFiltering: 'standard',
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

