import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Camera,
  Check,
  Folder,
  FolderOpen,
  Globe,
  ImagePlus,
  Search,
  Sliders,
  Trash2,
  X,
} from 'lucide-react';
import type {
  CameraIntrinsics,
  CRSDefinition,
  DroneImage,
  ProcessingTemplateId,
  RollingShutterState,
  StepSelection,
  UnitSystem,
} from '../types/photogrammetry';
import {
  CRS_CATALOG,
  DEFAULT_CRS,
  validateProj4String,
} from '../lib/geospatial/crsDatabase';
import {
  CAMERA_PRESETS,
  CAMERA_PRESET_CATEGORIES,
  CUSTOM_CAMERA_ID,
  DEFAULT_ROLLING_SHUTTER,
  evaluateRollingShutterShift,
  matchCameraPresetFromExif,
} from '../lib/geospatial/cameraCalibration';
import { parseJpegExif } from '../lib/geospatial/exifParser';
import { computeFlightLocalLayout } from '../lib/photogrammetry/sfmEngine';

export interface NewProjectWizardResult {
  name: string;
  projectDir: string;
  locationPath: string;
  images: DroneImage[];
  crs: CRSDefinition;
  unitSystem: UnitSystem;
  camera: CameraIntrinsics;
  rollingShutter: RollingShutterState;
  template: ProcessingTemplateId;
  initialStepSelection: StepSelection;
  startImmediately: boolean;
}

interface NewProjectWizardProps {
  onCancel: () => void;
  onFinish: (result: NewProjectWizardResult) => void;
}

type DesktopBridge = {
  isDesktop?: boolean;
  getDefaultProjectsDir?: () => Promise<string>;
  selectProjectFolder?: (defaultPath?: string) => Promise<string | null>;
};

const TEMPLATES: Array<{
  id: ProcessingTemplateId;
  title: string;
  subtitle: string;
  detail: string;
}> = [
  {
    id: '3d_maps',
    title: '3D Maps (Standard)',
    subtitle: 'Nadir aerial surveys, quarries & earthworks',
    detail: 'Balanced dense point cloud, 3D mesh, transparent GeoTIFF orthomosaic, DSM, and contours.',
  },
  {
    id: '3d_models',
    title: '3D Models (High Detail)',
    subtitle: 'Oblique structures, towers & textured SLPK meshes',
    detail: 'Full-scale point densification with high-resolution crisp 3D mesh and rolling shutter compensation.',
  },
  {
    id: 'rapid',
    title: 'Rapid / Low Res',
    subtitle: 'Fast on-site quality check',
    detail: 'Rapid keypoint matching and quick orthomosaic preview to verify flight overlap in the field.',
  },
  {
    id: 'ag_ortho',
    title: 'Orthomosaic & Elevation',
    subtitle: '2D mapping, contours & volume calculation',
    detail: 'Optimized for flat-to-rolling sites prioritizing GeoTIFF / JPG+JGW orthomosaics and DXF contours.',
  },
];

function sanitizeFolderName(name: string): string {
  const clean = name.trim().replace(/[<>:"/\\|?*]+/g, '_');
  return clean || 'Untitled_Project';
}

function matchCameraPresetFromImage(img: DroneImage): CameraIntrinsics {
  return matchCameraPresetFromExif(
    img.cameraModel,
    img.width,
    img.height,
    img.focalLengthMm
  );
}

export const NewProjectWizard: React.FC<NewProjectWizardProps> = ({ onCancel, onFinish }) => {
  const [step, setStep] = useState<1 | 2 | 3 | 4 | 5>(1);

  // Step 1: Project Name & Default Location (C:\Users\<Current Windows User>\Documents\TerraMesh\Projects)
  const [projectName, setProjectName] = useState('Site_Survey_2026');
  const [baseFolder, setBaseFolder] = useState('C:\\Users\\User\\Documents\\TerraMesh\\Projects');
  const [isDesktop, setIsDesktop] = useState(false);

  useEffect(() => {
    const bridge = (window as Window & { terrameshDesktop?: DesktopBridge }).terrameshDesktop;
    if (bridge?.isDesktop) {
      setIsDesktop(true);
      if (bridge.getDefaultProjectsDir) {
        bridge
          .getDefaultProjectsDir()
          .then((dir) => {
            if (dir && typeof dir === 'string') setBaseFolder(dir);
          })
          .catch(() => {
            // Keep default path on IPC error
          });
      }
    }
  }, []);

  // Step 2: Drone Imagery
  const [images, setImages] = useState<DroneImage[]>([]);
  const [parsingImages, setParsingImages] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Step 3: Coordinate System & Units
  const [unitSystem, setUnitSystem] = useState<UnitSystem>('us_ft');
  const [selectedCRS, setSelectedCRS] = useState<CRSDefinition>(DEFAULT_CRS);
  const [crsSearch, setCrsSearch] = useState('');
  const [datumFilter, setDatumFilter] = useState<'all' | 'NAD83' | 'NAD27' | 'NAD83(2011)' | 'WGS84'>('all');
  const [useCustomProj4, setUseCustomProj4] = useState(false);
  const [customName, setCustomName] = useState('Custom Site Projection');
  const [customProj4, setCustomProj4] = useState(
    '+proj=tmerc +lat_0=40.0 +lon_0=-105.25 +k=1.0 +x_0=50000 +y_0=50000 +ellps=GRS80 +units=us-ft +no_defs'
  );
  const [customError, setCustomError] = useState<string | null>(null);

  // Step 4: Camera Calibration & Rolling Shutter
  const [camera, setCamera] = useState<CameraIntrinsics>(CAMERA_PRESETS[0]);
  const [rollingShutter, setRollingShutter] = useState<RollingShutterState>({
    ...DEFAULT_ROLLING_SHUTTER,
    enabled: CAMERA_PRESETS[0].shutterModel === 'linear_rolling',
    readoutTimeMs: CAMERA_PRESETS[0].readoutTimeMs,
  });
  const [cameraUserEdited, setCameraUserEdited] = useState(false);

  // Step 5: Template & Initial Processing Choices
  const [template, setTemplate] = useState<ProcessingTemplateId>('3d_maps');
  const [initialStepSelection, setInitialStepSelection] = useState<StepSelection>({
    step1: true,
    step2: true,
    step3: true,
  });
  const [startImmediately, setStartImmediately] = useState(false);

  const safeFolder = sanitizeFolderName(projectName);
  const cleanBase = baseFolder.replace(/[\\/]+$/, '');
  const sep = cleanBase.includes('/') && !cleanBase.includes('\\') ? '/' : '\\';
  const projectDir = `${cleanBase}${sep}${safeFolder}`;
  const fullPath = `${projectDir}${sep}${safeFolder}.tmproj`;

  const allMatchingCRS = useMemo(() => {
    const q = crsSearch.trim().toLowerCase();
    return CRS_CATALOG.filter((c) => {
      if (datumFilter !== 'all' && c.datum !== datumFilter) {
        return false;
      }
      if (!q && datumFilter !== 'NAD27') {
        if (unitSystem === 'us_ft' && c.category === 'state_plane_m') return false;
        if (unitSystem === 'metric' && c.category === 'state_plane_ft') return false;
      }
      if (!q) return true;
      return (
        c.name.toLowerCase().includes(q) ||
        c.epsg.toLowerCase().includes(q) ||
        c.datum.toLowerCase().includes(q) ||
        (c.state && c.state.toLowerCase().includes(q)) ||
        (c.zone && c.zone.toLowerCase().includes(q))
      );
    });
  }, [crsSearch, unitSystem, datumFilter]);

  const filteredCRS = useMemo(() => allMatchingCRS.slice(0, 150), [allMatchingCRS]);

  const rsEdgePreview = useMemo(
    () => evaluateRollingShutterShift(0.5, rollingShutter, camera, 68),
    [rollingShutter, camera]
  );

  const handleBrowseFolder = async () => {
    const bridge = (window as Window & { terrameshDesktop?: DesktopBridge }).terrameshDesktop;
    if (!bridge?.selectProjectFolder) return;
    const picked = await bridge.selectProjectFolder(baseFolder);
    if (picked) setBaseFolder(picked);
  };

  const handleUnitChange = (nextUnit: UnitSystem) => {
    setUnitSystem(nextUnit);
    if (selectedCRS.state && selectedCRS.zone) {
      const targetCat = nextUnit === 'us_ft' ? 'state_plane_ft' : 'state_plane_m';
      const sameDatumMatch = CRS_CATALOG.find(
        (c) =>
          c.state === selectedCRS.state &&
          c.zone === selectedCRS.zone &&
          c.datum === selectedCRS.datum &&
          c.category === targetCat
      );
      if (sameDatumMatch) {
        setSelectedCRS(sameDatumMatch);
        return;
      }
      const fallbackMatch = CRS_CATALOG.find(
        (c) =>
          c.state === selectedCRS.state &&
          c.zone === selectedCRS.zone &&
          c.category === targetCat
      );
      if (fallbackMatch) setSelectedCRS(fallbackMatch);
    }
  };

  const handleFileSelect = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setParsingImages(true);
    try {
      const files = Array.from(fileList);
      const parsed: DroneImage[] = [];

      const rawItems: Array<{
        file: File;
        exif: ReturnType<typeof parseJpegExif>;
        previewUrl: string;
        dims: { w: number; h: number };
      }> = [];

      for (const file of files) {
        const buffer = await file.arrayBuffer();
        const exif = parseJpegExif(buffer);
        const previewUrl: string = await new Promise((resolve) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ''));
          reader.readAsDataURL(file);
        });
        const dims = await new Promise<{ w: number; h: number }>((resolve) => {
          const im = new Image();
          im.onload = () => resolve({ w: im.naturalWidth || 4000, h: im.naturalHeight || 3000 });
          im.onerror = () => resolve({ w: 4000, h: 3000 });
          im.src = previewUrl;
        });
        rawItems.push({ file, exif, previewUrl, dims });
      }

      const layout = computeFlightLocalLayout(
        rawItems.map((r) => ({
          lat: r.exif.lat,
          lon: r.exif.lon,
          altitudeM: r.exif.altitudeM,
          relativeAltitudeM: r.exif.relativeAltitudeM,
          gimbalYawDeg: r.exif.gimbalYawDeg,
          flightYawDeg: r.exif.flightYawDeg,
        }))
      );

      rawItems.forEach((item, i) => {
        const pos = layout.positions[i];
        parsed.push({
          id: `wiz_img_${Date.now()}_${i}`,
          filename: item.file.name,
          width: item.dims.w,
          height: item.dims.h,
          lat: pos.lat,
          lon: pos.lon,
          altitudeM: pos.altitudeM,
          relativeAltitudeM: item.exif.relativeAltitudeM,
          localX: pos.localX,
          localY: pos.localY,
          localZ: pos.localZ,
          omegaDeg: item.exif.gimbalPitchDeg !== undefined ? item.exif.gimbalPitchDeg + 90 : 0,
          phiDeg: item.exif.gimbalRollDeg ?? 0,
          kappaDeg: pos.kappaDeg,
          focalLengthMm: item.exif.focalLengthMm ?? 12.29,
          focalLength35mm: item.exif.focalLength35mm,
          cameraModel:
            [item.exif.make, item.exif.model].filter(Boolean).join(' ') ||
            'DJI Mavic 3 Enterprise (M3E)',
          timestamp: item.exif.dateTime ?? new Date().toISOString(),
          enabled: true,
          calibrated: false,
          previewUrl: item.previewUrl,
          isUserUpload: true,
          keypointsCount: 0,
        });
      });

      setImages((prev) => [...prev, ...parsed]);

      // Auto-populate Step 4 Camera Calibration & Rolling Shutter from first image EXIF unless user edited manually
      if (!cameraUserEdited && parsed.length > 0) {
        const detected = matchCameraPresetFromImage(parsed[0]);
        setCamera(detected);
        setRollingShutter((prev) => ({
          ...prev,
          enabled: detected.shutterModel === 'linear_rolling',
          readoutTimeMs: detected.readoutTimeMs,
        }));
      }
    } finally {
      setParsingImages(false);
    }
  };

  const handleSelectCameraPreset = (presetId: string) => {
    const preset = CAMERA_PRESETS.find((c) => c.id === presetId);
    if (!preset) return;
    setCameraUserEdited(true);
    const refImg = images[0];

    if (presetId === CUSTOM_CAMERA_ID) {
      const w = refImg?.width || camera.imageWidthPx || preset.imageWidthPx;
      const h = refImg?.height || camera.imageHeightPx || preset.imageHeightPx;
      const sw = camera.sensorWidthMm > 0 ? camera.sensorWidthMm : preset.sensorWidthMm;
      const sh = camera.sensorHeightMm > 0 ? camera.sensorHeightMm : preset.sensorHeightMm;
      const focalMm =
        refImg?.focalLengthMm && refImg.focalLengthMm > 1
          ? Number(refImg.focalLengthMm.toFixed(3))
          : camera.focalLengthMm > 0
            ? camera.focalLengthMm
            : preset.focalLengthMm;
      const focalPx = Number(((focalMm / sw) * w).toFixed(2));
      setCamera({
        ...camera,
        id: CUSTOM_CAMERA_ID,
        name: camera.id === CUSTOM_CAMERA_ID ? camera.name : 'Custom Camera',
        model: camera.id === CUSTOM_CAMERA_ID ? camera.model : 'Custom',
        sensorWidthMm: sw,
        sensorHeightMm: sh,
        imageWidthPx: w,
        imageHeightPx: h,
        focalLengthMm: focalMm,
        focalLengthPx: focalPx,
        cxPx: Number((w * 0.5).toFixed(1)),
        cyPx: Number((h * 0.5).toFixed(1)),
      });
      return;
    }

    const w = refImg?.width || preset.imageWidthPx;
    const h = refImg?.height || preset.imageHeightPx;
    const focalPx = Number(((preset.focalLengthMm / preset.sensorWidthMm) * w).toFixed(2));
    setCamera({
      ...preset,
      imageWidthPx: w,
      imageHeightPx: h,
      focalLengthPx: focalPx,
      cxPx: Number((w * 0.5).toFixed(1)),
      cyPx: Number((h * 0.5).toFixed(1)),
    });
    setRollingShutter((prev) => ({
      ...prev,
      enabled: preset.shutterModel === 'linear_rolling',
      readoutTimeMs: preset.readoutTimeMs,
    }));
  };

  const handleNext = () => {
    if (step === 3 && useCustomProj4) {
      const check = validateProj4String(customProj4);
      if (!check.valid) {
        setCustomError(check.error || 'Invalid PROJ4 string');
        return;
      }
      setCustomError(null);
      setSelectedCRS({
        id: `custom_${Date.now()}`,
        epsg: 'CUSTOM:PROJ4',
        name: customName.trim() || 'Custom Coordinate System',
        category: 'custom',
        units: unitSystem === 'us_ft' ? 'us-ft' : 'm',
        datum: 'Custom',
        proj4: customProj4.trim(),
      });
    }
    if (step < 5) setStep((s) => (s + 1) as 1 | 2 | 3 | 4 | 5);
  };

  const handleComplete = () => {
    if (images.length === 0) return;
    onFinish({
      name: projectName.trim() || 'Untitled Survey',
      projectDir,
      locationPath: fullPath,
      images,
      crs: selectedCRS,
      unitSystem,
      camera,
      rollingShutter,
      template,
      initialStepSelection,
      startImmediately,
    });
  };

  const stepLabels = [
    { num: 1, title: 'Project Info' },
    { num: 2, title: 'Select Images' },
    { num: 3, title: 'Coordinate System' },
    { num: 4, title: 'Camera & Shutter' },
    { num: 5, title: 'Processing Options' },
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#080b10]/90 p-4">
      <div className="w-full max-w-4xl max-h-[90vh] flex flex-col rounded-lg border border-white/12 bg-[#141a23] shadow-2xl overflow-hidden">
        {/* Wizard Header */}
        <div className="px-6 py-4 border-b border-white/8 flex items-center justify-between bg-[#11161f]">
          <div>
            <h2 className="text-base font-semibold text-slate-100">New Project Wizard</h2>
            <p className="text-xs text-slate-400">
              Step {step} of 5 — {stepLabels[step - 1].title}
            </p>
          </div>
          <button
            onClick={onCancel}
            className="p-1.5 text-slate-400 hover:text-white rounded transition-colors"
            title="Cancel wizard"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Step Progress Strip */}
        <div className="grid grid-cols-5 border-b border-white/8 bg-[#0f141c] text-xs">
          {stepLabels.map((s) => {
            const active = s.num === step;
            const done = s.num < step;
            return (
              <div
                key={s.num}
                className={`px-3 py-2.5 flex items-center gap-2 border-b-2 transition-colors ${
                  active
                    ? 'border-amber-500 text-slate-100 font-medium'
                    : done
                      ? 'border-teal-500/60 text-teal-300'
                      : 'border-transparent text-slate-500'
                }`}
              >
                <span className="font-mono text-[11px] shrink-0">
                  {done ? <Check className="w-3.5 h-3.5" /> : `0${s.num}`}
                </span>
                <span className="truncate">{s.title}</span>
              </div>
            );
          })}
        </div>

        {/* Step Content Area */}
        <div className="flex-1 overflow-y-auto p-6">
          {/* STEP 1: Project Name & Location */}
          {step === 1 && (
            <div className="max-w-2xl space-y-5">
              <div>
                <h3 className="text-sm font-semibold text-slate-100 mb-1">
                  Project Name &amp; Storage Folder
                </h3>
                <p className="text-xs text-slate-400">
                  Each project creates a dedicated workspace folder containing the project file and subfolders for tie points, dense point cloud, 3D mesh, DSM, orthomosaic, and contours.
                </p>
              </div>

              <div className="space-y-4 text-xs">
                <div>
                  <label className="block text-slate-300 font-medium mb-1.5">Project Name</label>
                  <input
                    type="text"
                    value={projectName}
                    onChange={(e) => setProjectName(e.target.value)}
                    placeholder="e.g. North_Quarry_Oct2026"
                    className="w-full px-3 py-2 rounded-md bg-[#0d1117] border border-white/12 text-slate-100 focus:outline-none focus:border-amber-500"
                  />
                </div>

                <div>
                  <label className="block text-slate-300 font-medium mb-1.5">
                    Create In Directory
                  </label>
                  <div className="flex items-center gap-2">
                    <div className="relative flex-1">
                      <Folder className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        value={baseFolder}
                        onChange={(e) => setBaseFolder(e.target.value)}
                        className="w-full pl-9 pr-3 py-2 rounded-md bg-[#0d1117] border border-white/12 font-mono text-slate-200 focus:outline-none focus:border-amber-500"
                      />
                    </div>
                    {isDesktop && (
                      <button
                        type="button"
                        onClick={handleBrowseFolder}
                        className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#1f2937] hover:bg-[#2a384c] text-slate-100 font-medium shrink-0 transition-colors"
                      >
                        <FolderOpen className="w-3.5 h-3.5 text-amber-400" />
                        Browse...
                      </button>
                    )}
                  </div>
                </div>

                <div className="p-3.5 rounded-md bg-[#0d1117] border border-white/8 font-mono text-[11px] text-slate-400 space-y-2">
                  <div>
                    <div className="text-slate-500 font-sans mb-0.5">Project Workspace File</div>
                    <div className="text-slate-100 break-all">{fullPath}</div>
                  </div>
                  <div className="pt-2 border-t border-white/8 text-[10px] text-slate-400 space-y-0.5">
                    <div className="text-slate-500 font-sans mb-1">Generated Folder Structure</div>
                    <div className="text-teal-300">{projectDir}{sep}</div>
                    <div className="pl-3">├── {safeFolder}.tmproj <span className="text-slate-500">(project workspace &amp; settings)</span></div>
                    <div className="pl-3">├── 1_initial{sep} <span className="text-slate-500">(tie points, camera calibration &amp; tracks)</span></div>
                    <div className="pl-3">├── 2_densification{sep} <span className="text-slate-500">(dense point cloud, disabled mask &amp; 3D mesh)</span></div>
                    <div className="pl-3">└── 3_dsm_ortho{sep} <span className="text-slate-500">(DSM elevation grid, orthomosaic &amp; contours)</span></div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* STEP 2: Select Drone Imagery */}
          {step === 2 && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Select Drone Images for Processing
                  </h3>
                  <p className="text-xs text-slate-400">
                    Add geotagged drone JPEGs or PNGs to extract EXIF GPS coordinates, altitude, and camera optics.
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png"
                    multiple
                    onChange={(e) => {
                      handleFileSelect(e.target.files);
                      e.target.value = '';
                    }}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={parsingImages}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold whitespace-nowrap transition-colors"
                  >
                    <ImagePlus className="w-3.5 h-3.5" />
                    {parsingImages ? 'Reading EXIF...' : 'Add Images...'}
                  </button>
                </div>
              </div>

              {images.length === 0 ? (
                <div
                  onClick={() => fileInputRef.current?.click()}
                  className="py-12 px-6 border border-dashed border-white/20 hover:border-amber-500/60 rounded-lg bg-[#0d1117] text-center cursor-pointer transition-colors"
                >
                  <ImagePlus className="w-7 h-7 text-slate-500 mx-auto mb-2.5" />
                  <p className="text-sm font-medium text-slate-200 mb-1">
                    No images selected yet
                  </p>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Click here or choose &quot;Add Images...&quot; above to select drone photos (.jpg / .png) for this project.
                  </p>
                </div>
              ) : (
                <div className="rounded-lg border border-white/10 bg-[#0d1117] overflow-hidden">
                  <div className="px-4 py-2.5 border-b border-white/8 flex items-center justify-between text-xs bg-[#11161f]">
                    <span className="font-mono text-teal-400 tabular-nums">
                      {images.length} images selected · Geolocation EXIF ready
                    </span>
                    <button
                      onClick={() => setImages([])}
                      className="text-slate-400 hover:text-rose-400 text-xs"
                    >
                      Clear All
                    </button>
                  </div>
                  <div className="max-h-[280px] overflow-y-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-[#141a23] text-[11px] text-slate-400 border-b border-white/8">
                        <tr>
                          <th className="py-2 px-3 font-medium">Image File</th>
                          <th className="py-2 px-3 font-medium">Latitude</th>
                          <th className="py-2 px-3 font-medium">Longitude</th>
                          <th className="py-2 px-3 font-medium">Alt (m)</th>
                          <th className="py-2 px-3 font-medium">Camera</th>
                          <th className="py-2 px-3 font-medium w-8" />
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/5 font-mono text-[11px] tabular-nums">
                        {images.map((img) => (
                          <tr key={img.id} className="hover:bg-[#161e2a]">
                            <td className="py-2 px-3 text-slate-100">{img.filename}</td>
                            <td className="py-2 px-3 text-slate-300">{img.lat.toFixed(6)}°</td>
                            <td className="py-2 px-3 text-slate-300">{img.lon.toFixed(6)}°</td>
                            <td className="py-2 px-3 text-teal-400">{img.altitudeM.toFixed(1)}</td>
                            <td className="py-2 px-3 font-sans text-slate-400 truncate max-w-[160px]">
                              {img.cameraModel}
                            </td>
                            <td className="py-2 px-2">
                              <button
                                onClick={() =>
                                  setImages((prev) => prev.filter((x) => x.id !== img.id))
                                }
                                className="text-slate-500 hover:text-rose-400"
                                title="Remove image"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* STEP 3: Output Coordinate System & Units */}
          {step === 3 && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Select Output Coordinate System &amp; Linear Units
                  </h3>
                  <p className="text-xs text-slate-400">
                    Choose US Survey Feet or Meters and pick any US State Plane zone, UTM zone, or Custom PROJ4 definition.
                  </p>
                </div>

                {/* Linear Units Selector */}
                <div className="flex items-center gap-1 p-0.5 rounded-md bg-[#0d1117] border border-white/10">
                  <button
                    type="button"
                    onClick={() => handleUnitChange('us_ft')}
                    className={`px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                      unitSystem === 'us_ft'
                        ? 'bg-amber-500 text-slate-950'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    US Survey Feet (ftUS)
                  </button>
                  <button
                    type="button"
                    onClick={() => handleUnitChange('metric')}
                    className={`px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                      unitSystem === 'metric'
                        ? 'bg-amber-500 text-slate-950'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    Meters (m)
                  </button>
                </div>
              </div>

              {/* Known CRS vs Custom PROJ4 Toggle */}
              <div className="flex items-center gap-4 text-xs border-b border-white/8 pb-3">
                <label className="inline-flex items-center gap-2 cursor-pointer text-slate-200">
                  <input
                    type="radio"
                    checked={!useCustomProj4}
                    onChange={() => setUseCustomProj4(false)}
                    className="accent-amber-500"
                  />
                  Known Coordinate System (All US State Plane / UTM / WGS84)
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer text-slate-200">
                  <input
                    type="radio"
                    checked={useCustomProj4}
                    onChange={() => setUseCustomProj4(true)}
                    className="accent-amber-500"
                  />
                  Custom Coordinate System (PROJ4)
                </label>
              </div>

              {!useCustomProj4 ? (
                <div className="space-y-3">
                  <div className="relative">
                    <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={crsSearch}
                      onChange={(e) => setCrsSearch(e.target.value)}
                      placeholder="Search State Plane (e.g. Virginia, Texas), datum (NAD83, NAD27), or EPSG (2284)..."
                      className="w-full pl-9 pr-3 py-2 rounded-md bg-[#0d1117] border border-white/10 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
                    />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {(
                        [
                          { id: 'all', label: 'All Datums' },
                          { id: 'NAD83', label: 'NAD83' },
                          { id: 'NAD27', label: 'NAD27' },
                          { id: 'NAD83(2011)', label: 'NAD83(2011)' },
                          { id: 'WGS84', label: 'WGS84' },
                        ] as const
                      ).map((d) => (
                        <button
                          key={d.id}
                          type="button"
                          onClick={() => setDatumFilter(d.id)}
                          className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                            datumFilter === d.id
                              ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                              : 'bg-[#0d1117] text-slate-400 hover:text-slate-200 border border-white/8'
                          }`}
                        >
                          {d.label}
                        </button>
                      ))}
                    </div>
                    <span className="text-[11px] font-mono text-slate-400 tabular-nums">
                      {allMatchingCRS.length} zones
                    </span>
                  </div>

                  <div className="max-h-[240px] overflow-y-auto rounded-md border border-white/10 bg-[#0d1117] divide-y divide-white/5">
                    {filteredCRS.map((crs) => {
                      const active = selectedCRS.id === crs.id;
                      return (
                        <button
                          key={crs.id}
                          type="button"
                          onClick={() => {
                            setSelectedCRS(crs);
                            if (crs.units === 'us-ft' || crs.units === 'ft') {
                              setUnitSystem('us_ft');
                            } else if (crs.units === 'm') {
                              setUnitSystem('metric');
                            }
                          }}
                          className={`w-full text-left px-3.5 py-2.5 flex items-center justify-between gap-3 transition-colors ${
                            active ? 'bg-[#1c2838]' : 'hover:bg-[#151d29]'
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-slate-100 truncate">
                              {crs.name}
                            </div>
                            <div className="text-[11px] font-mono text-slate-400">
                              {crs.epsg} · {crs.datum} · {crs.units}
                            </div>
                          </div>
                          {active && <Check className="w-4 h-4 text-teal-400 shrink-0" />}
                        </button>
                      );
                    })}
                    {allMatchingCRS.length > filteredCRS.length && (
                      <div className="px-3.5 py-2 text-[11px] text-slate-400 text-center bg-[#10151e]">
                        Showing first {filteredCRS.length} of {allMatchingCRS.length} matches — type a state or EPSG code to narrow results.
                      </div>
                    )}
                    {allMatchingCRS.length === 0 && (
                      <div className="px-3.5 py-6 text-xs text-slate-400 text-center">
                        No coordinate systems match the current filters.
                      </div>
                    )}
                  </div>

                  <div className="px-3.5 py-2.5 rounded bg-[#0d1117] border border-white/8 flex items-center gap-2 text-xs">
                    <Globe className="w-3.5 h-3.5 text-teal-400 shrink-0" />
                    <span className="text-slate-400">Selected:</span>
                    <span className="font-mono text-amber-400">{selectedCRS.epsg}</span>
                    <span className="text-slate-200 truncate">{selectedCRS.name}</span>
                  </div>
                </div>
              ) : (
                <div className="space-y-3 text-xs">
                  <div>
                    <label className="block text-slate-300 mb-1">Custom System Name</label>
                    <input
                      value={customName}
                      onChange={(e) => setCustomName(e.target.value)}
                      className="w-full px-3 py-2 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-300 mb-1">PROJ4 Definition String</label>
                    <textarea
                      rows={4}
                      value={customProj4}
                      onChange={(e) => setCustomProj4(e.target.value)}
                      className="w-full px-3 py-2 rounded bg-[#0d1117] border border-white/10 font-mono text-[11px] text-slate-100"
                    />
                  </div>
                  {customError && <p className="text-rose-400">{customError}</p>}
                </div>
              )}
            </div>
          )}

          {/* STEP 4: Camera Calibration & Rolling Shutter */}
          {step === 4 && (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100 mb-1">
                    Camera Calibration &amp; Rolling Shutter Model
                  </h3>
                  <p className="text-xs text-slate-400">
                    Verify the detected drone camera optics, lens distortion priors, and shutter readout model before Step 1 bundle adjustment.
                  </p>
                </div>
                {images[0] && (
                  <div className="px-2.5 py-1 rounded bg-[#0d1117] border border-white/10 text-[11px] font-mono text-teal-300">
                    EXIF: {images[0].cameraModel} · {images[0].width}×{images[0].height}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
                {/* Left Card: Camera Optics & Brown-Conrady Distortion */}
                <div className="p-4 rounded-lg bg-[#0d1117] border border-white/10 space-y-3.5">
                  <div className="flex items-center gap-2 font-semibold text-slate-100">
                    <Camera className="w-4 h-4 text-amber-400" />
                    Camera Interior Orientation
                  </div>

                  <div>
                    <div className="flex items-center justify-between mb-1">
                      <label className="block text-[11px] text-slate-400">
                        Drone Camera Model Preset ({CAMERA_PRESETS.length - 1} models + Custom)
                      </label>
                      {camera.id !== CUSTOM_CAMERA_ID && (
                        <button
                          type="button"
                          onClick={() => handleSelectCameraPreset(CUSTOM_CAMERA_ID)}
                          className="text-[11px] text-amber-400 hover:text-amber-300 transition-colors"
                        >
                          Switch to Custom
                        </button>
                      )}
                    </div>
                    <select
                      value={camera.id}
                      onChange={(e) => handleSelectCameraPreset(e.target.value)}
                      className="w-full px-3 py-2 rounded bg-[#141a23] border border-white/12 text-slate-100 focus:outline-none focus:border-amber-500"
                    >
                      {CAMERA_PRESET_CATEGORIES.map((category) => {
                        const items = CAMERA_PRESETS.filter((p) => p.category === category);
                        if (items.length === 0) return null;
                        return (
                          <optgroup key={category} label={category}>
                            {items.map((preset) => (
                              <option key={preset.id} value={preset.id}>
                                {preset.id === CUSTOM_CAMERA_ID
                                  ? preset.name
                                  : `${preset.name} (${preset.shutterModel === 'global' ? 'Global' : 'Rolling'})`}
                              </option>
                            ))}
                          </optgroup>
                        );
                      })}
                    </select>
                  </div>

                  {camera.id === CUSTOM_CAMERA_ID && (
                    <div className="p-2.5 rounded bg-amber-500/8 border border-amber-500/25 space-y-2">
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-semibold text-amber-300">
                          Custom Camera Parameters
                        </span>
                        <span className="text-slate-400 font-mono">
                          f={camera.focalLengthPx.toFixed(1)} px ·{' '}
                          {camera.imageWidthPx > 0
                            ? ((camera.sensorWidthMm / camera.imageWidthPx) * 1000).toFixed(2)
                            : '0.00'}{' '}
                          µm/px
                        </span>
                      </div>
                      <div>
                        <label className="block text-[11px] text-slate-400 mb-1">
                          Custom Camera Name
                        </label>
                        <input
                          type="text"
                          value={camera.name}
                          onChange={(e) => {
                            setCameraUserEdited(true);
                            const name = e.target.value;
                            setCamera((prev) => ({
                              ...prev,
                              name,
                              model: name.trim() || 'Custom',
                            }));
                          }}
                          placeholder="e.g. Sony A7R V 24mm"
                          className="w-full px-2.5 py-1.5 rounded bg-[#141a23] border border-white/12 text-slate-100 focus:outline-none focus:border-amber-500"
                        />
                      </div>
                    </div>
                  )}

                  <div className="grid grid-cols-3 gap-2 font-mono tabular-nums">
                    <div>
                      <label className="block font-sans text-[11px] text-slate-400 mb-1">
                        Focal Length (mm)
                      </label>
                      <input
                        type="number"
                        step="0.01"
                        value={camera.focalLengthMm}
                        onChange={(e) => {
                          const fMm = parseFloat(e.target.value);
                          if (!Number.isFinite(fMm) || fMm <= 0) return;
                          setCameraUserEdited(true);
                          setCamera((prev) => ({
                            ...prev,
                            focalLengthMm: fMm,
                            focalLengthPx: Number(
                              ((fMm / Math.max(0.1, prev.sensorWidthMm)) * prev.imageWidthPx).toFixed(2)
                            ),
                          }));
                        }}
                        className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="block font-sans text-[11px] text-slate-400 mb-1">
                        Sensor Width (mm)
                      </label>
                      <input
                        type="number"
                        step="0.01"
                        value={camera.sensorWidthMm}
                        onChange={(e) => {
                          const sw = parseFloat(e.target.value);
                          if (!Number.isFinite(sw) || sw <= 0.1) return;
                          setCameraUserEdited(true);
                          setCamera((prev) => ({
                            ...prev,
                            sensorWidthMm: sw,
                            focalLengthPx: Number(
                              ((prev.focalLengthMm / sw) * prev.imageWidthPx).toFixed(2)
                            ),
                          }));
                        }}
                        className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="block font-sans text-[11px] text-slate-400 mb-1">
                        Sensor Height (mm)
                      </label>
                      <input
                        type="number"
                        step="0.01"
                        value={camera.sensorHeightMm}
                        onChange={(e) => {
                          const sh = parseFloat(e.target.value);
                          if (!Number.isFinite(sh) || sh <= 0.1) return;
                          setCameraUserEdited(true);
                          setCamera((prev) => ({
                            ...prev,
                            sensorHeightMm: sh,
                          }));
                        }}
                        className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                      />
                    </div>
                  </div>

                  {camera.id === CUSTOM_CAMERA_ID && (
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 font-mono tabular-nums">
                      <div>
                        <label className="block font-sans text-[11px] text-slate-400 mb-1">
                          Image Width (px)
                        </label>
                        <input
                          type="number"
                          step="1"
                          min="100"
                          value={camera.imageWidthPx}
                          onChange={(e) => {
                            const w = Math.round(parseFloat(e.target.value));
                            if (!Number.isFinite(w) || w < 100) return;
                            setCameraUserEdited(true);
                            setCamera((prev) => ({
                              ...prev,
                              imageWidthPx: w,
                              cxPx: Number((w * 0.5).toFixed(1)),
                              focalLengthPx: Number(
                                ((prev.focalLengthMm / Math.max(0.1, prev.sensorWidthMm)) * w).toFixed(2)
                              ),
                            }));
                          }}
                          className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                        />
                      </div>
                      <div>
                        <label className="block font-sans text-[11px] text-slate-400 mb-1">
                          Image Height (px)
                        </label>
                        <input
                          type="number"
                          step="1"
                          min="100"
                          value={camera.imageHeightPx}
                          onChange={(e) => {
                            const h = Math.round(parseFloat(e.target.value));
                            if (!Number.isFinite(h) || h < 100) return;
                            setCameraUserEdited(true);
                            setCamera((prev) => ({
                              ...prev,
                              imageHeightPx: h,
                              cyPx: Number((h * 0.5).toFixed(1)),
                            }));
                          }}
                          className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                        />
                      </div>
                      <div>
                        <label className="block font-sans text-[11px] text-slate-400 mb-1">
                          Principal Cx (px)
                        </label>
                        <input
                          type="number"
                          step="0.1"
                          value={camera.cxPx}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value);
                            if (!Number.isFinite(v)) return;
                            setCameraUserEdited(true);
                            setCamera((prev) => ({ ...prev, cxPx: v }));
                          }}
                          className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                        />
                      </div>
                      <div>
                        <label className="block font-sans text-[11px] text-slate-400 mb-1">
                          Principal Cy (px)
                        </label>
                        <input
                          type="number"
                          step="0.1"
                          value={camera.cyPx}
                          onChange={(e) => {
                            const v = parseFloat(e.target.value);
                            if (!Number.isFinite(v)) return;
                            setCameraUserEdited(true);
                            setCamera((prev) => ({ ...prev, cyPx: v }));
                          }}
                          className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                        />
                      </div>
                    </div>
                  )}

                  <div className="pt-1 border-t border-white/8">
                    <div className="text-[11px] text-slate-400 mb-2">
                      Initial Brown-Conrady Distortion Priors (refined during Step 1)
                    </div>
                    <div className="grid grid-cols-5 gap-1.5 font-mono text-[11px] tabular-nums">
                      {(
                        [
                          { key: 'r1', label: 'R1' },
                          { key: 'r2', label: 'R2' },
                          { key: 'r3', label: 'R3' },
                          { key: 't1', label: 'T1' },
                          { key: 't2', label: 'T2' },
                        ] as const
                      ).map((coeff) => (
                        <div key={coeff.key}>
                          <label className="block text-[10px] text-slate-500 mb-0.5">{coeff.label}</label>
                          <input
                            type="number"
                            step="0.001"
                            value={camera[coeff.key]}
                            onChange={(e) => {
                              const v = parseFloat(e.target.value);
                              if (!Number.isFinite(v)) return;
                              setCameraUserEdited(true);
                              setCamera((prev) => ({ ...prev, [coeff.key]: v }));
                            }}
                            className="w-full px-1.5 py-1 rounded bg-[#141a23] border border-white/10 text-slate-200"
                          />
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Right Card: Shutter Model & Linear Rolling Shutter Compensation */}
                <div className="p-4 rounded-lg bg-[#0d1117] border border-white/10 space-y-3.5">
                  <div className="flex items-center justify-between">
                    <div className="font-semibold text-slate-100">
                      Shutter Model &amp; Rolling Shutter
                    </div>
                    <label className="inline-flex items-center gap-1.5 text-[11px] text-amber-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={rollingShutter.enabled}
                        onChange={(e) => {
                          setCameraUserEdited(true);
                          const enabled = e.target.checked;
                          setRollingShutter((prev) => ({ ...prev, enabled }));
                          setCamera((prev) => ({
                            ...prev,
                            shutterModel: enabled ? 'linear_rolling' : 'global',
                          }));
                        }}
                        className="accent-amber-500"
                      />
                      Enable Linear RS
                    </label>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setCameraUserEdited(true);
                        setCamera((prev) => ({ ...prev, shutterModel: 'global', readoutTimeMs: 0.5 }));
                        setRollingShutter((prev) => ({ ...prev, enabled: false, readoutTimeMs: 0.5 }));
                      }}
                      className={`px-3 py-2 rounded border text-left transition-colors ${
                        camera.shutterModel === 'global'
                          ? 'border-teal-500 bg-teal-500/15 text-teal-200'
                          : 'border-white/10 bg-[#141a23] text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      <div className="font-medium">Global Mechanical</div>
                      <div className="text-[10px] opacity-80">M3E, P1, P4 RTK</div>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setCameraUserEdited(true);
                        const nextMs = camera.readoutTimeMs > 2 ? camera.readoutTimeMs : 22.4;
                        setCamera((prev) => ({ ...prev, shutterModel: 'linear_rolling', readoutTimeMs: nextMs }));
                        setRollingShutter((prev) => ({ ...prev, enabled: true, readoutTimeMs: nextMs }));
                      }}
                      className={`px-3 py-2 rounded border text-left transition-colors ${
                        camera.shutterModel === 'linear_rolling'
                          ? 'border-amber-500 bg-amber-500/15 text-amber-200'
                          : 'border-white/10 bg-[#141a23] text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      <div className="font-medium">Linear Rolling Shutter</div>
                      <div className="text-[10px] opacity-80">Electronic CMOS sensors</div>
                    </button>
                  </div>

                  <div className="grid grid-cols-3 gap-2 font-mono tabular-nums">
                    <div>
                      <label className="block font-sans text-[11px] text-slate-400 mb-1">
                        Readout (ms)
                      </label>
                      <input
                        type="number"
                        step="0.5"
                        min="0"
                        max="80"
                        value={rollingShutter.readoutTimeMs}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isFinite(v) || v < 0) return;
                          setCameraUserEdited(true);
                          setRollingShutter((prev) => ({ ...prev, readoutTimeMs: v }));
                          setCamera((prev) => ({ ...prev, readoutTimeMs: v }));
                        }}
                        className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="block font-sans text-[11px] text-slate-400 mb-1">
                        Speed (m/s)
                      </label>
                      <input
                        type="number"
                        step="0.5"
                        min="0"
                        max="30"
                        value={rollingShutter.droneSpeedMs}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isFinite(v) || v < 0) return;
                          setCameraUserEdited(true);
                          setRollingShutter((prev) => ({ ...prev, droneSpeedMs: v }));
                        }}
                        className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="block font-sans text-[11px] text-slate-400 mb-1">
                        Heading (°)
                      </label>
                      <input
                        type="number"
                        step="5"
                        value={rollingShutter.flightHeadingDeg}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (!Number.isFinite(v)) return;
                          setCameraUserEdited(true);
                          setRollingShutter((prev) => ({ ...prev, flightHeadingDeg: v }));
                        }}
                        className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                      />
                    </div>
                  </div>

                  <div className="p-2.5 rounded bg-[#141a23] border border-white/8 flex items-center justify-between text-[11px]">
                    <span className="text-slate-400">Est. Frame-Edge Scanline Skew</span>
                    <span className="font-mono text-amber-300 tabular-nums">
                      {rollingShutter.enabled
                        ? `${Math.hypot(rsEdgePreview.duPx, rsEdgePreview.dvPx).toFixed(2)} px (compensated)`
                        : '0.00 px (Global Shutter)'}
                    </span>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* STEP 5: Processing Template & 3-Step Run Selection */}
          {step === 5 && (
            <div className="space-y-5">
              <div>
                <h3 className="text-sm font-semibold text-slate-100 mb-1">
                  Processing Options Template
                </h3>
                <p className="text-xs text-slate-400">
                  Choose a processing profile and select which of the 3 processing steps will be enabled when the project opens.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {TEMPLATES.map((t) => {
                  const active = template === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setTemplate(t.id)}
                      className={`text-left p-4 rounded-lg border transition-colors ${
                        active
                          ? 'border-amber-500 bg-[#1c2534]'
                          : 'border-white/10 bg-[#0d1117] hover:border-white/20'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-xs font-semibold text-slate-100">{t.title}</span>
                        {active && <Check className="w-4 h-4 text-amber-400" />}
                      </div>
                      <div className="text-[11px] text-teal-400 mb-1.5">{t.subtitle}</div>
                      <p className="text-[11px] text-slate-400 leading-relaxed">{t.detail}</p>
                    </button>
                  );
                })}
              </div>

              {/* Pre-select which of the 3 steps to run */}
              <div className="p-4 rounded-lg bg-[#0d1117] border border-white/10 space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-semibold text-slate-200">
                    <Sliders className="w-3.5 h-3.5 text-amber-400" />
                    <span>3-Step Processing Selection</span>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      setInitialStepSelection({ step1: true, step2: true, step3: true })
                    }
                    className="text-[11px] text-teal-400 hover:text-teal-300"
                  >
                    Select All 3 Steps
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                  <label className="flex items-start gap-2.5 p-2.5 rounded bg-[#141a23] border border-white/8 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={initialStepSelection.step1}
                      onChange={(e) =>
                        setInitialStepSelection((s) => ({ ...s, step1: e.target.checked }))
                      }
                      className="mt-0.5 accent-amber-500"
                    />
                    <div>
                      <div className="font-medium text-slate-100">1. Initial Processing</div>
                      <div className="text-[11px] text-slate-400">
                        Keypoint matching, camera calibration &amp; rolling shutter
                      </div>
                    </div>
                  </label>

                  <label className="flex items-start gap-2.5 p-2.5 rounded bg-[#141a23] border border-white/8 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={initialStepSelection.step2}
                      onChange={(e) =>
                        setInitialStepSelection((s) => ({ ...s, step2: e.target.checked }))
                      }
                      className="mt-0.5 accent-amber-500"
                    />
                    <div>
                      <div className="font-medium text-slate-100">2. Dense Point Cloud</div>
                      <div className="text-[11px] text-slate-400">
                        Dense MVS point cloud (LAS) &amp; 3D textured mesh (SLPK)
                      </div>
                    </div>
                  </label>

                  <label className="flex items-start gap-2.5 p-2.5 rounded bg-[#141a23] border border-white/8 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={initialStepSelection.step3}
                      onChange={(e) =>
                        setInitialStepSelection((s) => ({ ...s, step3: e.target.checked }))
                      }
                      className="mt-0.5 accent-amber-500"
                    />
                    <div>
                      <div className="font-medium text-slate-100">3. Ortho &amp; DSM</div>
                      <div className="text-[11px] text-slate-400">
                        Transparent GeoTIFF, JPG+JGW, DSM &amp; DXF contours
                      </div>
                    </div>
                  </label>
                </div>

                <label className="inline-flex items-center gap-2 pt-1 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={startImmediately}
                    onChange={(e) => setStartImmediately(e.target.checked)}
                    className="accent-teal-500"
                  />
                  Start processing immediately after opening workspace (uncheck to review &amp; choose steps manually first)
                </label>
              </div>
            </div>
          )}
        </div>

        {/* Wizard Footer */}
        <div className="px-6 py-4 border-t border-white/8 bg-[#11161f] flex items-center justify-between">
          <div className="text-xs font-mono text-slate-400 tabular-nums">
            {images.length > 0
              ? `${images.length} ${images.length === 1 ? 'image' : 'images'} · ${selectedCRS.epsg} · ${camera.shutterModel === 'linear_rolling' ? 'Rolling Shutter' : 'Global Shutter'}`
              : step === 2
                ? 'Select at least 1 drone image to continue'
                : selectedCRS.epsg}
          </div>

          <div className="flex items-center gap-2.5">
            {step > 1 ? (
              <button
                type="button"
                onClick={() => setStep((s) => (s - 1) as 1 | 2 | 3 | 4 | 5)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#1c2432] hover:bg-[#253042] text-xs font-medium text-slate-200 transition-colors"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Back
              </button>
            ) : (
              <button
                type="button"
                onClick={onCancel}
                className="px-3.5 py-2 rounded-md text-xs text-slate-400 hover:text-slate-100"
              >
                Cancel
              </button>
            )}

            {step < 5 ? (
              <button
                type="button"
                onClick={handleNext}
                disabled={(step === 1 && !projectName.trim()) || (step === 2 && images.length === 0)}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 text-xs font-semibold transition-colors"
              >
                Next
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            ) : (
              <button
                type="button"
                onClick={handleComplete}
                disabled={images.length === 0}
                className="inline-flex items-center gap-1.5 px-5 py-2 rounded-md bg-teal-600 hover:bg-teal-500 disabled:opacity-40 text-white text-xs font-semibold transition-colors"
              >
                <Check className="w-3.5 h-3.5" />
                Finish &amp; Open Workspace
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
