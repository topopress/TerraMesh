import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Check,
  ChevronLeft,
  ChevronRight,
  FolderOpen,
  Layers,
  MapPin,
  Mountain,
  Save,
  Sparkles,
  Box,
} from 'lucide-react';
import type {
  AllProcessingOptions,
  CameraIntrinsics,
  ContourSettings,
  CRSDefinition,
  DroneImage,
  GPUInfo,
  GroundControlPoint,
  LocalSiteCalibration,
  MeasurementItem,
  ProcessingStepKey,
  ProcessingTemplateId,
  ProjectSummary,
  RollingShutterState,
  StepCompletion,
  StepSelection,
  TerrainDataset,
  UnitSystem,
  WorkspaceTab,
} from './types/photogrammetry';
import { DEFAULT_PROCESSING_OPTIONS } from './types/photogrammetry';
import { CRS_CATALOG, DEFAULT_CRS, METERS_TO_US_FT } from './lib/geospatial/crsDatabase';
import { parseJpegExif } from './lib/geospatial/exifParser';
import { buildEmptyTerrainDataset } from './lib/geospatial/terrainEngine';
import { generateContours } from './lib/geospatial/contours';
import { computeMeasurementMetrics } from './lib/geospatial/measurements';
import {
  CAMERA_PRESETS,
  DEFAULT_ROLLING_SHUTTER,
  detectGPUHardware,
} from './lib/geospatial/cameraCalibration';
import {
  computeFlightLocalLayout,
  rebuildSurfaceFromActivePoints,
  reoptimizeBundleWithGcps,
  runStep1InitialSfM,
  runStep2DenseMVS,
  runStep3OrthomosaicAndDSM,
  syncGcpsToTerrainDatum,
} from './lib/photogrammetry/sfmEngine';
import {
  deleteProjectFromCache,
  isDesktopEnvironment,
  loadProjectByIdFromCache,
  loadProjectFromBrowserFile,
  loadProjectFromDesktopPath,
  openDesktopProjectDialog,
  saveProjectWorkspace,
  type FullProjectState,
} from './lib/project/projectPersistence';
import { ProjectStartScreen } from './components/ProjectStartScreen';
import { NewProjectWizard, type NewProjectWizardResult } from './components/NewProjectWizard';
import { RayCloudViewport, type RayCloudLayersState } from './components/RayCloudViewport';
import { OrthomosaicView } from './components/OrthomosaicView';
import { GCPManagerView } from './components/GCPManagerView';
import { ImagePropertiesView } from './components/ImagePropertiesView';
import { CalibrationAndCRSView } from './components/CalibrationAndCRSView';
import { ExportAndBuildView } from './components/ExportAndBuildView';
import { ProcessingBar } from './components/ProcessingBar';
import { StartupSplash } from './components/StartupSplash';

const RECENT_STORAGE_KEY = 'terramesh_recent_projects_v1';
const PROJECT_SNAPSHOT_PREFIX = 'terramesh_project_state_v1_';

interface SavedProjectSnapshot {
  originLat: number;
  originLon: number;
  baseElevationM: number;
  images: DroneImage[];
  gcps: GroundControlPoint[];
  measurements: MeasurementItem[];
}

function loadRecentProjects(): ProjectSummary[] {
  try {
    const raw = localStorage.getItem(RECENT_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as Array<ProjectSummary & { isSample?: boolean }>;
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((p) => p && !p.isSample && p.id !== 'sample-boulder-quarry')
      .map(({ isSample: _drop, ...clean }) => clean);
  } catch {
    return [];
  }
}

function loadLegacyProjectSnapshot(id: string): SavedProjectSnapshot | null {
  try {
    const raw = localStorage.getItem(`${PROJECT_SNAPSHOT_PREFIX}${id}`);
    if (!raw) return null;
    return JSON.parse(raw) as SavedProjectSnapshot;
  } catch {
    return null;
  }
}

function createDefaultContourSettings(units: UnitSystem): ContourSettings {
  return {
    enabled: true,
    intervalM: units === 'us_ft' ? 1 / METERS_TO_US_FT : 0.5, // 1 ft default
    resolutionM: units === 'us_ft' ? 0.5 / METERS_TO_US_FT : 0.25, // 0.5 ft default
    baseElevationM: 0, // 0 ft default
    majorIndexEvery: 5, // Major index every 5 contours
    minVertices: 4,
    smoothingPasses: 0, // 0 smoothing passes
    includeLabels: true,
  };
}

export default function App() {
  // Show web splash preview on launch; inside packaged Windows Electron, the native splash window runs first
  const [showStartupSplash, setShowStartupSplash] = useState<boolean>(() => {
    const win = window as Window & { terrameshDesktop?: { isDesktop?: boolean } };
    return !win.terrameshDesktop?.isDesktop;
  });

  // App lifecycle mode: Start Screen (Create/Open Project) vs Active Project Workspace
  const [projectLoaded, setProjectLoaded] = useState(false);
  const [wizardOpen, setWizardOpen] = useState(false);
  const [recentProjects, setRecentProjects] = useState<ProjectSummary[]>(loadRecentProjects);
  const [openError, setOpenError] = useState<string | null>(null);

  // Active Project Metadata
  const [projectId, setProjectId] = useState<string>('');
  const [projectName, setProjectName] = useState<string>('Untitled Project');
  const [projectDir, setProjectDir] = useState<string>('');
  const [projectPath, setProjectPath] = useState<string>('');
  const [projectTemplate, setProjectTemplate] = useState<ProcessingTemplateId>('3d_maps');
  const [isSavingProject, setIsSavingProject] = useState(false);
  const [saveFeedback, setSaveFeedback] = useState<string | null>(null);

  // Workspace navigation & Pix4D-style Left Layers sidebar
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('raycloud');
  const [layersSidebarOpen, setLayersSidebarOpen] = useState(true);
  const [layers, setLayers] = useState<RayCloudLayersState>({
    cameras: true,
    tiePoints: true,
    gcps: true,
    denseCloud: false,
    disabledPoints: false,
    mesh: true,
    contours: true,
  });

  // 3-Step Processing State
  const [selectedSteps, setSelectedSteps] = useState<StepSelection>({
    step1: true,
    step2: true,
    step3: true,
  });
  const [completedSteps, setCompletedSteps] = useState<StepCompletion>({
    step1: false,
    step2: false,
    step3: false,
  });
  const [isProcessing, setIsProcessing] = useState(false);
  const [runningStep, setRunningStep] = useState<ProcessingStepKey | null>(null);
  const [progressPct, setProgressPct] = useState(0);
  const [statusDetail, setStatusDetail] = useState('');
  const [processingOptions, setProcessingOptions] = useState<AllProcessingOptions>(() => ({
    step1: { ...DEFAULT_PROCESSING_OPTIONS.step1 },
    step2: { ...DEFAULT_PROCESSING_OPTIONS.step2 },
    step3: { ...DEFAULT_PROCESSING_OPTIONS.step3 },
  }));
  const cancelProcessRef = useRef(false);

  // Geospatial Project Data
  const [unitSystem, setUnitSystem] = useState<UnitSystem>('us_ft');
  const [activeCRS, setActiveCRS] = useState<CRSDefinition>(DEFAULT_CRS);
  const [terrain, setTerrain] = useState<TerrainDataset>(() => buildEmptyTerrainDataset());
  const [images, setImages] = useState<DroneImage[]>([]);
  const [gcps, setGcps] = useState<GroundControlPoint[]>([]);
  const [selectedGcpId, setSelectedGcpId] = useState<string | null>(null);
  const [measurements, setMeasurements] = useState<MeasurementItem[]>([]);

  const [contourSettings, setContourSettings] = useState<ContourSettings>(() =>
    createDefaultContourSettings('us_ft')
  );

  const [siteCalibration, setSiteCalibration] = useState<LocalSiteCalibration>({
    enabled: false,
    originLat: terrain.originLat,
    originLon: terrain.originLon,
    falseEasting: 50000,
    falseNorthing: 50000,
    rotationDeg: 0,
    scaleFactor: 1.0,
    geoidOffsetM: 0,
  });

  const [camera, setCamera] = useState<CameraIntrinsics>(CAMERA_PRESETS[0]);
  const [rollingShutter, setRollingShutter] = useState<RollingShutterState>(DEFAULT_ROLLING_SHUTTER);

  const [gpuInfo, setGpuInfo] = useState<GPUInfo>({
    backend: 'WebGL2',
    rendererName: 'Probing GPU...',
    accelerated: true,
    maxTextureSize: 8192,
  });

  useEffect(() => {
    detectGPUHardware().then(setGpuInfo);
  }, []);

  // Persist recent projects list
  useEffect(() => {
    try {
      localStorage.setItem(RECENT_STORAGE_KEY, JSON.stringify(recentProjects));
    } catch {
      // Ignore storage quota issues
    }
  }, [recentProjects]);

  const contours = useMemo(
    () => generateContours(terrain, contourSettings, unitSystem),
    [terrain, contourSettings, unitSystem]
  );

  const { activePointCount, disabledPointCount } = useMemo(() => {
    const total = terrain.pointCloudCount;
    const mask = terrain.pointDisabledMask;
    if (!mask || mask.length !== total) {
      return { activePointCount: total, disabledPointCount: 0 };
    }
    let dis = 0;
    for (let i = 0; i < total; i++) {
      if (mask[i] === 1) dis++;
    }
    return { activePointCount: total - dis, disabledPointCount: dis };
  }, [terrain.pointCloudCount, terrain.pointDisabledMask]);

  const formatPtCount = (n: number) => {
    if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
    if (n >= 1000) return `${(n / 1000).toFixed(1)}k`;
    return String(n);
  };

  const persistFullWorkspace = async (
    overrides?: Partial<FullProjectState>,
    triggerDownload = false
  ) => {
    const nextTerrain = overrides?.terrain ?? terrain;
    const nextContourSettings = overrides?.contourSettings ?? contourSettings;
    const nextUnitSystem = overrides?.unitSystem ?? unitSystem;
    const nextContours =
      overrides?.contours ??
      (overrides?.terrain || overrides?.contourSettings || overrides?.unitSystem
        ? generateContours(nextTerrain, nextContourSettings, nextUnitSystem)
        : contours);

    const stateToSave: FullProjectState = {
      id: overrides?.id ?? projectId,
      name: overrides?.name ?? projectName,
      projectDir: overrides?.projectDir ?? projectDir,
      locationPath: overrides?.locationPath ?? projectPath,
      template: overrides?.template ?? projectTemplate,
      crs: overrides?.crs ?? activeCRS,
      unitSystem: nextUnitSystem,
      siteCalibration: overrides?.siteCalibration ?? siteCalibration,
      camera: overrides?.camera ?? camera,
      rollingShutter: overrides?.rollingShutter ?? rollingShutter,
      processingOptions: overrides?.processingOptions ?? processingOptions,
      contourSettings: nextContourSettings,
      completedSteps: overrides?.completedSteps ?? completedSteps,
      images: overrides?.images ?? images,
      gcps: overrides?.gcps ?? gcps,
      measurements: overrides?.measurements ?? measurements,
      terrain: nextTerrain,
      contours: nextContours,
    };

    if (!stateToSave.id) return null;
    const result = await saveProjectWorkspace(stateToSave, triggerDownload);
    if (result.ok) {
      upsertRecentProject({
        id: stateToSave.id,
        name: stateToSave.name,
        locationPath: result.mode === 'desktop' ? result.savedPath : stateToSave.locationPath,
        createdAt: new Date().toISOString(),
        modifiedAt: new Date().toISOString(),
        imageCount: stateToSave.images.length,
        crsEpsg: stateToSave.crs.epsg,
        crsName: stateToSave.crs.name,
        unitSystem: stateToSave.unitSystem,
        template: stateToSave.template,
        completedSteps: stateToSave.completedSteps,
      });
    }
    return result;
  };

  const handleUpdatePointDisabledMask = (nextMask: Uint8Array, rebuildSurface = true) => {
    const withMask: TerrainDataset = {
      ...terrain,
      pointDisabledMask: nextMask,
    };
    const nextTerrain = rebuildSurface
      ? rebuildSurfaceFromActivePoints(withMask, images, camera, processingOptions.step3)
      : withMask;

    setTerrain(nextTerrain);
    let updatedMeasurements = measurements;
    if (rebuildSurface) {
      updatedMeasurements = measurements.map((m) => ({
        ...m,
        ...computeMeasurementMetrics(m, nextTerrain),
      }));
      setMeasurements(updatedMeasurements);
      let disCnt = 0;
      for (let i = 0; i < nextMask.length; i++) if (nextMask[i] === 1) disCnt++;
      setStatusDetail(
        `Point cloud updated — ${(terrain.pointCloudCount - disCnt).toLocaleString()} active, ${disCnt.toLocaleString()} disabled (DSM & Contours rebuilt excluding disabled layer)`
      );
    }

    if (projectId) {
      void persistFullWorkspace(
        { terrain: nextTerrain, measurements: updatedMeasurements },
        false
      );
    }
  };

  const upsertRecentProject = (summary: ProjectSummary) => {
    setRecentProjects((prev) => {
      const filtered = prev.filter((p) => p.id !== summary.id);
      return [summary, ...filtered].slice(0, 10);
    });
  };

  // Run selected 3-step REAL photogrammetry pipeline sequentially (Step 1 SfM -> Step 2 MVS -> Step 3 True Ortho)
  const executeSelectedSteps = async (
    overrideSteps?: StepSelection,
    overrideTerrain?: TerrainDataset,
    overrideCamera?: CameraIntrinsics,
    overrideRS?: RollingShutterState,
    overrideImages?: DroneImage[],
    overrideGcps?: GroundControlPoint[],
    overrideProcessingOptions?: AllProcessingOptions,
    overrideProjectMeta?: {
      id: string;
      name: string;
      projectDir: string;
      locationPath: string;
      crs: CRSDefinition;
      unitSystem: UnitSystem;
      template: ProcessingTemplateId;
      contourSettings: ContourSettings;
    }
  ) => {
    const stepsToRun = overrideSteps ?? selectedSteps;
    const activeProcOpts = overrideProcessingOptions ?? processingOptions;
    const activeTemplate = overrideProjectMeta?.template ?? projectTemplate;
    const queue: ProcessingStepKey[] = [];
    if (stepsToRun.step1) queue.push('step1');
    if (stepsToRun.step2) queue.push('step2');
    if (stepsToRun.step3) queue.push('step3');
    if (queue.length === 0) return;

    let currentImages = overrideImages ?? images;
    let currentGcps = overrideGcps ?? gcps;
    let currentTerrain = overrideTerrain ?? terrain;
    let currentCam = overrideCamera ?? camera;
    let currentRS = overrideRS ?? rollingShutter;

    if (currentImages.length === 0) {
      setStatusDetail('No images loaded. Add drone photographs to process.');
      return;
    }

    const enabledImgs = currentImages.filter((im) => im.enabled !== false);
    if (enabledImgs.length < 2) {
      setStatusDetail(
        'At least 2 enabled images are required to process. Enable images in the Images tab.'
      );
      return;
    }

    const hasPixels = enabledImgs.some((im) => Boolean(im.previewUrl));
    if (!hasPixels) {
      setStatusDetail(
        'Original image files are not attached to this saved snapshot. Re-add your drone photos in Images or Export to run processing.'
      );
      return;
    }

    cancelProcessRef.current = false;
    setIsProcessing(true);
    setProgressPct(2);

    let updatedCompletion: StepCompletion = { ...completedSteps };

    try {
      for (let idx = 0; idx < queue.length; idx++) {
        if (cancelProcessRef.current) break;
        const stepKey = queue[idx];
        const basePct = (idx / queue.length) * 100;
        const slice = 100 / queue.length;
        setRunningStep(stepKey);

        const stepCallbacks = {
          isCancelled: () => cancelProcessRef.current,
          onProgress: (stepPct: number, detail: string) => {
            setProgressPct(Math.min(99, basePct + (stepPct / 100) * slice));
            setStatusDetail(detail);
          },
        };

        if (stepKey === 'step1') {
          const sfmRes = await runStep1InitialSfM(
            currentImages,
            currentTerrain,
            currentGcps,
            currentCam,
            currentRS,
            activeTemplate,
            stepCallbacks,
            activeProcOpts.step1
          );
          if (cancelProcessRef.current) break;

          currentImages = sfmRes.images;
          currentTerrain = sfmRes.terrain;
          currentGcps = sfmRes.gcps;
          currentCam = sfmRes.camera;
          currentRS = sfmRes.rollingShutter;

          setImages(currentImages);
          setTerrain(currentTerrain);
          setGcps(currentGcps);
          setCamera(currentCam);
          setRollingShutter(currentRS);
          updatedCompletion = { step1: true, step2: false, step3: false };
          setCompletedSteps(updatedCompletion);
          setLayers((prev) => ({ ...prev, cameras: true, tiePoints: true }));
        } else if (stepKey === 'step2') {
          // Ensure Step 1 has produced calibrated poses if user jumps straight to Step 2
          if (!updatedCompletion.step1 && currentTerrain.tiePointCount === 0) {
            const sfmRes = await runStep1InitialSfM(
              currentImages,
              currentTerrain,
              currentGcps,
              currentCam,
              currentRS,
              activeTemplate,
              {
                isCancelled: () => cancelProcessRef.current,
                onProgress: (p, d) => {
                  setProgressPct(Math.min(99, basePct + (p / 100) * slice * 0.35));
                  setStatusDetail(d);
                },
              },
              activeProcOpts.step1
            );
            if (cancelProcessRef.current) break;
            currentImages = sfmRes.images;
            currentTerrain = sfmRes.terrain;
            currentGcps = sfmRes.gcps;
            currentCam = sfmRes.camera;
            currentRS = sfmRes.rollingShutter;
            setImages(currentImages);
            setGcps(currentGcps);
            setCamera(currentCam);
            setRollingShutter(currentRS);
          }

          const nextTerrain = await runStep2DenseMVS(
            currentImages,
            currentTerrain,
            currentGcps,
            currentCam,
            activeTemplate,
            stepCallbacks,
            activeProcOpts.step2
          );
          if (cancelProcessRef.current) break;

          currentTerrain = nextTerrain;
          setTerrain(nextTerrain);
          setMeasurements((prev) =>
            prev.map((m) => ({ ...m, ...computeMeasurementMetrics(m, nextTerrain) }))
          );
          updatedCompletion = { ...updatedCompletion, step1: true, step2: true };
          setCompletedSteps(updatedCompletion);
          setLayers((prev) => ({
            ...prev,
            denseCloud: true,
            mesh: activeProcOpts.step2.generateMesh,
          }));
        } else if (stepKey === 'step3') {
          const nextTerrain = await runStep3OrthomosaicAndDSM(
            currentImages,
            currentTerrain,
            currentCam,
            activeTemplate,
            stepCallbacks,
            activeProcOpts.step3
          );
          if (cancelProcessRef.current) break;

          currentTerrain = nextTerrain;
          setTerrain(nextTerrain);
          setMeasurements((prev) =>
            prev.map((m) => ({ ...m, ...computeMeasurementMetrics(m, nextTerrain) }))
          );
          updatedCompletion = { ...updatedCompletion, step1: true, step2: true, step3: true };
          setCompletedSteps(updatedCompletion);
          setLayers((prev) => ({ ...prev, contours: activeProcOpts.step3.generateContours }));
        }
      }
    } finally {
      setProgressPct(cancelProcessRef.current ? 0 : 100);
      setRunningStep(null);
      setIsProcessing(false);
      if (cancelProcessRef.current) {
        setStatusDetail('Processing cancelled.');
      }
    }

    // Auto-save full project folder structure & cache after processing
    const activeId = overrideProjectMeta?.id ?? projectId;
    if (activeId && !cancelProcessRef.current) {
      await persistFullWorkspace(
        {
          id: activeId,
          name: overrideProjectMeta?.name ?? projectName,
          projectDir: overrideProjectMeta?.projectDir ?? projectDir,
          locationPath: overrideProjectMeta?.locationPath ?? projectPath,
          crs: overrideProjectMeta?.crs ?? activeCRS,
          unitSystem: overrideProjectMeta?.unitSystem ?? unitSystem,
          template: activeTemplate,
          contourSettings: overrideProjectMeta?.contourSettings ?? contourSettings,
          processingOptions: activeProcOpts,
          camera: currentCam,
          rollingShutter: currentRS,
          completedSteps: updatedCompletion,
          images: currentImages,
          gcps: currentGcps,
          terrain: currentTerrain,
        },
        false
      );
    }
  };

  // Restore a full saved workspace (from Electron disk folder, browser .tmproj archive, or IndexedDB cache)
  const applyLoadedWorkspace = (loaded: FullProjectState) => {
    setOpenError(null);
    setProjectId(loaded.id);
    setProjectName(loaded.name);
    setProjectDir(loaded.projectDir);
    setProjectPath(loaded.locationPath);
    setProjectTemplate(loaded.template);
    setActiveCRS(loaded.crs);
    setUnitSystem(loaded.unitSystem);
    setSiteCalibration(loaded.siteCalibration);
    setCamera(loaded.camera);
    setRollingShutter(loaded.rollingShutter);
    setProcessingOptions(loaded.processingOptions);
    setContourSettings(loaded.contourSettings);
    setTerrain(loaded.terrain);
    setImages(loaded.images);
    setGcps(loaded.gcps);
    setSelectedGcpId(loaded.gcps[0]?.id ?? null);
    setMeasurements(loaded.measurements);
    setCompletedSteps(loaded.completedSteps);

    const nextSelected: StepSelection =
      loaded.completedSteps.step1 && !loaded.completedSteps.step2
        ? { step1: false, step2: true, step3: true }
        : loaded.completedSteps.step1 && loaded.completedSteps.step2 && !loaded.completedSteps.step3
          ? { step1: false, step2: false, step3: true }
          : { step1: true, step2: true, step3: true };
    setSelectedSteps(nextSelected);

    setLayers({
      cameras: true,
      tiePoints: true,
      gcps: true,
      denseCloud: loaded.completedSteps.step2 && loaded.terrain.pointCloudCount > 0,
      disabledPoints: false,
      mesh: loaded.completedSteps.step2 && Boolean(loaded.terrain.hasReconstructedSurface),
      contours: loaded.completedSteps.step3,
    });

    const doneCount = [
      loaded.completedSteps.step1,
      loaded.completedSteps.step2,
      loaded.completedSteps.step3,
    ].filter(Boolean).length;
    setStatusDetail(
      `Loaded "${loaded.name}" · Steps ${doneCount}/3 restored · ${loaded.terrain.pointCloudCount.toLocaleString()} dense points`
    );

    upsertRecentProject({
      id: loaded.id,
      name: loaded.name,
      locationPath: loaded.locationPath,
      createdAt: loaded.savedAt || new Date().toISOString(),
      modifiedAt: new Date().toISOString(),
      imageCount: loaded.images.length,
      crsEpsg: loaded.crs.epsg,
      crsName: loaded.crs.name,
      unitSystem: loaded.unitSystem,
      template: loaded.template,
      completedSteps: loaded.completedSteps,
    });

    setProjectLoaded(true);
    setActiveTab('raycloud');
  };

  // Finish New Project Wizard
  const handleWizardFinish = (res: NewProjectWizardResult) => {
    const newId = `proj_${Date.now()}`;
    const imgCount = res.images.length;
    const originLat =
      imgCount > 0
        ? res.images.reduce((sum, img) => sum + img.lat, 0) / imgCount
        : 40.015;
    const originLon =
      imgCount > 0
        ? res.images.reduce((sum, img) => sum + img.lon, 0) / imgCount
        : -105.2705;
    const meanAbsAltM =
      imgCount > 0
        ? res.images.reduce((sum, img) => sum + img.altitudeM, 0) / imgCount
        : 100;
    const meanRelAltM =
      imgCount > 0
        ? res.images.reduce((sum, img) => sum + (img.relativeAltitudeM ?? img.localY ?? 65), 0) /
          imgCount
        : 65;
    const baseElevationM = Number(Math.max(0, meanAbsAltM - meanRelAltM).toFixed(2));

    const uncalibratedImgs = res.images.map((i) => ({ ...i, calibrated: false }));
    const freshTerrain = buildEmptyTerrainDataset({
      name: res.name,
      originLat,
      originLon,
      baseElevationM,
      images: uncalibratedImgs,
    });

    const nextContourSettings = createDefaultContourSettings(res.unitSystem);
    const nextProcOpts: AllProcessingOptions = {
      step1: { ...DEFAULT_PROCESSING_OPTIONS.step1 },
      step2: {
        ...DEFAULT_PROCESSING_OPTIONS.step2,
        meshResolution:
          res.template === '3d_models'
            ? 'high'
            : res.template === 'rapid'
              ? 'low'
              : 'medium',
      },
      step3: {
        ...DEFAULT_PROCESSING_OPTIONS.step3,
        dsmSmoothingType: res.template === '3d_models' ? 'sharp' : 'medium',
      },
    };
    const nextSiteCal: LocalSiteCalibration = {
      ...siteCalibration,
      enabled: false,
      originLat,
      originLon,
    };

    setOpenError(null);
    setProjectId(newId);
    setProjectName(res.name);
    setProjectDir(res.projectDir);
    setProjectPath(res.locationPath);
    setProjectTemplate(res.template);
    setActiveCRS(res.crs);
    setUnitSystem(res.unitSystem);
    setCamera(res.camera);
    setRollingShutter(res.rollingShutter);
    setProcessingOptions(nextProcOpts);
    setContourSettings(nextContourSettings);
    setTerrain(freshTerrain);
    setImages(uncalibratedImgs);
    setGcps([]);
    setSelectedGcpId(null);
    setMeasurements([]);
    setStatusDetail('');
    setSiteCalibration(nextSiteCal);

    // Brand new project starts unprocessed so user can run Step 1, Step 2, Step 3 individually or all 3
    const initialDone: StepCompletion = { step1: false, step2: false, step3: false };
    setCompletedSteps(initialDone);
    setSelectedSteps(res.initialStepSelection);
    setLayers({
      cameras: true,
      tiePoints: true,
      gcps: true,
      denseCloud: false,
      disabledPoints: false,
      mesh: true,
      contours: true,
    });

    // Immediately create structured project folder on disk (Electron) & cache in IndexedDB
    void persistFullWorkspace(
      {
        id: newId,
        name: res.name,
        projectDir: res.projectDir,
        locationPath: res.locationPath,
        template: res.template,
        crs: res.crs,
        unitSystem: res.unitSystem,
        siteCalibration: nextSiteCal,
        camera: res.camera,
        rollingShutter: res.rollingShutter,
        processingOptions: nextProcOpts,
        contourSettings: nextContourSettings,
        completedSteps: initialDone,
        images: uncalibratedImgs,
        gcps: [],
        measurements: [],
        terrain: freshTerrain,
        contours: [],
      },
      false
    );

    setWizardOpen(false);
    setProjectLoaded(true);
    setActiveTab('raycloud');

    if (res.startImmediately) {
      window.setTimeout(() => {
        executeSelectedSteps(
          res.initialStepSelection,
          freshTerrain,
          res.camera,
          res.rollingShutter,
          uncalibratedImgs,
          [],
          nextProcOpts,
          {
            id: newId,
            name: res.name,
            projectDir: res.projectDir,
            locationPath: res.locationPath,
            crs: res.crs,
            unitSystem: res.unitSystem,
            template: res.template,
            contourSettings: nextContourSettings,
          }
        );
      }, 150);
    }
  };

  // Open Recent Project — loads full structured workspace (Electron disk folder -> IndexedDB cache -> legacy fallback)
  const handleOpenRecentProject = async (summary: ProjectSummary) => {
    setOpenError(null);
    try {
      if (isDesktopEnvironment() && summary.locationPath) {
        const fromDisk = await loadProjectFromDesktopPath(summary.locationPath);
        if (fromDisk) {
          applyLoadedWorkspace(fromDisk);
          return;
        }
      }

      const fromCache = await loadProjectByIdFromCache(summary.id);
      if (fromCache) {
        applyLoadedWorkspace(fromCache);
        return;
      }

      // Legacy fallback for projects created prior to v2 structured storage
      const matchedCRS =
        CRS_CATALOG.find(
          (c) =>
            c.epsg === summary.crsEpsg &&
            (summary.unitSystem === 'us_ft' ? c.units === 'us-ft' : c.units === 'm')
        ) ||
        CRS_CATALOG.find((c) => c.epsg === summary.crsEpsg) ||
        DEFAULT_CRS;

      const snapshot = loadLegacyProjectSnapshot(summary.id);
      const loadedImgs = (snapshot?.images ?? []).map((im) => ({
        ...im,
        calibrated: false,
      }));
      const loadedTerrain = buildEmptyTerrainDataset({
        name: summary.name,
        originLat: snapshot?.originLat ?? 40.015,
        originLon: snapshot?.originLon ?? -105.2705,
        baseElevationM: snapshot?.baseElevationM ?? 0,
        images: loadedImgs,
      });
      const loadedGcps = syncGcpsToTerrainDatum(
        snapshot?.gcps ?? [],
        loadedTerrain.originLat,
        loadedTerrain.originLon,
        loadedTerrain.baseElevationM
      );
      const fallbackState: FullProjectState = {
        id: summary.id,
        name: summary.name,
        projectDir: '',
        locationPath: summary.locationPath,
        template: summary.template,
        crs: matchedCRS,
        unitSystem: summary.unitSystem,
        siteCalibration: {
          ...siteCalibration,
          enabled: false,
          originLat: loadedTerrain.originLat,
          originLon: loadedTerrain.originLon,
        },
        camera,
        rollingShutter,
        processingOptions,
        contourSettings: createDefaultContourSettings(summary.unitSystem),
        completedSteps: { step1: false, step2: false, step3: false },
        images: loadedImgs,
        gcps: loadedGcps,
        measurements: snapshot?.measurements ?? [],
        terrain: loadedTerrain,
        contours: [],
      };
      applyLoadedWorkspace(fallbackState);
    } catch {
      setOpenError('Could not load saved project workspace.');
    }
  };

  // Open .tmproj via native Electron Windows dialog
  const handleOpenDesktopProject = async () => {
    setOpenError(null);
    try {
      const pickedPath = await openDesktopProjectDialog();
      if (!pickedPath) return;
      const loaded = await loadProjectFromDesktopPath(pickedPath);
      if (!loaded) {
        setOpenError('Could not open project file. Ensure the .tmproj file and its project folders exist.');
        return;
      }
      applyLoadedWorkspace(loaded);
    } catch {
      setOpenError('Failed to open TerraMesh project from disk.');
    }
  };

  // Open .tmproj file from browser file picker (supports v2 ZIP workspace archive & legacy v1 JSON)
  const handleOpenProjectFile = async (file: File) => {
    setOpenError(null);
    try {
      const loaded = await loadProjectFromBrowserFile(file);
      applyLoadedWorkspace(loaded);
      // Cache opened workspace into IndexedDB so it resumes instantly from Recent Projects
      void saveProjectWorkspace(loaded, false);
    } catch {
      setOpenError('Could not open project file. Ensure it is a valid TerraMesh .tmproj file.');
    }
  };

  // Save full structured project workspace (disk folder in Electron, self-contained .tmproj archive in browser)
  const handleSaveProjectFile = async () => {
    if (isSavingProject) return;
    setIsSavingProject(true);
    try {
      const res = await persistFullWorkspace(undefined, true);
      if (res && res.ok) {
        const mb = (res.sizeBytes / (1024 * 1024)).toFixed(2);
        const msg =
          res.mode === 'desktop'
            ? `Saved project workspace (${mb} MB) to ${res.savedPath}`
            : `Saved complete .tmproj workspace archive (${mb} MB)`;
        setStatusDetail(msg);
        setSaveFeedback(`Saved (${mb} MB)`);
        if (res.mode === 'desktop' && res.savedPath) {
          setProjectPath(res.savedPath);
        }
        window.setTimeout(() => setSaveFeedback(null), 3500);
      } else {
        setStatusDetail(res?.error || 'Could not save project workspace.');
      }
    } finally {
      setIsSavingProject(false);
    }
  };

  const handleSelectCRS = (crs: CRSDefinition) => {
    setActiveCRS(crs);
    if (crs.units === 'us-ft' || crs.units === 'ft') setUnitSystem('us_ft');
    else if (crs.units === 'm') setUnitSystem('metric');
  };

  const handleUploadDroneFiles = async (fileList: FileList) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;

    const rawItems: Array<{
      file: File;
      exif: ReturnType<typeof parseJpegExif>;
      previewUrl: string;
      dims: { w: number; h: number };
    }> = [];

    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      const buffer = await file.arrayBuffer();
      const exif = parseJpegExif(buffer);

      const previewUrl: string = await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result || ''));
        reader.readAsDataURL(file);
      });
      const dims = await new Promise<{ w: number; h: number }>((resolve) => {
        const img = new Image();
        img.onload = () => resolve({ w: img.naturalWidth || 4000, h: img.naturalHeight || 3000 });
        img.onerror = () => resolve({ w: 4000, h: 3000 });
        img.src = previewUrl;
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
      })),
      terrain.originLat,
      terrain.originLon
    );

    const parsedImages: DroneImage[] = rawItems.map((item, i) => {
      const pos = layout.positions[i];
      return {
        id: `upload_${Date.now()}_${i}`,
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
        focalLengthMm: item.exif.focalLengthMm ?? camera.focalLengthMm,
        focalLength35mm: item.exif.focalLength35mm,
        cameraModel: [item.exif.make, item.exif.model].filter(Boolean).join(' ') || camera.name,
        timestamp: item.exif.dateTime ?? new Date().toISOString(),
        calibrated: false,
        previewUrl: item.previewUrl,
        isUserUpload: true,
        keypointsCount: 0,
      };
    });

    if (parsedImages.length > 0) {
      setImages((prev) => {
        // If existing images were snapshot placeholders without pixels, replace them with uploaded files
        const keepPrev = prev.filter((im) => Boolean(im.previewUrl));
        const combined = [...keepPrev, ...parsedImages];
        if (!completedSteps.step2) {
          const nextT = buildEmptyTerrainDataset({
            name: projectName,
            originLat: layout.originLat,
            originLon: layout.originLon,
            baseElevationM: layout.baseElevationM,
            images: combined,
          });
          setTerrain(nextT);
          setGcps((prevGcps) =>
            syncGcpsToTerrainDatum(prevGcps, nextT.originLat, nextT.originLon, nextT.baseElevationM)
          );
        }
        return combined;
      });
    }
  };

  const enabledImageCount = useMemo(
    () => images.filter((im) => im.enabled !== false).length,
    [images]
  );

  const markedControlGcpCount = useMemo(
    () => gcps.filter((g) => g.type !== 'checkpoint' && g.marks.length >= 2).length,
    [gcps]
  );

  const handleReoptimizeBundle = (): string => {
    const res = reoptimizeBundleWithGcps(images, terrain, gcps, camera);
    setImages(res.images);
    setTerrain(res.terrain);
    setGcps(res.gcps);
    setCamera(res.camera);

    const scale = unitSystem === 'us_ft' ? METERS_TO_US_FT : 1;
    const unit = unitSystem === 'us_ft' ? 'ft' : 'm';
    const summary =
      res.alignedGcpCount > 0
        ? `Reoptimized to ${res.alignedGcpCount} GCP${res.alignedGcpCount === 1 ? '' : 's'} · ΔZ ${
            res.verticalShiftM >= 0 ? '+' : ''
          }${(res.verticalShiftM * scale).toFixed(2)} ${unit} · 3D RMS ${(res.rmsBeforeM * scale).toFixed(2)} → ${(res.rmsAfterM * scale).toFixed(3)} ${unit}`
        : 'Mark at least 1 non-checkpoint GCP in 2+ images before running Reoptimize.';
    setStatusDetail(summary);
    if (projectId && res.alignedGcpCount > 0) {
      void persistFullWorkspace(
        {
          images: res.images,
          terrain: res.terrain,
          gcps: res.gcps,
          camera: res.camera,
        },
        false
      );
    }
    return summary;
  };

  // Show Project Start Screen when no project is open yet
  if (!projectLoaded) {
    return (
      <>
        <ProjectStartScreen
          recentProjects={recentProjects}
          gpuInfo={gpuInfo}
          openError={openError}
          onStartNewProject={() => {
            setOpenError(null);
            setWizardOpen(true);
          }}
          onOpenRecentProject={handleOpenRecentProject}
          onOpenProjectFile={handleOpenProjectFile}
          onOpenDesktopProject={handleOpenDesktopProject}
          onDeleteRecentProject={(id) => {
            setRecentProjects((prev) => prev.filter((p) => p.id !== id));
            void deleteProjectFromCache(id);
            try {
              localStorage.removeItem(`${PROJECT_SNAPSHOT_PREFIX}${id}`);
            } catch {
              // ignore
            }
          }}
        />
        {wizardOpen && (
          <NewProjectWizard
            onCancel={() => setWizardOpen(false)}
            onFinish={handleWizardFinish}
          />
        )}
        {showStartupSplash && (
          <StartupSplash onComplete={() => setShowStartupSplash(false)} />
        )}
      </>
    );
  }

  const navItems: Array<{ id: WorkspaceTab; label: string }> = [
    { id: 'raycloud', label: 'rayCloud' },
    { id: 'orthomosaic', label: 'Mosaic Editor' },
    { id: 'gcps', label: 'GCP / MTP' },
    { id: 'images', label: 'Images' },
    { id: 'calibration', label: 'Camera & CRS' },
    { id: 'export', label: 'Export' },
  ];

  return (
    <div className="flex flex-col w-screen h-screen overflow-hidden bg-[#0d1117] text-slate-100">
      {/* Top Bar: Strict 3-Zone Contract */}
      <header className="h-14 shrink-0 flex items-center justify-between gap-8 px-5 border-b border-white/8 bg-[#141a23]">
        <button
          onClick={() => setProjectLoaded(false)}
          title="Return to Project Start Screen"
          className="inline-flex items-center gap-2 text-base font-bold tracking-tight text-slate-100 hover:text-amber-400 transition-colors whitespace-nowrap shrink-0"
        >
          <img
            src={`${import.meta.env.BASE_URL}assets/aistudio/mesh_only_f24e297d.png`}
            alt="TerraMesh logo"
            className="h-8 w-8 object-contain shrink-0"
          />
          <span>TerraMesh</span>
        </button>

        <nav className="flex items-center gap-6 overflow-x-auto">
          {navItems.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`relative py-4 text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                  active ? 'text-amber-400' : 'text-slate-400 hover:text-slate-100'
                }`}
              >
                {item.label}
                {active && (
                  <span className="absolute bottom-0 left-0 right-0 h-0.5 bg-amber-400" />
                )}
              </button>
            );
          })}
        </nav>

        <div className="shrink-0">
          <button
            onClick={handleSaveProjectFile}
            disabled={isSavingProject}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-md bg-[#1f2937] hover:bg-[#2a384c] disabled:opacity-60 text-slate-100 text-xs font-medium whitespace-nowrap shrink-0 transition-colors"
            title={projectPath || 'Save project workspace'}
          >
            <Save className="w-3.5 h-3.5 text-teal-400" />
            {isSavingProject ? 'Saving...' : saveFeedback ? saveFeedback : 'Save Project'}
          </button>
        </div>
      </header>

      {/* Main Pix4Dmapper Body: Optional Left Layers Panel + Central Workspace */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Left Pix4Dmapper Layers Panel (shown on rayCloud tab) */}
        {activeTab === 'raycloud' && (
          <aside
            className={`shrink-0 border-r border-white/8 bg-[#11161f] flex flex-col transition-all duration-200 ${
              layersSidebarOpen ? 'w-[248px]' : 'w-10'
            }`}
          >
            <div className="px-3 py-2.5 border-b border-white/8 flex items-center justify-between">
              {layersSidebarOpen && (
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-slate-100 truncate">{projectName}</div>
                  <div className="text-[10px] font-mono text-slate-400 truncate">
                    {activeCRS.epsg} · {unitSystem === 'us_ft' ? 'ftUS' : 'm'}
                  </div>
                </div>
              )}
              <button
                onClick={() => setLayersSidebarOpen((v) => !v)}
                className="p-1 text-slate-400 hover:text-white rounded shrink-0"
                title={layersSidebarOpen ? 'Collapse Layers' : 'Expand Layers'}
              >
                {layersSidebarOpen ? (
                  <ChevronLeft className="w-4 h-4" />
                ) : (
                  <ChevronRight className="w-4 h-4" />
                )}
              </button>
            </div>

            {layersSidebarOpen && (
              <div className="flex-1 overflow-y-auto p-3 space-y-4 text-xs">
                {/* Project Switcher Actions */}
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => setWizardOpen(true)}
                    className="px-2 py-1.5 rounded bg-[#18212f] hover:bg-[#222f42] text-slate-200 text-[11px] font-medium transition-colors"
                  >
                    New Project
                  </button>
                  <button
                    onClick={() => setProjectLoaded(false)}
                    className="inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded bg-[#18212f] hover:bg-[#222f42] text-slate-200 text-[11px] font-medium transition-colors"
                  >
                    <FolderOpen className="w-3 h-3" />
                    Projects
                  </button>
                </div>

                {/* Pix4D-style Layer Checkboxes Tree */}
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold text-slate-400 px-1">Layers</div>

                  <div className="flex items-center justify-between gap-1 px-2 py-1.5 rounded hover:bg-[#18212f]">
                    <label className="inline-flex items-center gap-2 text-slate-200 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={layers.cameras}
                        onChange={(e) => setLayers((l) => ({ ...l, cameras: e.target.checked }))}
                        className="accent-amber-500"
                      />
                      <Camera className="w-3.5 h-3.5 text-sky-400" />
                      Cameras
                    </label>
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                        {enabledImageCount < images.length
                          ? `${enabledImageCount}/${images.length}`
                          : images.length}
                      </span>
                      <button
                        type="button"
                        onClick={() => setActiveTab('images')}
                        className="px-1.5 py-0.5 rounded bg-[#1f2937] hover:bg-amber-500/20 text-[10px] text-slate-300 hover:text-amber-300 transition-colors"
                        title="Open Image Properties Editor"
                      >
                        Edit
                      </button>
                    </div>
                  </div>

                  <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded hover:bg-[#18212f] cursor-pointer">
                    <span
                      className={`inline-flex items-center gap-2 ${
                        completedSteps.step1 ? 'text-slate-200' : 'text-slate-500'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={layers.tiePoints}
                        disabled={!completedSteps.step1}
                        onChange={(e) => setLayers((l) => ({ ...l, tiePoints: e.target.checked }))}
                        className="accent-amber-500"
                      />
                      <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                      Tie Points
                    </span>
                    <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                      {completedSteps.step1 ? formatPtCount(terrain.tiePointCount) : '—'}
                    </span>
                  </label>

                  <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded hover:bg-[#18212f] cursor-pointer">
                    <span className="inline-flex items-center gap-2 text-slate-200">
                      <input
                        type="checkbox"
                        checked={layers.gcps}
                        onChange={(e) => setLayers((l) => ({ ...l, gcps: e.target.checked }))}
                        className="accent-amber-500"
                      />
                      <MapPin className="w-3.5 h-3.5 text-teal-400" />
                      GCPs / MTPs
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">{gcps.length}</span>
                  </label>

                  <div className="space-y-0.5">
                    <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded hover:bg-[#18212f] cursor-pointer">
                      <span
                        className={`inline-flex items-center gap-2 ${
                          completedSteps.step2 ? 'text-slate-200' : 'text-slate-500'
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={layers.denseCloud}
                          disabled={!completedSteps.step2}
                          onChange={(e) => setLayers((l) => ({ ...l, denseCloud: e.target.checked }))}
                          className="accent-amber-500"
                        />
                        <Layers className="w-3.5 h-3.5 text-slate-300" />
                        Point Clouds
                      </span>
                      <span className="font-mono text-[10px] text-slate-500 tabular-nums">
                        {completedSteps.step2 ? formatPtCount(activePointCount) : 'Step 2'}
                      </span>
                    </label>

                    {/* Pix4D-style Point Groups sub-layers (Active vs Disabled excluded from DSM & Contours) */}
                    {completedSteps.step2 && terrain.pointCloudCount > 0 && (
                      <div className="ml-5 pl-2 border-l border-white/10 space-y-0.5">
                        <label className="flex items-center justify-between gap-2 px-2 py-1 rounded hover:bg-[#18212f] cursor-pointer text-[11px]">
                          <span className="inline-flex items-center gap-1.5 text-slate-300">
                            <input
                              type="checkbox"
                              checked={layers.denseCloud}
                              onChange={(e) =>
                                setLayers((l) => ({ ...l, denseCloud: e.target.checked }))
                              }
                              className="accent-teal-400"
                            />
                            <span className="w-2 h-2 rounded-full bg-teal-400 shrink-0" />
                            Active (DSM)
                          </span>
                          <span className="font-mono text-[10px] text-slate-400 tabular-nums">
                            {formatPtCount(activePointCount)}
                          </span>
                        </label>

                        <label className="flex items-center justify-between gap-2 px-2 py-1 rounded hover:bg-[#18212f] cursor-pointer text-[11px]">
                          <span className="inline-flex items-center gap-1.5 text-rose-300">
                            <input
                              type="checkbox"
                              checked={layers.disabledPoints}
                              onChange={(e) =>
                                setLayers((l) => ({ ...l, disabledPoints: e.target.checked }))
                              }
                              className="accent-rose-500"
                            />
                            <span className="w-2 h-2 rounded-full bg-rose-500 shrink-0" />
                            Disabled
                          </span>
                          <span className="font-mono text-[10px] text-rose-400 tabular-nums">
                            {formatPtCount(disabledPointCount)}
                          </span>
                        </label>
                      </div>
                    )}
                  </div>

                  <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded hover:bg-[#18212f] cursor-pointer">
                    <span
                      className={`inline-flex items-center gap-2 ${
                        completedSteps.step2 ? 'text-slate-200' : 'text-slate-500'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={layers.mesh}
                        disabled={!completedSteps.step2}
                        onChange={(e) => setLayers((l) => ({ ...l, mesh: e.target.checked }))}
                        className="accent-amber-500"
                      />
                      <Box className="w-3.5 h-3.5 text-teal-400" />
                      3D Textured Mesh
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">
                      {completedSteps.step2 ? 'Step 2' : '—'}
                    </span>
                  </label>

                  <label className="flex items-center justify-between gap-2 px-2 py-1.5 rounded hover:bg-[#18212f] cursor-pointer">
                    <span
                      className={`inline-flex items-center gap-2 ${
                        completedSteps.step3 ? 'text-slate-200' : 'text-slate-500'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={layers.contours}
                        disabled={!completedSteps.step3}
                        onChange={(e) => setLayers((l) => ({ ...l, contours: e.target.checked }))}
                        className="accent-amber-500"
                      />
                      <Mountain className="w-3.5 h-3.5 text-amber-400" />
                      Contour Lines
                    </span>
                    <span className="font-mono text-[10px] text-slate-500">
                      {completedSteps.step3 ? contours.length : 'Step 3'}
                    </span>
                  </label>
                </div>

                {/* Step Completion Overview */}
                <div className="pt-3 border-t border-white/8 space-y-1.5">
                  <div className="text-[11px] font-semibold text-slate-400 px-1">
                    Pipeline Status
                  </div>
                  {(
                    [
                      { key: 'step1', label: '1. Initial Processing' },
                      { key: 'step2', label: '2. Point Cloud & Mesh' },
                      { key: 'step3', label: '3. DSM & Orthomosaic' },
                    ] as const
                  ).map((st) => {
                    const done = completedSteps[st.key];
                    return (
                      <div
                        key={st.key}
                        className="flex items-center justify-between px-2 py-1 text-[11px]"
                      >
                        <span className={done ? 'text-slate-200' : 'text-slate-500'}>
                          {st.label}
                        </span>
                        {done ? (
                          <Check className="w-3.5 h-3.5 text-teal-400" />
                        ) : (
                          <span className="font-mono text-[10px] text-slate-600">Pending</span>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </aside>
        )}

        {/* Central Active View */}
        <main className="flex-1 min-w-0 min-h-0 relative overflow-hidden">
          {activeTab === 'raycloud' && (
            <RayCloudViewport
              terrain={terrain}
              images={images}
              gcps={gcps}
              contours={contours}
              layers={layers}
              completedSteps={completedSteps}
              measurements={measurements}
              onAddMeasurement={(item) => setMeasurements((prev) => [item, ...prev])}
              onUpdateMeasurement={(id, patch) =>
                setMeasurements((prev) =>
                  prev.map((m) => (m.id === id ? { ...m, ...patch } : m))
                )
              }
              onDeleteMeasurement={(id) =>
                setMeasurements((prev) => prev.filter((m) => m.id !== id))
              }
              onUpdatePointDisabledMask={handleUpdatePointDisabledMask}
              onEnsureDenseCloudVisible={() =>
                setLayers((l) => (l.denseCloud ? l : { ...l, denseCloud: true }))
              }
              activeCRS={activeCRS}
              siteCalibration={siteCalibration}
              unitSystem={unitSystem}
              onUnitSystemChange={setUnitSystem}
              selectedGcpId={selectedGcpId}
              camera={camera}
              onReoptimizeBundle={handleReoptimizeBundle}
            />
          )}

          {activeTab === 'orthomosaic' && (
            <OrthomosaicView
              terrain={terrain}
              images={images}
              gcps={gcps}
              contours={contours}
              activeCRS={activeCRS}
              siteCalibration={siteCalibration}
              unitSystem={unitSystem}
              step3Complete={completedSteps.step3}
              onRunStep3Now={() =>
                executeSelectedSteps({ step1: false, step2: false, step3: true })
              }
            />
          )}

          {activeTab === 'gcps' && (
            <GCPManagerView
              terrain={terrain}
              images={images}
              gcps={gcps}
              selectedGcpId={selectedGcpId}
              onSelectGcp={setSelectedGcpId}
              onAddGcp={(gcp) => setGcps((prev) => [...prev, gcp])}
              onUpdateGcp={(id, patch) =>
                setGcps((prev) => prev.map((g) => (g.id === id ? { ...g, ...patch } : g)))
              }
              onDeleteGcp={(id) => setGcps((prev) => prev.filter((g) => g.id !== id))}
              onReoptimizeBundle={handleReoptimizeBundle}
              activeCRS={activeCRS}
              siteCalibration={siteCalibration}
              unitSystem={unitSystem}
              camera={camera}
            />
          )}

          {activeTab === 'images' && (
            <ImagePropertiesView
              images={images}
              terrain={terrain}
              activeCRS={activeCRS}
              siteCalibration={siteCalibration}
              unitSystem={unitSystem}
              onUpdateImages={setImages}
              onUploadDroneFiles={handleUploadDroneFiles}
            />
          )}

          {activeTab === 'calibration' && (
            <CalibrationAndCRSView
              terrain={terrain}
              activeCRS={activeCRS}
              onSelectCRS={handleSelectCRS}
              siteCalibration={siteCalibration}
              onChangeSiteCalibration={setSiteCalibration}
              camera={camera}
              onChangeCamera={setCamera}
              rollingShutter={rollingShutter}
              onChangeRollingShutter={setRollingShutter}
            />
          )}

          {activeTab === 'export' && (
            <ExportAndBuildView
              terrain={terrain}
              images={images}
              gcps={gcps}
              contours={contours}
              contourSettings={contourSettings}
              onChangeContourSettings={setContourSettings}
              activeCRS={activeCRS}
              siteCalibration={siteCalibration}
              camera={camera}
              rollingShutter={rollingShutter}
              unitSystem={unitSystem}
              gpuInfo={gpuInfo}
              completedSteps={completedSteps}
            />
          )}
        </main>
      </div>

      {/* Persistent Pix4Dmapper 3-Step Processing Bar */}
      <ProcessingBar
        selectedSteps={selectedSteps}
        onToggleStep={(key) =>
          setSelectedSteps((prev) => ({ ...prev, [key]: !prev[key] }))
        }
        onSelectAllSteps={() =>
          setSelectedSteps({ step1: true, step2: true, step3: true })
        }
        completedSteps={completedSteps}
        isProcessing={isProcessing}
        runningStep={runningStep}
        progressPct={progressPct}
        statusDetail={statusDetail}
        gpuInfo={gpuInfo}
        processingOptions={processingOptions}
        onChangeProcessingOptions={setProcessingOptions}
        contourSettings={contourSettings}
        onChangeContourSettings={setContourSettings}
        unitSystem={unitSystem}
        onStartProcessing={() => executeSelectedSteps()}
        onStopProcessing={() => {
          cancelProcessRef.current = true;
        }}
        canReoptimize={completedSteps.step1 && markedControlGcpCount > 0}
        markedGcpCount={markedControlGcpCount}
        onReoptimize={handleReoptimizeBundle}
      />

      {/* New Project Wizard Modal (can also be triggered anytime from inside workspace) */}
      {wizardOpen && (
        <NewProjectWizard
          onCancel={() => setWizardOpen(false)}
          onFinish={handleWizardFinish}
        />
      )}
    </div>
  );
}
