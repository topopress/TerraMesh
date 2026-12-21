import React, { useRef, useState } from 'react';
import {
  Box,
  CheckCircle2,
  Cpu,
  Download,
  FileCode2,
  GitBranch,
  ImagePlus,
  Layers,
  Mountain,
  Terminal,
} from 'lucide-react';
import type {
  CameraIntrinsics,
  ContourLine,
  ContourSettings,
  CRSDefinition,
  DroneImage,
  GPUInfo,
  GroundControlPoint,
  LocalSiteCalibration,
  RollingShutterState,
  StepCompletion,
  TerrainDataset,
  UnitSystem,
} from '../types/photogrammetry';
import { METERS_TO_US_FT } from '../lib/geospatial/crsDatabase';
import { exportPointCloudToLAS } from '../lib/exporters/lasExporter';
import { exportMeshToSLPK } from '../lib/exporters/slpkExporter';
import { exportContoursToDXF } from '../lib/exporters/dxfExporter';
import {
  exportOrthomosaicToGeoTIFF,
  exportOrthomosaicToJpgAndJgw,
} from '../lib/exporters/geotiffExporter';
import { triggerFileDownload } from '../lib/exporters/orthoExporter';

interface ExportAndBuildViewProps {
  terrain: TerrainDataset;
  images: DroneImage[];
  gcps: GroundControlPoint[];
  contours: ContourLine[];
  contourSettings: ContourSettings;
  onChangeContourSettings: (next: ContourSettings) => void;
  activeCRS: CRSDefinition;
  siteCalibration: LocalSiteCalibration;
  camera: CameraIntrinsics;
  rollingShutter: RollingShutterState;
  unitSystem: UnitSystem;
  gpuInfo: GPUInfo;
  completedSteps: StepCompletion;
  onUploadDroneFiles: (files: FileList) => void;
}

export const ExportAndBuildView: React.FC<ExportAndBuildViewProps> = ({
  terrain,
  images,
  gcps,
  contours,
  contourSettings,
  onChangeContourSettings,
  activeCRS,
  siteCalibration,
  camera,
  rollingShutter,
  unitSystem,
  gpuInfo,
  completedSteps,
  onUploadDroneFiles,
}) => {
  const [busyExport, setBusyExport] = useState<string | null>(null);
  const [lastExportMsg, setLastExportMsg] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const announce = (msg: string) => {
    setLastExportMsg(msg);
    window.setTimeout(() => setLastExportMsg(null), 5000);
  };

  const isFeet = unitSystem === 'us_ft';
  const unitLabel = isFeet ? 'ft' : 'm';
  const toUnit = (m: number) => (isFeet ? m * METERS_TO_US_FT : m);
  const fromUnit = (v: number) => (isFeet ? v / METERS_TO_US_FT : v);

  const disabledPointCount = terrain.pointDisabledMask
    ? terrain.pointDisabledMask.reduce((acc, v) => acc + (v === 1 ? 1 : 0), 0)
    : 0;
  const activePointCount = Math.max(0, terrain.pointCloudCount - disabledPointCount);

  const handleExportLAS = () => {
    setBusyExport('las');
    window.setTimeout(() => {
      try {
        const blob = exportPointCloudToLAS(terrain, activeCRS, siteCalibration, false);
        const filename = `terramesh_pointcloud_${activeCRS.epsg.replace(':', '_')}.las`;
        triggerFileDownload(blob, filename);
        announce(
          `Exported ${activePointCount.toLocaleString()} active RGB classified points${
            disabledPointCount > 0 ? ` (${disabledPointCount.toLocaleString()} disabled excluded)` : ''
          } to ${filename} (${(blob.size / 1024 / 1024).toFixed(2)} MB).`
        );
      } finally {
        setBusyExport(null);
      }
    }, 30);
  };

  const handleExportSLPK = async () => {
    setBusyExport('slpk');
    try {
      const blob = await exportMeshToSLPK(terrain, activeCRS);
      const filename = `terramesh_3d_mesh.slpk`;
      triggerFileDownload(blob, filename);
      announce(
        `Exported ESRI I3S 1.7 Scene Layer Package ${filename} (${(blob.size / 1024 / 1024).toFixed(
          2
        )} MB).`
      );
    } finally {
      setBusyExport(null);
    }
  };

  const handleExportDXF = () => {
    setBusyExport('dxf');
    window.setTimeout(() => {
      try {
        const blob = exportContoursToDXF(
          contours,
          terrain,
          activeCRS,
          contourSettings.includeLabels,
          siteCalibration,
          unitSystem
        );
        const intervalDisp = Number(toUnit(contourSettings.intervalM).toFixed(2));
        const resDisp = Number(toUnit(contourSettings.resolutionM).toFixed(2));
        const filename = `terramesh_contours_${intervalDisp}${unitLabel}.dxf`;
        triggerFileDownload(blob, filename);
        announce(
          `Exported ${contours.length} 3D contour polylines (interval ${intervalDisp} ${unitLabel}, resolution ${resDisp} ${unitLabel}) to ${filename}.`
        );
      } finally {
        setBusyExport(null);
      }
    }, 30);
  };

  const handleExportGeoTIFF = () => {
    setBusyExport('geotiff');
    window.setTimeout(() => {
      try {
        const blob = exportOrthomosaicToGeoTIFF(
          terrain,
          activeCRS,
          'rgb',
          siteCalibration,
          images
        );
        const filename = `terramesh_orthomosaic_alpha_${activeCRS.epsg.replace(':', '_')}.tif`;
        triggerFileDownload(blob, filename);
        const dimsLabel =
          terrain.orthoWidth && terrain.orthoHeight
            ? `${terrain.orthoWidth}×${terrain.orthoHeight}px `
            : '';
        announce(
          `Exported ${dimsLabel}transparent RGBA GeoTIFF (${(blob.size / 1024 / 1024).toFixed(
            2
          )} MB) with embedded ${activeCRS.epsg} spatial reference tags.`
        );
      } finally {
        setBusyExport(null);
      }
    }, 30);
  };

  const handleExportJpgJgw = async () => {
    setBusyExport('jpg');
    try {
      const { jpgBlob, jgwText, width, height } = await exportOrthomosaicToJpgAndJgw(
        terrain,
        activeCRS,
        'rgb',
        siteCalibration,
        images
      );
      triggerFileDownload(jpgBlob, 'terramesh_orthomosaic.jpg');
      window.setTimeout(() => {
        triggerFileDownload(new Blob([jgwText], { type: 'text/plain' }), 'terramesh_orthomosaic.jgw');
      }, 280);
      announce(
        `Exported ${width}×${height}px orthomosaic JPG and matching JGW world file in ${activeCRS.epsg}.`
      );
    } finally {
      setBusyExport(null);
    }
  };

  const handleExportQualityReport = () => {
    const report = {
      project: terrain.name,
      processedAt: terrain.processedAt,
      completedSteps,
      gpuBackend: gpuInfo,
      coordinateSystem: activeCRS,
      localSiteCalibration: siteCalibration,
      cameraIntrinsics: camera,
      rollingShutterCompensation: rollingShutter,
      imagery: {
        totalImages: images.length,
        calibratedImages: images.filter((i) => i.calibrated).length,
        gsdCmPerPx: terrain.gsdCmPx,
      },
      groundControlPoints: gcps.map((g) => ({
        label: g.label,
        type: g.type,
        marks: g.marks.length,
        errorXm: g.errorXm,
        errorYm: g.errorYm,
        errorZm: g.errorZm,
      })),
    };
    triggerFileDownload(
      new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }),
      'terramesh_quality_report.json'
    );
    announce('Exported photogrammetry quality & bundle adjustment report (JSON).');
  };

  const intervalUnitVal = Number(toUnit(contourSettings.intervalM).toFixed(2));
  const resUnitVal = Number(toUnit(contourSettings.resolutionM).toFixed(2));
  const baseUnitVal = Number(toUnit(contourSettings.baseElevationM ?? 0).toFixed(2));
  const intervalPresets = isFeet ? [0.5, 1, 2, 5, 10] : [0.25, 0.5, 1, 2, 5];

  return (
    <div className="w-full h-full overflow-y-auto bg-[#0d1117] p-6">
      <div className="max-w-6xl mx-auto space-y-6">
        {lastExportMsg && (
          <div className="flex items-center gap-2.5 px-4 py-3 rounded-lg bg-teal-500/10 border border-teal-500/30 text-xs text-teal-200">
            <CheckCircle2 className="w-4 h-4 text-teal-400 shrink-0" />
            <span>{lastExportMsg}</span>
          </div>
        )}

        {/* Section 1: Orthomosaic Raster Exports (Transparent GeoTIFF + JPG/JGW) */}
        <div className="rounded-lg border border-white/10 bg-[#141a23] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <FileCode2 className="w-4 h-4 text-teal-400" />
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Step 3 — Orthomosaic &amp; Elevation Exports (GeoTIFF Alpha &amp; JPG + JGW)
                </h2>
                <p className="text-xs text-slate-400">
                  Export a georeferenced RGBA GeoTIFF that preserves full alpha transparency outside flight coverage, or JPEG with a matching JGW world file in {activeCRS.epsg}.
                </p>
              </div>
            </div>
            <span className="text-xs font-mono text-slate-400">
              {completedSteps.step3
                ? terrain.orthoWidth && terrain.orthoHeight
                  ? `Step 3 Ready · ${terrain.orthoWidth}×${terrain.orthoHeight} px`
                  : 'Step 3 Ready'
                : 'Requires Step 3'}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <button
              onClick={handleExportGeoTIFF}
              disabled={!completedSteps.step3 || busyExport !== null}
              className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-md bg-teal-600 hover:bg-teal-500 disabled:opacity-40 disabled:cursor-not-allowed text-white text-xs font-semibold transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              {busyExport === 'geotiff'
                ? 'Writing GeoTIFF...'
                : 'Export Transparent GeoTIFF (.tif)'}
            </button>

            <button
              onClick={handleExportJpgJgw}
              disabled={!completedSteps.step3 || busyExport !== null}
              className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 text-xs font-semibold transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              {busyExport === 'jpg'
                ? 'Writing JPG + JGW...'
                : 'Export JPG + Matching JGW'}
            </button>

            <button
              onClick={handleExportQualityReport}
              className="flex items-center justify-center gap-2 px-4 py-2.5 rounded-md bg-[#1f2937] hover:bg-[#2a384c] text-slate-100 text-xs font-medium transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              Quality Report (.json)
            </button>
          </div>
        </div>

        {/* Section 2: Contour Generator & AutoCAD DXF Export */}
        <div className="rounded-lg border border-white/10 bg-[#141a23] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <Mountain className="w-4 h-4 text-amber-400" />
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Step 3 — Contour Lines &amp; AutoCAD DXF Export ({isFeet ? 'US Survey Feet' : 'Meters'})
                </h2>
                <p className="text-xs text-slate-400">
                  Contours snap natively in {isFeet ? 'feet (ft)' : 'meters (m)'} matching your project units — updates live in rayCloud &amp; Orthomosaic
                </p>
              </div>
            </div>
            <button
              onClick={handleExportDXF}
              disabled={!completedSteps.step3 || busyExport !== null}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-[#1f2937] hover:bg-[#2a384c] disabled:opacity-40 disabled:cursor-not-allowed text-slate-100 text-xs font-semibold whitespace-nowrap transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              {busyExport === 'dxf' ? 'Generating DXF...' : `Export Contours (.dxf) — ${contours.length} lines`}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <span className="text-slate-400 mr-1">Quick Interval ({unitLabel}):</span>
            {intervalPresets.map((preset) => {
              const active = Math.abs(intervalUnitVal - preset) < 0.05;
              return (
                <button
                  key={preset}
                  type="button"
                  onClick={() =>
                    onChangeContourSettings({
                      ...contourSettings,
                      intervalM: fromUnit(preset),
                    })
                  }
                  className={`px-2.5 py-1 rounded border font-mono transition-colors ${
                    active
                      ? 'border-amber-500 bg-amber-500/20 text-amber-200 font-semibold'
                      : 'border-white/10 bg-[#0d1117] text-slate-300 hover:border-white/25'
                  }`}
                >
                  {preset} {unitLabel}
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-2 md:grid-cols-6 gap-3 text-xs font-mono tabular-nums">
            <div>
              <label className="block font-sans text-[11px] text-slate-400 mb-1">
                Interval ({unitLabel})
              </label>
              <input
                type="number"
                step={isFeet ? '0.5' : '0.25'}
                min={isFeet ? '0.25' : '0.1'}
                max={isFeet ? '100' : '30'}
                value={intervalUnitVal}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v) && v > 0) {
                    onChangeContourSettings({
                      ...contourSettings,
                      intervalM: fromUnit(Math.max(isFeet ? 0.25 : 0.1, v)),
                    });
                  }
                }}
                className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
              />
            </div>

            <div>
              <label className="block font-sans text-[11px] text-slate-400 mb-1">
                Resolution ({unitLabel})
              </label>
              <input
                type="number"
                step={isFeet ? '1' : '0.5'}
                min={isFeet ? '1' : '0.25'}
                max={isFeet ? '60' : '20'}
                value={resUnitVal}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v) && v > 0) {
                    onChangeContourSettings({
                      ...contourSettings,
                      resolutionM: fromUnit(Math.max(isFeet ? 0.5 : 0.25, v)),
                    });
                  }
                }}
                className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
              />
            </div>

            <div>
              <label className="block font-sans text-[11px] text-slate-400 mb-1">
                Contour Base ({unitLabel})
              </label>
              <input
                type="number"
                step={isFeet ? '1' : '0.5'}
                value={baseUnitVal}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  if (Number.isFinite(v)) {
                    onChangeContourSettings({
                      ...contourSettings,
                      baseElevationM: fromUnit(v),
                    });
                  }
                }}
                className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
              />
            </div>

            <div>
              <label className="block font-sans text-[11px] text-slate-400 mb-1">
                Major Index Every N
              </label>
              <input
                type="number"
                min="1"
                max="10"
                value={contourSettings.majorIndexEvery}
                onChange={(e) =>
                  onChangeContourSettings({
                    ...contourSettings,
                    majorIndexEvery: Math.max(1, parseInt(e.target.value, 10) || 5),
                  })
                }
                className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
              />
            </div>

            <div>
              <label className="block font-sans text-[11px] text-slate-400 mb-1">
                Smoothing Passes
              </label>
              <input
                type="number"
                min="0"
                max="3"
                value={contourSettings.smoothingPasses}
                onChange={(e) =>
                  onChangeContourSettings({
                    ...contourSettings,
                    smoothingPasses: Math.max(0, Math.min(3, parseInt(e.target.value, 10) || 0)),
                  })
                }
                className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
              />
            </div>

            <div className="flex items-end pb-1.5">
              <label className="inline-flex items-center gap-2 font-sans text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={contourSettings.includeLabels}
                  onChange={(e) =>
                    onChangeContourSettings({
                      ...contourSettings,
                      includeLabels: e.target.checked,
                    })
                  }
                  className="accent-amber-500"
                />
                DXF Labels ({unitLabel})
              </label>
            </div>
          </div>
        </div>

        {/* Section 3: Step 2 Deliverables — SLPK 3D Mesh & LAS Point Cloud */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="rounded-lg border border-white/10 bg-[#141a23] p-5 flex flex-col justify-between gap-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="inline-flex items-center gap-1.5 text-teal-400">
                  <Box className="w-4 h-4" />
                  ESRI I3S 1.7 (.slpk)
                </span>
                <span className="text-slate-400">
                  {completedSteps.step2 ? 'Step 2 Ready' : 'Requires Step 2'}
                </span>
              </div>
              <h3 className="text-sm font-semibold text-slate-100">3D Textured Mesh Package</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Uncompressed STORE-mode Scene Layer Package containing binary triangle geometry, surface normals, UV0 coordinates, and embedded aerial orthotexture for ArcGIS Pro.
              </p>
            </div>
            <button
              onClick={handleExportSLPK}
              disabled={!completedSteps.step2 || busyExport !== null}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-[#1f2937] hover:bg-[#2a374a] disabled:opacity-40 disabled:cursor-not-allowed text-slate-100 text-xs font-semibold transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              {busyExport === 'slpk' ? 'Packaging SLPK...' : 'Export 3D Mesh (.slpk)'}
            </button>
          </div>

          <div className="rounded-lg border border-white/10 bg-[#141a23] p-5 flex flex-col justify-between gap-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="inline-flex items-center gap-1.5 text-amber-400">
                  <Layers className="w-4 h-4" />
                  ASPRS LAS 1.2 (.las)
                </span>
                <span className="text-slate-400">
                  {completedSteps.step2 ? 'Step 2 Ready' : 'Requires Step 2'}
                </span>
              </div>
              <h3 className="text-sm font-semibold text-slate-100">Dense Classified Point Cloud</h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Binary Point Data Record Format 2 with {activePointCount.toLocaleString()} active georeferenced points
                {disabledPointCount > 0 ? ` (${disabledPointCount.toLocaleString()} disabled excluded)` : ''} in {activeCRS.epsg}, 16-bit RGB channels, intensity, ASPRS ground/stockpile classes, and CRS VLR.
              </p>
            </div>
            <button
              onClick={handleExportLAS}
              disabled={!completedSteps.step2 || busyExport !== null}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-[#1f2937] hover:bg-[#2a374a] disabled:opacity-40 disabled:cursor-not-allowed text-slate-100 text-xs font-semibold transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              {busyExport === 'las' ? 'Writing LAS...' : 'Export Point Cloud (.las)'}
            </button>
          </div>
        </div>

        {/* Section 4: Add Additional Imagery & Windows EXE Build Info */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-lg border border-white/10 bg-[#141a23] p-5 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <ImagePlus className="w-4 h-4 text-amber-400" />
                <h3 className="text-sm font-semibold text-slate-100">Project Drone Imagery</h3>
              </div>
              <span className="text-xs font-mono text-slate-400 tabular-nums">
                {images.length} images
              </span>
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png"
              multiple
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  onUploadDroneFiles(e.target.files);
                  announce(`Added ${e.target.files.length} drone images with EXIF GPS metadata.`);
                  e.target.value = '';
                }
              }}
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              className="w-full py-4 border border-dashed border-white/20 hover:border-amber-500/60 rounded-lg bg-[#0d1117] text-xs text-slate-300 hover:text-white transition-colors"
            >
              Add More Drone JPEGs / PNGs to Project
            </button>
            <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
              <Cpu className="w-3.5 h-3.5 text-teal-400 shrink-0" />
              <span className="truncate">
                GPU Compute: {gpuInfo.backend} · {gpuInfo.rendererName}
              </span>
            </div>
          </div>

          <div className="rounded-lg border border-white/10 bg-[#141a23] p-5 space-y-3">
            <div className="flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-teal-400" />
              <h3 className="text-sm font-semibold text-slate-100">
                Windows Desktop EXE &amp; GitHub Actions
              </h3>
            </div>
            <div className="p-3 rounded bg-[#0d1117] border border-white/8 font-mono text-[11px] text-slate-300 space-y-1">
              <div className="flex items-center gap-1.5 text-teal-400">
                <Terminal className="w-3.5 h-3.5" />
                <span>.github/workflows/build-windows.yml</span>
              </div>
              <div>Sync to GitHub to automatically compile TerraMesh Windows x64 NSIS &amp; Portable .exe.</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
