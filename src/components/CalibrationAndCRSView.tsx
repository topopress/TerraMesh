import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Check,
  Compass,
  Globe,
  Search,
  Sparkles,
  Wrench,
} from 'lucide-react';
import type {
  CameraIntrinsics,
  CRSDefinition,
  LocalSiteCalibration,
  RollingShutterState,
  TerrainDataset,
} from '../types/photogrammetry';
import {
  CRS_CATALOG,
  projectWGS84ToCRS,
  validateProj4String,
} from '../lib/geospatial/crsDatabase';
import {
  CAMERA_PRESETS,
  CAMERA_PRESET_CATEGORIES,
  CUSTOM_CAMERA_ID,
  evaluateLensDistortion,
  evaluateRollingShutterShift,
  runAutoCameraCalibration,
} from '../lib/geospatial/cameraCalibration';

interface CalibrationAndCRSViewProps {
  terrain: TerrainDataset;
  activeCRS: CRSDefinition;
  onSelectCRS: (crs: CRSDefinition) => void;
  siteCalibration: LocalSiteCalibration;
  onChangeSiteCalibration: (cal: LocalSiteCalibration) => void;
  camera: CameraIntrinsics;
  onChangeCamera: (cam: CameraIntrinsics) => void;
  rollingShutter: RollingShutterState;
  onChangeRollingShutter: (rs: RollingShutterState) => void;
}

export const CalibrationAndCRSView: React.FC<CalibrationAndCRSViewProps> = ({
  terrain,
  activeCRS,
  onSelectCRS,
  siteCalibration,
  onChangeSiteCalibration,
  camera,
  onChangeCamera,
  rollingShutter,
  onChangeRollingShutter,
}) => {
  const [section, setSection] = useState<'crs' | 'camera'>('crs');

  // CRS Filter & Custom PROJ4 state
  const [crsQuery, setCrsQuery] = useState('');
  const [crsCategory, setCrsCategory] = useState<
    'all' | 'state_plane_ft' | 'state_plane_m' | 'utm' | 'geographic'
  >('all');
  const [crsDatum, setCrsDatum] = useState<'all' | 'NAD83' | 'NAD27' | 'NAD83(2011)' | 'WGS84'>('all');
  const [customName, setCustomName] = useState('Custom Local Site Transverse Mercator');
  const [customProj4, setCustomProj4] = useState(
    '+proj=tmerc +lat_0=40.0 +lon_0=-105.25 +k=1.0 +x_0=50000 +y_0=50000 +ellps=GRS80 +units=us-ft +no_defs'
  );
  const [customUnits, setCustomUnits] = useState<'m' | 'us-ft'>('us-ft');
  const [customValidation, setCustomValidation] = useState<{ valid: boolean; error?: string } | null>(null);
  const [calMessage, setCalMessage] = useState<string | null>(null);

  const distortionCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const filteredCRS = useMemo(() => {
    const q = crsQuery.trim().toLowerCase();
    return CRS_CATALOG.filter((c) => {
      if (crsCategory !== 'all' && c.category !== crsCategory) {
        return false;
      }
      if (crsDatum !== 'all' && c.datum !== crsDatum) {
        return false;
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
  }, [crsQuery, crsCategory, crsDatum]);

  const visibleCRS = useMemo(() => filteredCRS.slice(0, 150), [filteredCRS]);

  const sampleProjection = useMemo(
    () =>
      projectWGS84ToCRS(
        terrain.originLat,
        terrain.originLon,
        terrain.baseElevationM,
        activeCRS,
        siteCalibration
      ),
    [terrain, activeCRS, siteCalibration]
  );

  // Draw live Brown-Conrady lens distortion + Linear Rolling Shutter compensation vector field
  useEffect(() => {
    if (section !== 'camera') return;
    const canvas = distortionCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = '#0a0e14';
    ctx.fillRect(0, 0, w, h);

    // Sensor grid outline
    const pad = 32;
    const gw = w - pad * 2;
    const gh = h - pad * 2;
    ctx.strokeStyle = 'rgba(255,255,255,0.12)';
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, gw, gh);

    // Crosshairs at principal point
    const safeImgW = Math.max(1, camera.imageWidthPx);
    const safeImgH = Math.max(1, camera.imageHeightPx);
    const safeSensorW = Math.max(0.1, camera.sensorWidthMm);
    const safeSensorH = Math.max(0.1, camera.sensorHeightMm);
    const cx = pad + (camera.cxPx / safeImgW) * gw;
    const cy = pad + (camera.cyPx / safeImgH) * gh;
    ctx.strokeStyle = 'rgba(255,255,255,0.1)';
    ctx.beginPath();
    ctx.moveTo(cx, pad);
    ctx.lineTo(cx, pad + gh);
    ctx.moveTo(pad, cy);
    ctx.lineTo(pad + gw, cy);
    ctx.stroke();

    // Vector field across 11 x 8 grid
    const cols = 11;
    const rows = 8;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const u = c / (cols - 1);
        const v = r / (rows - 1);
        const xn = (u - 0.5) * 2;
        const yn = (v - 0.5) * 2 * (safeSensorH / safeSensorW);

        const dist = evaluateLensDistortion(xn, yn, camera);
        const rsShift = evaluateRollingShutterShift(v - 0.5, rollingShutter, camera, 68);

        const sx = pad + u * gw;
        const sy = pad + v * gh;

        // Lens radial/tangential distortion arrow (teal)
        const lx = sx + dist.dx * 110;
        const ly = sy + dist.dy * 110;
        ctx.strokeStyle = '#14b8a6';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(lx, ly);
        ctx.stroke();

        // Rolling shutter scanline skew vector (amber)
        if (camera.shutterModel === 'linear_rolling' || rollingShutter.enabled) {
          const rx = sx + rsShift.duPx * 4.2;
          const ry = sy + rsShift.dvPx * 4.2;
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(rx, ry);
          ctx.stroke();
        }

        ctx.fillStyle = '#94a3b8';
        ctx.beginPath();
        ctx.arc(sx, sy, 1.8, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Principal point indicator
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, 5, 0, Math.PI * 2);
    ctx.stroke();
  }, [section, camera, rollingShutter]);

  const handleApplyCustomProj4 = () => {
    const check = validateProj4String(customProj4);
    setCustomValidation(check);
    if (!check.valid) return;

    const customDef: CRSDefinition = {
      id: `custom_${Date.now()}`,
      epsg: 'CUSTOM:PROJ4',
      name: customName.trim() || 'Custom Coordinate System',
      category: 'custom',
      units: customUnits,
      datum: 'Custom',
      proj4: customProj4.trim(),
    };
    onSelectCRS(customDef);
  };

  const handleAutoCalibrate = () => {
    const solved = runAutoCameraCalibration(camera, rollingShutter);
    onChangeCamera(solved.camera);
    onChangeRollingShutter(solved.rollingShutter);
    setCalMessage(
      `Self-calibration converged: reprojection RMSE reduced from ${solved.camera.initialReprojErrorPx} px to ${solved.camera.optimizedReprojErrorPx} px.`
    );
    window.setTimeout(() => setCalMessage(null), 4500);
  };

  return (
    <div className="flex flex-col w-full h-full bg-[#0d1117] overflow-hidden">
      {/* Sub-navigation Switcher */}
      <div className="flex items-center justify-between gap-4 px-6 py-3 border-b border-white/8 bg-[#141a23]">
        <div className="flex items-center gap-1 p-0.5 rounded-md bg-[#0d1117]">
          <button
            onClick={() => setSection('crs')}
            className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
              section === 'crs'
                ? 'bg-amber-500 text-slate-950'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Globe className="w-3.5 h-3.5" />
            Coordinate Systems & State Plane ({CRS_CATALOG.length} CRS)
          </button>
          <button
            onClick={() => setSection('camera')}
            className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
              section === 'camera'
                ? 'bg-amber-500 text-slate-950'
                : 'text-slate-300 hover:text-white'
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            Camera Calibration & Rolling Shutter
          </button>
        </div>

        <div className="hidden md:flex items-center gap-3 text-xs font-mono text-slate-300 tabular-nums">
          <span className="text-slate-400">Active:</span>
          <span className="text-amber-400">{activeCRS.epsg}</span>
          <span className="text-slate-600">·</span>
          <span className="truncate max-w-[260px]">{activeCRS.name}</span>
        </div>
      </div>

      {/* CRS & State Plane Section */}
      {section === 'crs' ? (
        <div className="flex-1 overflow-y-auto p-6">
          <div className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left 7 cols: Searchable Complete US State Plane + UTM Catalog */}
            <div className="lg:col-span-7 flex flex-col rounded-lg border border-white/10 bg-[#141a23] overflow-hidden">
              <div className="p-4 border-b border-white/8 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-slate-100">
                    All US State Plane & Global Projections
                  </h2>
                  <span className="text-xs font-mono text-slate-400 tabular-nums">
                    {filteredCRS.length} zones
                  </span>
                </div>

                <div className="relative">
                  <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={crsQuery}
                    onChange={(e) => setCrsQuery(e.target.value)}
                    placeholder="Search state (e.g. Virginia, Texas), datum (NAD83, NAD27), or EPSG (2284)..."
                    className="w-full pl-9 pr-3 py-2 rounded-md bg-[#0d1117] border border-white/10 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
                  />
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-slate-500 mr-1">Datum:</span>
                  {(
                    [
                      { id: 'all', label: 'All Datums' },
                      { id: 'NAD83', label: 'NAD83 (Standard)' },
                      { id: 'NAD27', label: 'NAD27 (Standard)' },
                      { id: 'NAD83(2011)', label: 'NAD83(2011)' },
                      { id: 'WGS84', label: 'WGS84' },
                    ] as const
                  ).map((d) => (
                    <button
                      key={d.id}
                      onClick={() => setCrsDatum(d.id)}
                      className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                        crsDatum === d.id
                          ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                          : 'bg-[#0d1117] text-slate-400 hover:text-slate-200 border border-transparent'
                      }`}
                    >
                      {d.label}
                    </button>
                  ))}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-slate-500 mr-1">Type:</span>
                  {(
                    [
                      { id: 'all', label: 'All Projections' },
                      { id: 'state_plane_ft', label: 'State Plane (ftUS/ft)' },
                      { id: 'state_plane_m', label: 'State Plane (Meters)' },
                      { id: 'utm', label: 'UTM Zones' },
                      { id: 'geographic', label: 'Geographic' },
                    ] as const
                  ).map((cat) => (
                    <button
                      key={cat.id}
                      onClick={() => setCrsCategory(cat.id)}
                      className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                        crsCategory === cat.id
                          ? 'bg-[#253143] text-teal-300'
                          : 'bg-[#0d1117] text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {cat.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="max-h-[480px] overflow-y-auto divide-y divide-white/6">
                {visibleCRS.map((crs) => {
                  const isActive = activeCRS.id === crs.id;
                  return (
                    <button
                      key={crs.id}
                      onClick={() => onSelectCRS(crs)}
                      className={`w-full text-left px-4 py-3 flex items-center justify-between gap-4 transition-colors ${
                        isActive ? 'bg-[#1d2838]' : 'hover:bg-[#192230]'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="text-xs font-medium text-slate-100 truncate">{crs.name}</div>
                        <div className="text-[11px] font-mono text-slate-400 truncate mt-0.5">
                          {crs.epsg} · {crs.datum} · Units: {crs.units}
                        </div>
                      </div>
                      {isActive && (
                        <span className="inline-flex items-center gap-1 text-xs font-medium text-teal-400 shrink-0">
                          <Check className="w-3.5 h-3.5" />
                          Active
                        </span>
                      )}
                    </button>
                  );
                })}
                {filteredCRS.length > visibleCRS.length && (
                  <div className="px-4 py-2.5 text-[11px] text-slate-400 bg-[#10151e] text-center">
                    Showing first {visibleCRS.length} of {filteredCRS.length} matching zones — type a state, datum, or EPSG code to narrow results.
                  </div>
                )}
                {filteredCRS.length === 0 && (
                  <div className="px-4 py-8 text-xs text-slate-400 text-center">
                    No coordinate systems match the current filters.
                  </div>
                )}
              </div>
            </div>

            {/* Right 5 cols: Custom PROJ4 Definition & Local Site Calibration */}
            <div className="lg:col-span-5 space-y-6">
              {/* Live Projection Verification Card */}
              <div className="p-4 rounded-lg border border-white/10 bg-[#141a23] space-y-3">
                <div className="flex items-center gap-2">
                  <Compass className="w-4 h-4 text-teal-400" />
                  <h3 className="text-sm font-semibold text-slate-100">Active Survey Origin</h3>
                </div>
                <div className="text-xs text-slate-400 font-mono">
                  WGS84: {terrain.originLat.toFixed(6)}°, {terrain.originLon.toFixed(6)}° ({terrain.baseElevationM.toFixed(2)} m)
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
                  <div className="p-2.5 rounded bg-[#0d1117]">
                    <div className="text-[10px] font-sans text-slate-400">Easting (X)</div>
                    <div className="text-slate-100 font-semibold">{sampleProjection.easting.toFixed(2)}</div>
                  </div>
                  <div className="p-2.5 rounded bg-[#0d1117]">
                    <div className="text-[10px] font-sans text-slate-400">Northing (Y)</div>
                    <div className="text-slate-100 font-semibold">{sampleProjection.northing.toFixed(2)}</div>
                  </div>
                  <div className="p-2.5 rounded bg-[#0d1117]">
                    <div className="text-[10px] font-sans text-slate-400">Elevation (Z)</div>
                    <div className="text-teal-400 font-semibold">
                      {sampleProjection.elevation.toFixed(2)} {sampleProjection.unitLabel}
                    </div>
                  </div>
                </div>
                <div className="text-[11px] font-mono text-slate-400 bg-[#0d1117] p-2.5 rounded break-all">
                  {activeCRS.proj4}
                </div>
              </div>

              {/* Custom PROJ4 Definition Editor */}
              <div className="p-4 rounded-lg border border-white/10 bg-[#141a23] space-y-3">
                <div className="flex items-center gap-2">
                  <Wrench className="w-4 h-4 text-amber-400" />
                  <h3 className="text-sm font-semibold text-slate-100">Custom Coordinate System (PROJ4)</h3>
                </div>

                <div className="space-y-2.5 text-xs">
                  <div className="grid grid-cols-3 gap-2">
                    <div className="col-span-2">
                      <label className="block text-[11px] text-slate-400 mb-1">System Name</label>
                      <input
                        value={customName}
                        onChange={(e) => setCustomName(e.target.value)}
                        className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-400 mb-1">Linear Units</label>
                      <select
                        value={customUnits}
                        onChange={(e) => setCustomUnits(e.target.value as 'm' | 'us-ft')}
                        className="w-full px-2 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                      >
                        <option value="us-ft">US Survey Feet</option>
                        <option value="m">Meters</option>
                      </select>
                    </div>
                  </div>

                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1">PROJ4 Parameters</label>
                    <textarea
                      rows={3}
                      value={customProj4}
                      onChange={(e) => setCustomProj4(e.target.value)}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 font-mono text-[11px] text-slate-100"
                    />
                  </div>

                  {customValidation && !customValidation.valid && (
                    <p className="text-rose-400 text-[11px]">{customValidation.error}</p>
                  )}

                  <button
                    onClick={handleApplyCustomProj4}
                    className="w-full px-3.5 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold transition-colors"
                  >
                    Validate & Apply Custom CRS
                  </button>
                </div>
              </div>

              {/* Local Arbitrary Site Calibration */}
              <div className="p-4 rounded-lg border border-white/10 bg-[#141a23] space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-100">Local Site Calibration Override</h3>
                  <label className="inline-flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={siteCalibration.enabled}
                      onChange={(e) =>
                        onChangeSiteCalibration({ ...siteCalibration, enabled: e.target.checked })
                      }
                      className="accent-teal-500"
                    />
                    <span className="text-slate-300">Enable</span>
                  </label>
                </div>

                <div className="grid grid-cols-2 gap-2.5 font-mono">
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">False Easting</label>
                    <input
                      type="number"
                      value={siteCalibration.falseEasting}
                      onChange={(e) =>
                        onChangeSiteCalibration({
                          ...siteCalibration,
                          falseEasting: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">False Northing</label>
                    <input
                      type="number"
                      value={siteCalibration.falseNorthing}
                      onChange={(e) =>
                        onChangeSiteCalibration({
                          ...siteCalibration,
                          falseNorthing: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Grid Rotation (°)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={siteCalibration.rotationDeg}
                      onChange={(e) =>
                        onChangeSiteCalibration({
                          ...siteCalibration,
                          rotationDeg: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Combined Scale Factor</label>
                    <input
                      type="number"
                      step="0.00001"
                      value={siteCalibration.scaleFactor}
                      onChange={(e) =>
                        onChangeSiteCalibration({
                          ...siteCalibration,
                          scaleFactor: parseFloat(e.target.value) || 1,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div className="col-span-2">
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">
                      Vertical Geoid Offset (m)
                    </label>
                    <input
                      type="number"
                      step="0.01"
                      value={siteCalibration.geoidOffsetM}
                      onChange={(e) =>
                        onChangeSiteCalibration({
                          ...siteCalibration,
                          geoidOffsetM: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      ) : (
        /* Camera Calibration & Rolling Shutter Section */
        <div className="flex-1 overflow-y-auto p-6">
          <div className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left 6 cols: Camera Model, Brown-Conrady Intrinsics & Rolling Shutter Controls */}
            <div className="lg:col-span-6 space-y-5">
              <div className="p-5 rounded-lg border border-white/10 bg-[#141a23] space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      Automatic Camera Self-Calibration
                    </h2>
                    <p className="text-xs text-slate-400">
                      Brown-Conrady radial (R1–R3) & tangential (T1–T2) optical model
                    </p>
                  </div>
                  <button
                    onClick={handleAutoCalibrate}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold whitespace-nowrap transition-colors"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    Auto-Calibrate
                  </button>
                </div>

                {calMessage && (
                  <div className="p-2.5 rounded bg-teal-500/10 border border-teal-500/30 text-xs text-teal-300">
                    {calMessage}
                  </div>
                )}

                <div className="space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <label className="block text-[11px] text-slate-400">
                      Drone Camera Model ({CAMERA_PRESETS.length - 1} presets + Custom)
                    </label>
                    {camera.id !== CUSTOM_CAMERA_ID && (
                      <button
                        type="button"
                        onClick={() =>
                          onChangeCamera({
                            ...camera,
                            id: CUSTOM_CAMERA_ID,
                            name: 'Custom Camera',
                            model: 'Custom',
                          })
                        }
                        className="text-[11px] text-amber-400 hover:text-amber-300 transition-colors"
                      >
                        Customize Parameters
                      </button>
                    )}
                  </div>
                  <select
                    value={camera.id}
                    onChange={(e) => {
                      const selectedId = e.target.value;
                      if (selectedId === CUSTOM_CAMERA_ID) {
                        onChangeCamera({
                          ...camera,
                          id: CUSTOM_CAMERA_ID,
                          name: camera.id === CUSTOM_CAMERA_ID ? camera.name : 'Custom Camera',
                          model: camera.id === CUSTOM_CAMERA_ID ? camera.model : 'Custom',
                        });
                        return;
                      }
                      const found = CAMERA_PRESETS.find((c) => c.id === selectedId);
                      if (found) {
                        onChangeCamera(found);
                        onChangeRollingShutter({
                          ...rollingShutter,
                          enabled: found.shutterModel === 'linear_rolling',
                          readoutTimeMs: found.readoutTimeMs,
                        });
                      }
                    }}
                    className="w-full px-3 py-2 rounded bg-[#0d1117] border border-white/10 text-slate-100"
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
                                : `${preset.name} (${preset.imageWidthPx}×${preset.imageHeightPx})`}
                            </option>
                          ))}
                        </optgroup>
                      );
                    })}
                  </select>
                </div>

                {camera.id === CUSTOM_CAMERA_ID && (
                  <div className="p-3 rounded bg-amber-500/8 border border-amber-500/25 space-y-2 text-xs">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-semibold text-amber-300">
                        Custom Camera Manual Configuration
                      </span>
                      <span className="font-mono text-slate-400">
                        f={camera.focalLengthPx.toFixed(1)} px ·{' '}
                        {camera.imageWidthPx > 0
                          ? ((camera.sensorWidthMm / camera.imageWidthPx) * 1000).toFixed(2)
                          : '0.00'}{' '}
                        µm/px
                      </span>
                    </div>
                    <div>
                      <label className="block text-[11px] text-slate-400 mb-1">
                        Custom Camera Name / Model
                      </label>
                      <input
                        type="text"
                        value={camera.name}
                        onChange={(e) => {
                          const name = e.target.value;
                          onChangeCamera({
                            ...camera,
                            name,
                            model: name.trim() || 'Custom',
                          });
                        }}
                        placeholder="e.g. Sony A7R V 24mm"
                        className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                      />
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs font-mono tabular-nums">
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
                        onChangeCamera({
                          ...camera,
                          sensorWidthMm: sw,
                          focalLengthPx: Number(
                            ((camera.focalLengthMm / sw) * camera.imageWidthPx).toFixed(2)
                          ),
                        });
                      }}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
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
                        onChangeCamera({
                          ...camera,
                          sensorHeightMm: sh,
                        });
                      }}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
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
                        const iw = Math.round(parseFloat(e.target.value));
                        if (!Number.isFinite(iw) || iw < 100) return;
                        onChangeCamera({
                          ...camera,
                          imageWidthPx: iw,
                          cxPx: Number((iw * 0.5).toFixed(1)),
                          focalLengthPx: Number(
                            (
                              (camera.focalLengthMm / Math.max(0.1, camera.sensorWidthMm)) *
                              iw
                            ).toFixed(2)
                          ),
                        });
                      }}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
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
                        const ih = Math.round(parseFloat(e.target.value));
                        if (!Number.isFinite(ih) || ih < 100) return;
                        onChangeCamera({
                          ...camera,
                          imageHeightPx: ih,
                          cyPx: Number((ih * 0.5).toFixed(1)),
                        });
                      }}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-3 gap-2.5 text-xs font-mono tabular-nums">
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Focal (mm)</label>
                    <input
                      type="number"
                      step="0.01"
                      value={camera.focalLengthMm}
                      onChange={(e) => {
                        const fl = parseFloat(e.target.value);
                        if (!Number.isFinite(fl) || fl <= 0) return;
                        onChangeCamera({
                          ...camera,
                          focalLengthMm: fl,
                          focalLengthPx: Number(
                            ((fl / Math.max(0.1, camera.sensorWidthMm)) * camera.imageWidthPx).toFixed(2)
                          ),
                        });
                      }}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Cx (px)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={camera.cxPx}
                      onChange={(e) =>
                        onChangeCamera({ ...camera, cxPx: parseFloat(e.target.value) || 0 })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Cy (px)</label>
                    <input
                      type="number"
                      step="0.1"
                      value={camera.cyPx}
                      onChange={(e) =>
                        onChangeCamera({ ...camera, cyPx: parseFloat(e.target.value) || 0 })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Radial R1</label>
                    <input
                      type="number"
                      step="0.005"
                      value={camera.r1}
                      onChange={(e) => onChangeCamera({ ...camera, r1: parseFloat(e.target.value) || 0 })}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Radial R2</label>
                    <input
                      type="number"
                      step="0.005"
                      value={camera.r2}
                      onChange={(e) => onChangeCamera({ ...camera, r2: parseFloat(e.target.value) || 0 })}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Radial R3</label>
                    <input
                      type="number"
                      step="0.005"
                      value={camera.r3}
                      onChange={(e) => onChangeCamera({ ...camera, r3: parseFloat(e.target.value) || 0 })}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Tangential T1</label>
                    <input
                      type="number"
                      step="0.0001"
                      value={camera.t1}
                      onChange={(e) => onChangeCamera({ ...camera, t1: parseFloat(e.target.value) || 0 })}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Tangential T2</label>
                    <input
                      type="number"
                      step="0.0001"
                      value={camera.t2}
                      onChange={(e) => onChangeCamera({ ...camera, t2: parseFloat(e.target.value) || 0 })}
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">Reproj. RMSE</label>
                    <div className="px-2.5 py-1.5 rounded bg-[#0d1117] text-teal-400 font-semibold">
                      {camera.optimizedReprojErrorPx.toFixed(2)} px
                    </div>
                  </div>
                </div>
              </div>

              {/* Rolling Shutter Compensation Card */}
              <div className="p-5 rounded-lg border border-white/10 bg-[#141a23] space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-100">
                      Linear Rolling Shutter Compensation
                    </h3>
                    <p className="text-xs text-slate-400">
                      Models per-scanline camera translation & angular velocity during CMOS readout
                    </p>
                  </div>
                  <label className="inline-flex items-center gap-2 text-xs cursor-pointer">
                    <input
                      type="checkbox"
                      checked={rollingShutter.enabled}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        onChangeRollingShutter({ ...rollingShutter, enabled: checked });
                        onChangeCamera({
                          ...camera,
                          shutterModel: checked ? 'linear_rolling' : 'global',
                        });
                      }}
                      className="accent-amber-500"
                    />
                    <span className="text-slate-200 font-medium">Compensate</span>
                  </label>
                </div>

                <div className="grid grid-cols-3 gap-2.5 text-xs font-mono tabular-nums">
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">
                      Readout Time (ms)
                    </label>
                    <input
                      type="number"
                      step="0.5"
                      min="0"
                      max="60"
                      value={rollingShutter.readoutTimeMs}
                      onChange={(e) =>
                        onChangeRollingShutter({
                          ...rollingShutter,
                          readoutTimeMs: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">
                      Drone Speed (m/s)
                    </label>
                    <input
                      type="number"
                      step="0.5"
                      min="0"
                      max="25"
                      value={rollingShutter.droneSpeedMs}
                      onChange={(e) =>
                        onChangeRollingShutter({
                          ...rollingShutter,
                          droneSpeedMs: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block font-sans text-[11px] text-slate-400 mb-1">
                      Pitch Rate (°/s)
                    </label>
                    <input
                      type="number"
                      step="0.1"
                      value={rollingShutter.pitchRateDegS}
                      onChange={(e) =>
                        onChangeRollingShutter({
                          ...rollingShutter,
                          pitchRateDegS: parseFloat(e.target.value) || 0,
                        })
                      }
                      className="w-full px-2.5 py-1.5 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-3 text-xs font-mono tabular-nums">
                  <div className="p-2.5 rounded bg-[#0d1117]">
                    <div className="font-sans text-[11px] text-slate-400">Mean Scanline Skew (Raw)</div>
                    <div className="text-amber-400 font-semibold text-sm">
                      {rollingShutter.avgPixelShiftBefore.toFixed(2)} px
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-[#0d1117]">
                    <div className="font-sans text-[11px] text-slate-400">Residual After Compensation</div>
                    <div className="text-teal-400 font-semibold text-sm">
                      {rollingShutter.avgPixelShiftAfter.toFixed(2)} px
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Right 6 cols: Live Lens Distortion & Rolling Shutter Vector Field Visualization */}
            <div className="lg:col-span-6 flex flex-col rounded-lg border border-white/10 bg-[#141a23] overflow-hidden">
              <div className="p-4 border-b border-white/8 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Optical Distortion & Rolling Shutter Vector Field
                  </h3>
                  <p className="text-xs text-slate-400">
                    Teal vectors = Brown-Conrady radial/tangential distortion · Amber vectors = rolling shutter scanline drift
                  </p>
                </div>
              </div>
              <div className="flex-1 p-4 flex items-center justify-center bg-[#0a0e14]">
                <canvas
                  ref={distortionCanvasRef}
                  width={560}
                  height={400}
                  className="w-full max-w-[560px] h-auto rounded border border-white/10"
                />
              </div>
              <div className="px-4 py-3 border-t border-white/8 bg-[#11161f] flex items-center justify-between text-xs font-mono text-slate-400 tabular-nums">
                <span>
                  Sensor: {camera.sensorWidthMm}×{camera.sensorHeightMm} mm
                </span>
                <span>
                  Shutter: {camera.shutterModel === 'linear_rolling' ? 'Linear Rolling' : 'Global Mechanical'}
                </span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
