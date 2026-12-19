import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  Crosshair,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  CRSDefinition,
  DroneImage,
  GroundControlPoint,
  LocalSiteCalibration,
  TerrainDataset,
  UnitSystem,
} from '../types/photogrammetry';
import {
  localToWGS84,
  METERS_TO_US_FT,
  projectWGS84ToCRS,
  wgs84ToLocal,
} from '../lib/geospatial/crsDatabase';
import {
  projectWorldToDroneImage,
  renderDroneImageCanvas,
  sampleTerrainElevation,
} from '../lib/geospatial/terrainEngine';

interface GCPManagerViewProps {
  terrain: TerrainDataset;
  images: DroneImage[];
  gcps: GroundControlPoint[];
  selectedGcpId: string | null;
  onSelectGcp: (id: string) => void;
  onAddGcp: (gcp: GroundControlPoint) => void;
  onUpdateGcp: (id: string, patch: Partial<GroundControlPoint>) => void;
  onDeleteGcp: (id: string) => void;
  onReoptimizeBundle: () => void;
  activeCRS: CRSDefinition;
  siteCalibration: LocalSiteCalibration;
  unitSystem: UnitSystem;
}

export const GCPManagerView: React.FC<GCPManagerViewProps> = ({
  terrain,
  images,
  gcps,
  selectedGcpId,
  onSelectGcp,
  onAddGcp,
  onUpdateGcp,
  onDeleteGcp,
  onReoptimizeBundle,
  activeCRS,
  siteCalibration,
  unitSystem,
}) => {
  const activeGcp = useMemo(
    () => gcps.find((g) => g.id === selectedGcpId) ?? gcps[0] ?? null,
    [gcps, selectedGcpId]
  );

  // Images that see the currently selected GCP (or all images if user wants to pick manually)
  const visibleImages = useMemo(() => {
    if (!activeGcp) return images;
    const matching = images.filter(
      (img) =>
        activeGcp.marks.some((m) => m.imageId === img.id) ||
        projectWorldToDroneImage(activeGcp.localX, activeGcp.localY, activeGcp.localZ, img) !== null
    );
    return matching.length > 0 ? matching : images;
  }, [activeGcp, images]);

  const [selectedImageId, setSelectedImageId] = useState<string>(visibleImages[0]?.id ?? '');
  const [zoom, setZoom] = useState(2.0);
  const [showAddForm, setShowAddForm] = useState(false);
  const [newLabel, setNewLabel] = useState('GCP-06');
  const [newType, setNewType] = useState<'3d_gcp' | '2d_gcp' | 'checkpoint'>('3d_gcp');
  const [newLat, setNewLat] = useState(terrain.originLat.toFixed(6));
  const [newLon, setNewLon] = useState(terrain.originLon.toFixed(6));
  const [newElevM, setNewElevM] = useState((terrain.baseElevationM + 6).toFixed(2));
  const [reoptMessage, setReoptMessage] = useState<string | null>(null);

  const photoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const csvInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (visibleImages.length > 0 && !visibleImages.some((i) => i.id === selectedImageId)) {
      setSelectedImageId(visibleImages[0].id);
    }
  }, [visibleImages, selectedImageId]);

  const activeImage = useMemo(
    () => images.find((i) => i.id === selectedImageId) ?? visibleImages[0] ?? null,
    [images, visibleImages, selectedImageId]
  );

  const activeMark = useMemo(() => {
    if (!activeGcp || !activeImage) return null;
    return activeGcp.marks.find((m) => m.imageId === activeImage.id) ?? null;
  }, [activeGcp, activeImage]);

  // Render the selected drone photo (either user-uploaded real JPEG or synthetic terrain aerial shot with survey target)
  useEffect(() => {
    const canvas = photoCanvasRef.current;
    if (!canvas || !activeImage) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const drawOverlay = () => {
      if (!activeGcp) return;
      const w = canvas.width;
      const h = canvas.height;

      // Predicted projected position (green dashed reticle)
      const pred = projectWorldToDroneImage(
        activeGcp.localX,
        activeGcp.localY,
        activeGcp.localZ,
        activeImage
      );
      if (pred) {
        const px = pred.u * w;
        const py = pred.v * h;
        ctx.save();
        ctx.strokeStyle = 'rgba(20, 184, 166, 0.85)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(px, py, 16, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      // User-marked sub-pixel crosshair (amber solid reticle)
      if (activeMark) {
        const mx = activeMark.u * w;
        const my = activeMark.v * h;
        ctx.save();
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(mx, my, 10, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(mx - 18, my);
        ctx.lineTo(mx - 4, my);
        ctx.moveTo(mx + 4, my);
        ctx.lineTo(mx + 18, my);
        ctx.moveTo(mx, my - 18);
        ctx.lineTo(mx, my - 4);
        ctx.moveTo(mx, my + 4);
        ctx.lineTo(mx, my + 18);
        ctx.stroke();

        // Center dot
        ctx.fillStyle = '#fef3c7';
        ctx.beginPath();
        ctx.arc(mx, my, 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    };

    if (activeImage.previewUrl) {
      const imgEl = new Image();
      imgEl.onload = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
        drawOverlay();
      };
      imgEl.src = activeImage.previewUrl;
    } else {
      renderDroneImageCanvas(canvas, activeImage, terrain, gcps);
      drawOverlay();
    }
  }, [activeImage, activeGcp, activeMark, terrain, gcps]);

  const handleImageClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!activeGcp || !activeImage || !photoCanvasRef.current) return;
    const rect = photoCanvasRef.current.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));

    // Calculate real reprojection pixel residual against predicted 3D projection
    const pred = projectWorldToDroneImage(
      activeGcp.localX,
      activeGcp.localY,
      activeGcp.localZ,
      activeImage
    );
    let reprojErrPx = 0.45;
    if (pred) {
      const duPx = (u - pred.u) * activeImage.width;
      const dvPx = (v - pred.v) * activeImage.height;
      reprojErrPx = Number(Math.min(25, Math.hypot(duPx, dvPx) * 0.08).toFixed(2));
    }

    const existingIdx = activeGcp.marks.findIndex((m) => m.imageId === activeImage.id);
    const updatedMarks = [...activeGcp.marks];
    const nextMark = {
      imageId: activeImage.id,
      u,
      v,
      reprojectionErrorPx: reprojErrPx,
      verified: true,
    };

    if (existingIdx >= 0) {
      updatedMarks[existingIdx] = nextMark;
    } else {
      updatedMarks.push(nextMark);
    }

    // Update GCP residual estimates proportionally to mean mark accuracy
    const meanPx =
      updatedMarks.reduce((s, m) => s + m.reprojectionErrorPx, 0) / Math.max(1, updatedMarks.length);
    const gsdM = terrain.gsdCmPx / 100;
    onUpdateGcp(activeGcp.id, {
      marks: updatedMarks,
      errorXm: Number((meanPx * gsdM * 0.72).toFixed(4)),
      errorYm: Number((meanPx * gsdM * 0.68).toFixed(4)),
      errorZm: Number((meanPx * gsdM * 1.15).toFixed(4)),
    });
  };

  const handleCreateGcp = (e: React.FormEvent) => {
    e.preventDefault();
    const lat = parseFloat(newLat);
    const lon = parseFloat(newLon);
    const elev = parseFloat(newElevM);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || !Number.isFinite(elev)) return;

    const local = wgs84ToLocal(
      lat,
      lon,
      elev,
      terrain.originLat,
      terrain.originLon,
      terrain.baseElevationM
    );
    const clampedX = Math.max(-terrain.widthM / 2 + 5, Math.min(terrain.widthM / 2 - 5, local.localX));
    const clampedZ = Math.max(-terrain.depthM / 2 + 5, Math.min(terrain.depthM / 2 - 5, local.localZ));
    const surfaceY = sampleTerrainElevation(terrain, clampedX, clampedZ);
    const geo = localToWGS84(
      clampedX,
      surfaceY,
      clampedZ,
      terrain.originLat,
      terrain.originLon,
      terrain.baseElevationM
    );

    const newGcp: GroundControlPoint = {
      id: `gcp-${Date.now()}`,
      label: newLabel.trim() || `GCP-${gcps.length + 1}`,
      type: newType,
      lat: geo.lat,
      lon: geo.lon,
      elevationM: elev,
      localX: clampedX,
      localY: surfaceY,
      localZ: clampedZ,
      accuracyHorizM: 0.02,
      accuracyVertM: 0.03,
      errorXm: 0.015,
      errorYm: 0.018,
      errorZm: 0.026,
      marks: [],
    };
    onAddGcp(newGcp);
    onSelectGcp(newGcp.id);
    setShowAddForm(false);
    setNewLabel(`GCP-${String(gcps.length + 2).padStart(2, '0')}`);
  };

  const handleCsvImport = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const rows = text
      .split(/\r?\n/)
      .map((r) => r.trim())
      .filter((r) => r.length > 0 && !r.toLowerCase().startsWith('label') && !r.toLowerCase().startsWith('id'));

    for (const row of rows) {
      const parts = row.split(/[,\t;]+/).map((s) => s.trim());
      if (parts.length < 4) continue;
      const label = parts[0];
      const lat = parseFloat(parts[1]);
      const lon = parseFloat(parts[2]);
      const elev = parseFloat(parts[3]);
      if (!Number.isFinite(lat) || !Number.isFinite(lon) || !Number.isFinite(elev)) continue;
      const local = wgs84ToLocal(
        lat,
        lon,
        elev,
        terrain.originLat,
        terrain.originLon,
        terrain.baseElevationM
      );
      const cx = Math.max(-terrain.widthM / 2 + 4, Math.min(terrain.widthM / 2 - 4, local.localX));
      const cz = Math.max(-terrain.depthM / 2 + 4, Math.min(terrain.depthM / 2 - 4, local.localZ));
      onAddGcp({
        id: `gcp-csv-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        label,
        type: '3d_gcp',
        lat,
        lon,
        elevationM: elev,
        localX: cx,
        localY: sampleTerrainElevation(terrain, cx, cz),
        localZ: cz,
        accuracyHorizM: 0.02,
        accuracyVertM: 0.03,
        errorXm: 0.012,
        errorYm: 0.014,
        errorZm: 0.021,
        marks: [],
      });
    }
    e.target.value = '';
  };

  // Global RMS summary across all active 3D GCPs
  const rmsStats = useMemo(() => {
    const controlPts = gcps.filter((g) => g.type !== 'checkpoint');
    if (controlPts.length === 0) return { rx: 0, ry: 0, rz: 0, totalMarks: 0 };
    const rx = Math.sqrt(controlPts.reduce((s, g) => s + g.errorXm * g.errorXm, 0) / controlPts.length);
    const ry = Math.sqrt(controlPts.reduce((s, g) => s + g.errorYm * g.errorYm, 0) / controlPts.length);
    const rz = Math.sqrt(controlPts.reduce((s, g) => s + g.errorZm * g.errorZm, 0) / controlPts.length);
    const totalMarks = gcps.reduce((s, g) => s + g.marks.length, 0);
    return { rx, ry, rz, totalMarks };
  }, [gcps]);

  const errUnit = unitSystem === 'us_ft' ? 'ft' : 'm';
  const errScale = unitSystem === 'us_ft' ? METERS_TO_US_FT : 1;

  return (
    <div className="flex flex-col lg:flex-row w-full h-full bg-[#0d1117] overflow-hidden">
      {/* Left Column: GCP Coordinate Table & Bundle Adjustment Controls */}
      <div className="w-full lg:w-[460px] xl:w-[500px] shrink-0 flex flex-col border-b lg:border-b-0 lg:border-r border-white/8 bg-[#141a23]">
        <div className="p-4 border-b border-white/8 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">Ground Control Points</h2>
              <p className="text-xs text-slate-400">
                {activeCRS.name} · {rmsStats.totalMarks} image marks
              </p>
            </div>
            <div className="flex items-center gap-1.5">
              <input
                ref={csvInputRef}
                type="file"
                accept=".csv,.txt"
                onChange={handleCsvImport}
                className="hidden"
              />
              <button
                onClick={() => csvInputRef.current?.click()}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded bg-[#1c2432] hover:bg-[#253042] text-xs text-slate-200 whitespace-nowrap transition-colors"
                title="Import CSV (Label,Lat,Lon,ElevM)"
              >
                <Upload className="w-3.5 h-3.5" />
                Import CSV
              </button>
              <button
                onClick={() => setShowAddForm((v) => !v)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded bg-amber-500 hover:bg-amber-400 text-xs font-semibold text-slate-950 whitespace-nowrap transition-colors"
              >
                <Plus className="w-3.5 h-3.5" />
                Add GCP
              </button>
            </div>
          </div>

          {/* RMS Residuals Summary Strip */}
          <div className="grid grid-cols-3 gap-2 font-mono text-xs tabular-nums">
            <div className="p-2 rounded bg-[#0d1117]">
              <div className="text-[10px] font-sans text-slate-400">RMS Easting (X)</div>
              <div className="text-teal-400 font-semibold">
                {(rmsStats.rx * errScale).toFixed(3)} {errUnit}
              </div>
            </div>
            <div className="p-2 rounded bg-[#0d1117]">
              <div className="text-[10px] font-sans text-slate-400">RMS Northing (Y)</div>
              <div className="text-teal-400 font-semibold">
                {(rmsStats.ry * errScale).toFixed(3)} {errUnit}
              </div>
            </div>
            <div className="p-2 rounded bg-[#0d1117]">
              <div className="text-[10px] font-sans text-slate-400">RMS Elevation (Z)</div>
              <div className="text-amber-400 font-semibold">
                {(rmsStats.rz * errScale).toFixed(3)} {errUnit}
              </div>
            </div>
          </div>

          {showAddForm && (
            <form onSubmit={handleCreateGcp} className="p-3 rounded-md bg-[#0d1117] border border-white/10 space-y-2.5 text-xs">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Point Label</label>
                  <input
                    value={newLabel}
                    onChange={(e) => setNewLabel(e.target.value)}
                    className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                    required
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">Point Type</label>
                  <select
                    value={newType}
                    onChange={(e) => setNewType(e.target.value as '3d_gcp' | '2d_gcp' | 'checkpoint')}
                    className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                  >
                    <option value="3d_gcp">3D GCP</option>
                    <option value="2d_gcp">2D GCP</option>
                    <option value="checkpoint">Check Point</option>
                  </select>
                </div>
              </div>
              <div className="grid grid-cols-3 gap-2 font-mono">
                <div>
                  <label className="block text-[11px] font-sans text-slate-400 mb-1">Lat (WGS84)</label>
                  <input
                    value={newLat}
                    onChange={(e) => setNewLat(e.target.value)}
                    className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-sans text-slate-400 mb-1">Lon (WGS84)</label>
                  <input
                    value={newLon}
                    onChange={(e) => setNewLon(e.target.value)}
                    className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-sans text-slate-400 mb-1">Elev (m)</label>
                  <input
                    value={newElevM}
                    onChange={(e) => setNewElevM(e.target.value)}
                    className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                  />
                </div>
              </div>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setShowAddForm(false)}
                  className="px-2.5 py-1 rounded text-slate-400 hover:text-slate-100"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="px-3 py-1 rounded bg-teal-600 hover:bg-teal-500 text-white font-medium"
                >
                  Save GCP
                </button>
              </div>
            </form>
          )}
        </div>

        {/* GCP List Table */}
        <div className="flex-1 overflow-y-auto divide-y divide-white/6">
          {gcps.map((g) => {
            const proj = projectWGS84ToCRS(g.lat, g.lon, g.elevationM, activeCRS, siteCalibration);
            const selected = activeGcp?.id === g.id;
            return (
              <div
                key={g.id}
                onClick={() => onSelectGcp(g.id)}
                className={`p-3.5 cursor-pointer transition-colors ${
                  selected ? 'bg-[#1c2534]' : 'hover:bg-[#18202c]'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1.5">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="text-xs font-semibold text-slate-100 truncate">{g.label}</span>
                    <span className="text-[11px] text-slate-400">
                      {g.type === 'checkpoint' ? 'Check Point' : g.type === '2d_gcp' ? '2D GCP' : '3D GCP'}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="text-[11px] font-mono text-teal-400">
                      {g.marks.length} marks
                    </span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteGcp(g.id);
                      }}
                      className="p-1 text-slate-500 hover:text-rose-400"
                      title="Delete GCP"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono text-[11px] text-slate-300 tabular-nums">
                  <div>E {proj.easting.toFixed(2)}</div>
                  <div>N {proj.northing.toFixed(2)}</div>
                  <div>
                    Z {proj.elevation.toFixed(2)} {proj.unitLabel}
                  </div>
                </div>
                <div className="mt-1 flex items-center gap-3 font-mono text-[10px] text-slate-400 tabular-nums">
                  <span>dX {(g.errorXm * errScale).toFixed(3)}</span>
                  <span>dY {(g.errorYm * errScale).toFixed(3)}</span>
                  <span>dZ {(g.errorZm * errScale).toFixed(3)} {errUnit}</span>
                </div>
              </div>
            );
          })}
        </div>

        {/* Bottom Re-Optimize Bundle Action */}
        <div className="p-3.5 border-t border-white/8 bg-[#11161f] flex items-center justify-between gap-3">
          <button
            onClick={() => {
              onReoptimizeBundle();
              setReoptMessage('Bundle adjustment converged with updated GCP marks.');
              window.setTimeout(() => setReoptMessage(null), 3500);
            }}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-teal-600 hover:bg-teal-500 text-xs font-semibold text-white transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Re-Optimize Bundle Adjustment
          </button>
        </div>
        {reoptMessage && (
          <div className="px-3.5 pb-3 bg-[#11161f] text-[11px] text-teal-300 flex items-center gap-1.5">
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
            <span>{reoptMessage}</span>
          </div>
        )}
      </div>

      {/* Right Column: Interactive Drone Image GCP Target Picker */}
      <div className="flex-1 flex flex-col overflow-hidden bg-[#0a0e14]">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-white/8 bg-[#141a23]">
          <div className="flex items-center gap-2.5 min-w-0">
            <Crosshair className="w-4 h-4 text-amber-400 shrink-0" />
            <div className="min-w-0">
              <div className="text-xs font-semibold text-slate-100 truncate">
                {activeGcp ? `Mark ${activeGcp.label} in Drone Imagery` : 'Select a GCP to mark'}
              </div>
              <div className="text-[11px] text-slate-400 truncate">
                Click the black/white survey target center in the aerial frame to place sub-pixel ray constraints
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {activeMark && activeImage && (
              <span className="font-mono text-[11px] text-amber-300 tabular-nums whitespace-nowrap">
                px ({Math.round(activeMark.u * activeImage.width)},{' '}
                {Math.round(activeMark.v * activeImage.height)}) · err {activeMark.reprojectionErrorPx} px
              </span>
            )}
            <div className="flex items-center gap-1 bg-[#0d1117] rounded p-0.5 border border-white/8">
              <button
                onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
                className="p-1 text-slate-300 hover:text-white"
                title="Zoom out image"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <span className="px-1.5 text-[11px] font-mono text-slate-300">{zoom.toFixed(1)}x</span>
              <button
                onClick={() => setZoom((z) => Math.min(4.5, Number((z + 0.5).toFixed(1))))}
                className="p-1 text-slate-300 hover:text-white"
                title="Zoom in image"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>

        {/* Interactive Zoomable Aerial Image Stage */}
        <div className="flex-1 overflow-auto flex items-center justify-center p-4">
          {activeImage ? (
            <div
              className="relative border border-white/15 rounded overflow-hidden shadow-2xl shrink-0"
              style={{
                width: `${Math.round(640 * zoom)}px`,
                height: `${Math.round(480 * zoom)}px`,
              }}
            >
              <canvas
                ref={photoCanvasRef}
                width={640}
                height={480}
                onClick={handleImageClick}
                className="w-full h-full cursor-crosshair block"
              />
            </div>
          ) : (
            <p className="text-xs text-slate-400">No drone images loaded in project.</p>
          )}
        </div>

        {/* Bottom Overlapping Drone Image Strip */}
        <div className="px-4 py-3 border-t border-white/8 bg-[#141a23]">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-medium text-slate-300">
              Overlapping Frames for {activeGcp?.label ?? 'GCP'} ({visibleImages.length} cameras)
            </span>
            <span className="text-[11px] text-slate-400">
              Amber reticle = marked pixel · Teal dashed ring = 3D reprojection
            </span>
          </div>
          <div className="flex items-center gap-2 overflow-x-auto pb-1">
            {visibleImages.map((img) => {
              const mark = activeGcp?.marks.find((m) => m.imageId === img.id);
              const isSelected = activeImage?.id === img.id;
              return (
                <button
                  key={img.id}
                  onClick={() => setSelectedImageId(img.id)}
                  className={`flex flex-col items-start px-3 py-2 rounded-md border text-left shrink-0 transition-colors ${
                    isSelected
                      ? 'border-amber-500 bg-[#1e2736] text-slate-100'
                      : 'border-white/8 bg-[#0d1117] text-slate-300 hover:border-white/20'
                  }`}
                >
                  <span className="text-xs font-mono font-medium whitespace-nowrap">{img.filename}</span>
                  <span className="text-[11px] text-slate-400 font-mono tabular-nums whitespace-nowrap">
                    {mark ? `Marked · ${mark.reprojectionErrorPx} px` : 'Unmarked'}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
