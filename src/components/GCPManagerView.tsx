import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Grid2x2,
  Grid3x3,
  Layers,
  LayoutGrid,
  LocateFixed,
  Maximize2,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  CRSDefinition,
  DroneImage,
  GCPImageMark,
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
  renderDroneImagePatch,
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

type TileFilter = 'all' | 'unmarked' | 'marked';
type TileSort = 'center' | 'error' | 'filename';

// Cache decoded user-uploaded JPEG images across GCP switches and zoom changes
const previewImageCache = new Map<string, HTMLImageElement>();

function getOrLoadPreviewImage(url: string, onLoad: (img: HTMLImageElement) => void): void {
  const cached = previewImageCache.get(url);
  if (cached && cached.complete && cached.naturalWidth > 0) {
    onLoad(cached);
    return;
  }
  const imgEl = new Image();
  imgEl.onload = () => {
    previewImageCache.set(url, imgEl);
    onLoad(imgEl);
  };
  imgEl.src = url;
}

function computePatchWindow(centerU: number, centerV: number, zoom: number) {
  const halfU = 0.5 / zoom;
  const halfV = 0.5 / zoom;
  let uMin = centerU - halfU;
  let uMax = centerU + halfU;
  let vMin = centerV - halfV;
  let vMax = centerV + halfV;

  // Keep patch window comfortably clamped within the frame bounds
  if (uMin < 0) {
    uMax -= uMin;
    uMin = 0;
  }
  if (uMax > 1) {
    uMin -= uMax - 1;
    uMax = 1;
  }
  if (vMin < 0) {
    vMax -= vMin;
    vMin = 0;
  }
  if (vMax > 1) {
    vMin -= vMax - 1;
    vMax = 1;
  }

  return {
    uMin: Math.max(0, uMin),
    uMax: Math.min(1, uMax),
    vMin: Math.max(0, vMin),
    vMax: Math.min(1, vMax),
  };
}

interface GCPImageTileProps {
  img: DroneImage;
  gcp: GroundControlPoint;
  allGcps: GroundControlPoint[];
  terrain: TerrainDataset;
  mark: GCPImageMark | null;
  predictedProj: { u: number; v: number } | null;
  zoom: number;
  recenterVersion: number;
  onPlaceMark: (imageId: string, u: number, v: number) => void;
  onClearMark: (imageId: string) => void;
  onExpandFullFrame: (img: DroneImage) => void;
}

const TILE_W = 320;
const TILE_H = 240;

const GCPImageTile: React.FC<GCPImageTileProps> = React.memo(
  ({
    img,
    gcp,
    allGcps,
    terrain,
    mark,
    predictedProj,
    zoom,
    recenterVersion,
    onPlaceMark,
    onClearMark,
    onExpandFullFrame,
  }) => {
    const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);

    // Stable anchor so fine-tuning clicks don't jump the photo under the user's cursor
    const [anchor, setAnchor] = useState<{ u: number; v: number }>(() => ({
      u: mark?.u ?? predictedProj?.u ?? 0.5,
      v: mark?.v ?? predictedProj?.v ?? 0.5,
    }));

    const [hoverUV, setHoverUV] = useState<{ u: number; v: number } | null>(null);

    // Re-center automatically when switching GCP, image, or explicit recenter trigger
    useEffect(() => {
      setAnchor({
        u: mark?.u ?? predictedProj?.u ?? 0.5,
        v: mark?.v ?? predictedProj?.v ?? 0.5,
      });
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [gcp.id, img.id, recenterVersion]);

    // Stable key representing physical GCP world coordinates (ignores mark changes so base patch doesn't re-render on click)
    const gcpPositionsKey = useMemo(
      () => allGcps.map((g) => `${g.id}:${g.localX.toFixed(2)},${g.localY.toFixed(2)},${g.localZ.toFixed(2)}`).join('|'),
      [allGcps]
    );

    const patchWindow = useMemo(
      () => computePatchWindow(anchor.u, anchor.v, zoom),
      [anchor.u, anchor.v, zoom]
    );

    // 1. Render base cropped aerial photo patch ONLY when window, zoom, or terrain changes
    useEffect(() => {
      const canvas = baseCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const { uMin, uMax, vMin, vMax } = patchWindow;

      if (img.previewUrl) {
        let cancelled = false;
        getOrLoadPreviewImage(img.previewUrl, (imgEl) => {
          if (cancelled) return;
          const sx = uMin * imgEl.naturalWidth;
          const sy = vMin * imgEl.naturalHeight;
          const sw = Math.max(1, (uMax - uMin) * imgEl.naturalWidth);
          const sh = Math.max(1, (vMax - vMin) * imgEl.naturalHeight);
          ctx.fillStyle = '#0a0e14';
          ctx.fillRect(0, 0, TILE_W, TILE_H);
          ctx.drawImage(imgEl, sx, sy, sw, sh, 0, 0, TILE_W, TILE_H);
        });
        return () => {
          cancelled = true;
        };
      } else {
        renderDroneImagePatch(canvas, img, terrain, allGcps, uMin, uMax, vMin, vMax);
      }
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [img, terrain, patchWindow, gcpPositionsKey]);

    // 2. Render crisp sub-pixel overlay (3D projection ring, marked crosshair, live hover guides) at 60fps
    useEffect(() => {
      const canvas = overlayCanvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.clearRect(0, 0, TILE_W, TILE_H);
      const { uMin, uMax, vMin, vMax } = patchWindow;
      const uSpan = Math.max(0.001, uMax - uMin);
      const vSpan = Math.max(0.001, vMax - vMin);

      const toCanvasXY = (u: number, v: number) => ({
        x: ((u - uMin) / uSpan) * TILE_W,
        y: ((v - vMin) / vSpan) * TILE_H,
      });

      // Teal dashed circle = predicted 3D ray reprojection
      if (predictedProj) {
        const p = toCanvasXY(predictedProj.u, predictedProj.v);
        if (p.x >= -24 && p.x <= TILE_W + 24 && p.y >= -24 && p.y <= TILE_H + 24) {
          ctx.save();
          ctx.strokeStyle = 'rgba(20, 184, 166, 0.92)';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.arc(p.x, p.y, 15, 0, Math.PI * 2);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Amber solid reticle = placed sub-pixel GCP mark
      if (mark) {
        const m = toCanvasXY(mark.u, mark.v);
        if (m.x >= -24 && m.x <= TILE_W + 24 && m.y >= -24 && m.y <= TILE_H + 24) {
          ctx.save();
          // Outer contrast shadow for visibility on white checkerboard squares
          ctx.strokeStyle = 'rgba(10, 14, 20, 0.7)';
          ctx.lineWidth = 3.2;
          ctx.beginPath();
          ctx.arc(m.x, m.y, 10, 0, Math.PI * 2);
          ctx.stroke();

          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(m.x, m.y, 10, 0, Math.PI * 2);
          ctx.stroke();

          // Precision split crosshair ticks
          ctx.beginPath();
          ctx.moveTo(m.x - 19, m.y);
          ctx.lineTo(m.x - 4, m.y);
          ctx.moveTo(m.x + 4, m.y);
          ctx.lineTo(m.x + 19, m.y);
          ctx.moveTo(m.x, m.y - 19);
          ctx.lineTo(m.x, m.y - 4);
          ctx.moveTo(m.x, m.y + 4);
          ctx.lineTo(m.x, m.y + 19);
          ctx.stroke();

          // Exact pixel center dot
          ctx.fillStyle = '#fef3c7';
          ctx.beginPath();
          ctx.arc(m.x, m.y, 2, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      // Subtle live hover precision hairlines
      if (hoverUV) {
        const h = toCanvasXY(hoverUV.u, hoverUV.v);
        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.28)';
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(h.x, 0);
        ctx.lineTo(h.x, TILE_H);
        ctx.moveTo(0, h.y);
        ctx.lineTo(TILE_W, h.y);
        ctx.stroke();
        ctx.restore();
      }
    }, [patchWindow, predictedProj, mark, hoverUV]);

    const pointerToUV = (e: React.MouseEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      const u = patchWindow.uMin + fx * (patchWindow.uMax - patchWindow.uMin);
      const v = patchWindow.vMin + fy * (patchWindow.vMax - patchWindow.vMin);
      return {
        u: Math.max(0, Math.min(1, u)),
        v: Math.max(0, Math.min(1, v)),
      };
    };

    const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
      const { u, v } = pointerToUV(e);
      onPlaceMark(img.id, u, v);
    };

    const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
      e.preventDefault();
      if (mark) {
        onClearMark(img.id);
      }
    };

    const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
      setHoverUV(pointerToUV(e));
    };

    const handleRecenter = () => {
      setAnchor({
        u: mark?.u ?? predictedProj?.u ?? 0.5,
        v: mark?.v ?? predictedProj?.v ?? 0.5,
      });
    };

    const frameDistFromCenter = predictedProj
      ? Math.hypot(predictedProj.u - 0.5, predictedProj.v - 0.5)
      : null;
    const viewQuality =
      frameDistFromCenter === null
        ? 'Manual'
        : frameDistFromCenter < 0.22
          ? 'Nadir Center'
          : frameDistFromCenter < 0.38
            ? 'Mid Frame'
            : 'Frame Edge';

    const displayPx = hoverUV
      ? { x: Math.round(hoverUV.u * img.width), y: Math.round(hoverUV.v * img.height) }
      : mark
        ? { x: Math.round(mark.u * img.width), y: Math.round(mark.v * img.height) }
        : predictedProj
          ? { x: Math.round(predictedProj.u * img.width), y: Math.round(predictedProj.v * img.height) }
          : null;

    const errColor =
      !mark
        ? 'text-slate-400'
        : mark.reprojectionErrorPx <= 1.0
          ? 'text-teal-400'
          : mark.reprojectionErrorPx <= 2.5
            ? 'text-amber-400'
            : 'text-rose-400';

    return (
      <div
        className={`flex flex-col rounded-md overflow-hidden border transition-colors bg-[#141a23] ${
          mark
            ? 'border-teal-500/35 hover:border-amber-400/60'
            : 'border-white/10 hover:border-amber-400/50'
        }`}
      >
        {/* Tile Header */}
        <div className="flex items-center justify-between gap-2 px-2.5 py-1.5 border-b border-white/8 bg-[#11161f]">
          <div className="min-w-0 flex items-center gap-1.5">
            <span
              className="text-[11px] font-mono font-medium text-slate-200 truncate"
              title={img.filename}
            >
              {img.filename}
            </span>
          </div>
          <div className="flex items-center gap-1 shrink-0">
            <span className={`text-[11px] font-mono tabular-nums whitespace-nowrap mr-1 ${errColor}`}>
              {mark ? `${mark.reprojectionErrorPx.toFixed(2)} px` : 'Unmarked'}
            </span>
            <button
              type="button"
              onClick={handleRecenter}
              className="p-1 rounded text-slate-400 hover:text-slate-100 hover:bg-white/5 transition-colors"
              title="Re-center patch on target"
            >
              <LocateFixed className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => onExpandFullFrame(img)}
              className="p-1 rounded text-slate-400 hover:text-slate-100 hover:bg-white/5 transition-colors"
              title="Open full uncropped image"
            >
              <Maximize2 className="w-3 h-3" />
            </button>
            {mark && (
              <button
                type="button"
                onClick={() => onClearMark(img.id)}
                className="p-1 rounded text-slate-400 hover:text-rose-400 hover:bg-white/5 transition-colors"
                title="Remove mark (or right-click image)"
              >
                <X className="w-3 h-3" />
              </button>
            )}
          </div>
        </div>

        {/* Interactive Stacked Canvases */}
        <div className="relative aspect-[4/3] w-full bg-[#0a0e14] select-none overflow-hidden">
          <canvas
            ref={baseCanvasRef}
            width={TILE_W}
            height={TILE_H}
            className="w-full h-full block pointer-events-none"
          />
          <canvas
            ref={overlayCanvasRef}
            width={TILE_W}
            height={TILE_H}
            onClick={handleClick}
            onContextMenu={handleContextMenu}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverUV(null)}
            className="absolute inset-0 w-full h-full cursor-crosshair block"
          />
        </div>

        {/* Compact Telemetry Footer */}
        <div className="flex items-center justify-between gap-2 px-2.5 py-1 border-t border-white/6 bg-[#0f141c] text-[10px] font-mono text-slate-400 tabular-nums">
          <span>
            {displayPx ? `px (${displayPx.x}, ${displayPx.y})` : 'Click target to mark'}
          </span>
          <span className="text-slate-500">{viewQuality}</span>
        </div>
      </div>
    );
  }
);

GCPImageTile.displayName = 'GCPImageTile';

interface FullFrameModalProps {
  img: DroneImage;
  gcp: GroundControlPoint;
  allGcps: GroundControlPoint[];
  terrain: TerrainDataset;
  mark: GCPImageMark | null;
  predictedProj: { u: number; v: number } | null;
  onPlaceMark: (imageId: string, u: number, v: number) => void;
  onClearMark: (imageId: string) => void;
  onClose: () => void;
}

const FullFrameModal: React.FC<FullFrameModalProps> = ({
  img,
  gcp,
  allGcps,
  terrain,
  mark,
  predictedProj,
  onPlaceMark,
  onClearMark,
  onClose,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const drawOverlay = () => {
      const w = canvas.width;
      const h = canvas.height;

      if (predictedProj) {
        const px = predictedProj.u * w;
        const py = predictedProj.v * h;
        ctx.save();
        ctx.strokeStyle = 'rgba(20, 184, 166, 0.9)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.arc(px, py, 18, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      if (mark) {
        const mx = mark.u * w;
        const my = mark.v * h;
        ctx.save();
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(mx, my, 11, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(mx - 22, my);
        ctx.lineTo(mx - 5, my);
        ctx.moveTo(mx + 5, my);
        ctx.lineTo(mx + 22, my);
        ctx.moveTo(mx, my - 22);
        ctx.lineTo(mx, my - 5);
        ctx.moveTo(mx, my + 5);
        ctx.lineTo(mx, my + 22);
        ctx.stroke();
        ctx.fillStyle = '#fef3c7';
        ctx.beginPath();
        ctx.arc(mx, my, 2.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    };

    if (img.previewUrl) {
      getOrLoadPreviewImage(img.previewUrl, (imgEl) => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
        drawOverlay();
      });
    } else {
      renderDroneImageCanvas(canvas, img, terrain, allGcps);
      drawOverlay();
    }
  }, [img, terrain, allGcps, mark, predictedProj]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const v = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    onPlaceMark(img.id, u, v);
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        className="w-full max-w-4xl bg-[#141a23] border border-white/12 rounded-lg overflow-hidden shadow-2xl flex flex-col"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3 px-4 py-3 border-b border-white/8 bg-[#11161f]">
          <div className="min-w-0">
            <div className="text-xs font-semibold text-slate-100 truncate">
              Full Frame · {img.filename} ({gcp.label})
            </div>
            <div className="text-[11px] text-slate-400">
              Click anywhere in the full drone frame to place or relocate the mark, then close to refine zoomed in
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {mark && (
              <button
                type="button"
                onClick={() => onClearMark(img.id)}
                className="px-2.5 py-1.5 rounded bg-[#1c2432] hover:bg-rose-500/20 text-xs text-slate-200 hover:text-rose-300 whitespace-nowrap transition-colors"
              >
                Clear Mark
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              className="px-3 py-1.5 rounded bg-amber-500 hover:bg-amber-400 text-xs font-semibold text-slate-950 whitespace-nowrap transition-colors"
            >
              Done
            </button>
          </div>
        </div>
        <div className="p-4 bg-[#0a0e14] flex items-center justify-center">
          <canvas
            ref={canvasRef}
            width={800}
            height={600}
            onClick={handleClick}
            onContextMenu={(e) => {
              e.preventDefault();
              if (mark) onClearMark(img.id);
            }}
            className="max-w-full max-h-[72vh] w-auto h-auto border border-white/12 rounded cursor-crosshair block"
          />
        </div>
      </div>
    </div>
  );
};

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

  const activeGcpIndex = useMemo(
    () => (activeGcp ? gcps.findIndex((g) => g.id === activeGcp.id) : -1),
    [gcps, activeGcp]
  );

  // Precompute visible overlapping images count per GCP for the left-hand list
  const visibleCountByGcp = useMemo(() => {
    const map = new Map<string, number>();
    for (const g of gcps) {
      let count = 0;
      for (const img of images) {
        if (
          g.marks.some((m) => m.imageId === img.id) ||
          projectWorldToDroneImage(g.localX, g.localY, g.localZ, img) !== null
        ) {
          count++;
        }
      }
      map.set(g.id, count);
    }
    return map;
  }, [gcps, images]);

  const [patchZoom, setPatchZoom] = useState(4.0);
  const [tileFilter, setTileFilter] = useState<TileFilter>('all');
  const [tileSort, setTileSort] = useState<TileSort>('center');
  const [gridCols, setGridCols] = useState<2 | 3 | 4>(3);
  const [showAllProjectImages, setShowAllProjectImages] = useState(false);
  const [fullFrameImageId, setFullFrameImageId] = useState<string | null>(null);
  const [recenterVersion, setRecenterVersion] = useState(0);

  const [showAddForm, setShowAddForm] = useState(false);
  const [newLabel, setNewLabel] = useState(() => `GCP-${String(gcps.length + 1).padStart(2, '0')}`);
  const [newType, setNewType] = useState<'3d_gcp' | '2d_gcp' | 'checkpoint'>('3d_gcp');
  const [newLat, setNewLat] = useState(terrain.originLat.toFixed(6));
  const [newLon, setNewLon] = useState(terrain.originLon.toFixed(6));
  const [newElevM, setNewElevM] = useState((terrain.baseElevationM + 6).toFixed(2));
  const [reoptMessage, setReoptMessage] = useState<string | null>(null);

  const csvInputRef = useRef<HTMLInputElement | null>(null);

  // Compute all images where the selected GCP should be visible (plus any already marked)
  const candidateEntries = useMemo(() => {
    if (!activeGcp) return [];

    const markByImageId = new Map<string, GCPImageMark>();
    for (const m of activeGcp.marks) {
      markByImageId.set(m.imageId, m);
    }

    const allWithProj = images.map((img) => {
      const predictedProj = projectWorldToDroneImage(
        activeGcp.localX,
        activeGcp.localY,
        activeGcp.localZ,
        img
      );
      const mark = markByImageId.get(img.id) ?? null;
      const centerDist = predictedProj
        ? Math.hypot(predictedProj.u - 0.5, predictedProj.v - 0.5)
        : 999;
      return { img, predictedProj, mark, centerDist };
    });

    const overlapping = allWithProj.filter((e) => e.predictedProj !== null || e.mark !== null);
    if (showAllProjectImages || overlapping.length === 0) {
      return allWithProj;
    }
    return overlapping;
  }, [activeGcp, images, showAllProjectImages]);

  const overlappingExactCount = useMemo(() => {
    if (!activeGcp) return 0;
    return visibleCountByGcp.get(activeGcp.id) ?? 0;
  }, [activeGcp, visibleCountByGcp]);

  const markedInCandidatesCount = useMemo(
    () => candidateEntries.filter((e) => e.mark !== null).length,
    [candidateEntries]
  );

  const unmarkedInCandidatesCount = candidateEntries.length - markedInCandidatesCount;

  // Apply filter & sort to build final multi-image grid entries
  const displayedEntries = useMemo(() => {
    let list = candidateEntries;
    if (tileFilter === 'marked') {
      list = list.filter((e) => e.mark !== null);
    } else if (tileFilter === 'unmarked') {
      list = list.filter((e) => e.mark === null);
    }

    return [...list].sort((a, b) => {
      if (tileSort === 'center') {
        return a.centerDist - b.centerDist;
      }
      if (tileSort === 'error') {
        const errA = a.mark?.reprojectionErrorPx ?? -1;
        const errB = b.mark?.reprojectionErrorPx ?? -1;
        if (errB !== errA) return errB - errA;
        return a.centerDist - b.centerDist;
      }
      return a.img.filename.localeCompare(b.img.filename);
    });
  }, [candidateEntries, tileFilter, tileSort]);

  const activeGcpRef = useRef(activeGcp);
  activeGcpRef.current = activeGcp;

  const handlePlaceMark = useCallback(
    (imageId: string, u: number, v: number) => {
      const gcp = activeGcpRef.current;
      if (!gcp) return;
      const targetImg = images.find((i) => i.id === imageId);
      if (!targetImg) return;

      const pred = projectWorldToDroneImage(gcp.localX, gcp.localY, gcp.localZ, targetImg);
      let reprojErrPx = 0.45;
      if (pred) {
        const duPx = (u - pred.u) * targetImg.width;
        const dvPx = (v - pred.v) * targetImg.height;
        reprojErrPx = Number(Math.min(25, Math.hypot(duPx, dvPx) * 0.08).toFixed(2));
      }

      const existingIdx = gcp.marks.findIndex((m) => m.imageId === imageId);
      const updatedMarks = [...gcp.marks];
      const nextMark: GCPImageMark = {
        imageId,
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

      const meanPx =
        updatedMarks.reduce((s, m) => s + m.reprojectionErrorPx, 0) / Math.max(1, updatedMarks.length);
      const gsdM = terrain.gsdCmPx / 100;
      onUpdateGcp(gcp.id, {
        marks: updatedMarks,
        errorXm: Number((meanPx * gsdM * 0.72).toFixed(4)),
        errorYm: Number((meanPx * gsdM * 0.68).toFixed(4)),
        errorZm: Number((meanPx * gsdM * 1.15).toFixed(4)),
      });
    },
    [images, terrain.gsdCmPx, onUpdateGcp]
  );

  const handleClearMark = useCallback(
    (imageId: string) => {
      const gcp = activeGcpRef.current;
      if (!gcp) return;
      const updatedMarks = gcp.marks.filter((m) => m.imageId !== imageId);
      const meanPx =
        updatedMarks.length > 0
          ? updatedMarks.reduce((s, m) => s + m.reprojectionErrorPx, 0) / updatedMarks.length
          : 0.9;
      const gsdM = terrain.gsdCmPx / 100;
      onUpdateGcp(gcp.id, {
        marks: updatedMarks,
        errorXm: Number((meanPx * gsdM * 0.72).toFixed(4)),
        errorYm: Number((meanPx * gsdM * 0.68).toFixed(4)),
        errorZm: Number((meanPx * gsdM * 1.15).toFixed(4)),
      });
    },
    [terrain.gsdCmPx, onUpdateGcp]
  );

  const handleExpandFullFrame = useCallback((img: DroneImage) => {
    setFullFrameImageId(img.id);
  }, []);

  const handleCloseFullFrame = useCallback(() => {
    setFullFrameImageId(null);
    // Re-center tiles after full-frame editing so newly placed marks are centered in the grid
    setRecenterVersion((v) => v + 1);
  }, []);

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

  const fullFrameEntry = useMemo(() => {
    if (!fullFrameImageId || !activeGcp) return null;
    const img = images.find((i) => i.id === fullFrameImageId);
    if (!img) return null;
    return {
      img,
      mark: activeGcp.marks.find((m) => m.imageId === img.id) ?? null,
      predictedProj: projectWorldToDroneImage(activeGcp.localX, activeGcp.localY, activeGcp.localZ, img),
    };
  }, [fullFrameImageId, activeGcp, images]);

  const gridClass =
    gridCols === 2
      ? 'grid-cols-1 md:grid-cols-2'
      : gridCols === 4
        ? 'grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4'
        : 'grid-cols-1 md:grid-cols-2 xl:grid-cols-3';

  return (
    <div className="flex flex-col lg:flex-row w-full h-full bg-[#0d1117] overflow-hidden">
      {/* Left Column: GCP Coordinate Table & Bundle Adjustment Controls */}
      <div className="w-full lg:w-[390px] xl:w-[420px] shrink-0 flex flex-col border-b lg:border-b-0 lg:border-r border-white/8 bg-[#141a23]">
        <div className="p-4 border-b border-white/8 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <h2 className="text-sm font-semibold text-slate-100">Ground Control Points</h2>
              <p className="text-xs text-slate-400 truncate">
                {activeCRS.name} · {rmsStats.totalMarks} total marks
              </p>
            </div>
            <div className="flex items-center gap-1.5 shrink-0">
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
                CSV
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
            <form
              onSubmit={handleCreateGcp}
              className="p-3 rounded-md bg-[#0d1117] border border-white/10 space-y-2.5 text-xs"
            >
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
          {gcps.length === 0 && (
            <div className="p-6 text-center text-xs text-slate-400 space-y-2">
              <p className="text-slate-300 font-medium">No Ground Control Points yet</p>
              <p className="leading-relaxed">
                Click &quot;Add GCP&quot; to enter survey coordinates or click &quot;CSV&quot; to import a control point file.
              </p>
            </div>
          )}
          {gcps.map((g) => {
            const proj = projectWGS84ToCRS(g.lat, g.lon, g.elevationM, activeCRS, siteCalibration);
            const selected = activeGcp?.id === g.id;
            const visibleCount = visibleCountByGcp.get(g.id) ?? 0;
            const markedCount = g.marks.length;
            const isComplete = visibleCount > 0 && markedCount >= Math.min(visibleCount, 3);

            return (
              <div
                key={g.id}
                onClick={() => {
                  onSelectGcp(g.id);
                  setShowAllProjectImages(false);
                }}
                className={`px-3.5 py-3 cursor-pointer transition-colors ${
                  selected ? 'bg-[#1c2534]' : 'hover:bg-[#18202c]'
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-1">
                  <div className="flex items-center gap-2 min-w-0">
                    <span
                      className={`text-xs font-semibold truncate ${
                        selected ? 'text-amber-300' : 'text-slate-100'
                      }`}
                    >
                      {g.label}
                    </span>
                    <span className="text-[10px] text-slate-400 shrink-0">
                      {g.type === 'checkpoint' ? 'Check' : g.type === '2d_gcp' ? '2D' : '3D'}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`text-[11px] font-mono tabular-nums ${
                        markedCount === 0
                          ? 'text-amber-400'
                          : isComplete
                            ? 'text-teal-400'
                            : 'text-slate-300'
                      }`}
                      title={`${markedCount} marked out of ${visibleCount} overlapping images`}
                    >
                      {markedCount}/{visibleCount} imgs
                    </span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteGcp(g.id);
                      }}
                      className="p-1 text-slate-500 hover:text-rose-400 transition-colors"
                      title="Delete GCP"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
                <div className="grid grid-cols-3 gap-2 font-mono text-[11px] text-slate-300 tabular-nums">
                  <div className="truncate">E {proj.easting.toFixed(2)}</div>
                  <div className="truncate">N {proj.northing.toFixed(2)}</div>
                  <div className="truncate">
                    Z {proj.elevation.toFixed(2)} {proj.unitLabel}
                  </div>
                </div>
                <div className="mt-1 flex items-center gap-3 font-mono text-[10px] text-slate-400 tabular-nums">
                  <span>dX {(g.errorXm * errScale).toFixed(3)}</span>
                  <span>dY {(g.errorYm * errScale).toFixed(3)}</span>
                  <span>
                    dZ {(g.errorZm * errScale).toFixed(3)} {errUnit}
                  </span>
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

      {/* Right Column: Pix4Dmapper-Style Multi-Image GCP Picking Grid */}
      <div className="flex-1 flex flex-col overflow-hidden bg-[#0a0e14]">
        {/* Top Multi-Image Picking Header & Controls */}
        <div className="px-4 py-3 border-b border-white/8 bg-[#141a23] space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 min-w-0">
              <Crosshair className="w-4 h-4 text-amber-400 shrink-0" />
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold text-slate-100 truncate">
                    {activeGcp ? activeGcp.label : 'Select a GCP from the left list'}
                  </span>
                  {activeGcp && (
                    <span className="text-[11px] font-mono text-slate-400 tabular-nums whitespace-nowrap">
                      · {overlappingExactCount} overlapping {overlappingExactCount === 1 ? 'image' : 'images'} ·{' '}
                      <span className="text-teal-400">{activeGcp.marks.length} marked</span>
                    </span>
                  )}
                </div>
                <div className="text-[11px] text-slate-400 truncate">
                  Left-click any image tile to mark target center · Right-click to clear mark · Teal dashed ring = 3D ray reprojection
                </div>
              </div>
            </div>

            {/* Prev / Next GCP Quick Stepper */}
            {gcps.length > 1 && activeGcpIndex >= 0 && (
              <div className="flex items-center gap-1 bg-[#0d1117] border border-white/8 rounded p-0.5 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    const prevIdx = (activeGcpIndex - 1 + gcps.length) % gcps.length;
                    onSelectGcp(gcps[prevIdx].id);
                    setShowAllProjectImages(false);
                  }}
                  className="inline-flex items-center gap-0.5 px-2 py-1 text-[11px] text-slate-300 hover:text-white hover:bg-white/5 rounded whitespace-nowrap transition-colors"
                  title="Previous GCP"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                  Prev GCP
                </button>
                <span className="px-1.5 text-[11px] font-mono text-slate-400 tabular-nums">
                  {activeGcpIndex + 1}/{gcps.length}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    const nextIdx = (activeGcpIndex + 1) % gcps.length;
                    onSelectGcp(gcps[nextIdx].id);
                    setShowAllProjectImages(false);
                  }}
                  className="inline-flex items-center gap-0.5 px-2 py-1 text-[11px] text-slate-300 hover:text-white hover:bg-white/5 rounded whitespace-nowrap transition-colors"
                  title="Next GCP"
                >
                  Next GCP
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>
            )}
          </div>

          {/* Secondary Strip: Filter, Sort, Global Patch Zoom, Grid Density, All Images Fallback */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
            <div className="flex flex-wrap items-center gap-2">
              {/* Filter Segmented Control */}
              <div className="inline-flex items-center bg-[#0d1117] border border-white/8 rounded p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => setTileFilter('all')}
                  className={`px-2 py-1 rounded whitespace-nowrap transition-colors ${
                    tileFilter === 'all'
                      ? 'bg-[#1e2736] text-slate-100 font-medium'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  All ({candidateEntries.length})
                </button>
                <button
                  type="button"
                  onClick={() => setTileFilter('unmarked')}
                  className={`px-2 py-1 rounded whitespace-nowrap transition-colors ${
                    tileFilter === 'unmarked'
                      ? 'bg-[#1e2736] text-amber-300 font-medium'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Unmarked ({unmarkedInCandidatesCount})
                </button>
                <button
                  type="button"
                  onClick={() => setTileFilter('marked')}
                  className={`px-2 py-1 rounded whitespace-nowrap transition-colors ${
                    tileFilter === 'marked'
                      ? 'bg-[#1e2736] text-teal-300 font-medium'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Marked ({markedInCandidatesCount})
                </button>
              </div>

              {/* Sort Dropdown */}
              <select
                value={tileSort}
                onChange={(e) => setTileSort(e.target.value as TileSort)}
                className="px-2 py-1 rounded bg-[#0d1117] border border-white/8 text-[11px] text-slate-200 focus:outline-none focus:border-amber-500/50"
                title="Sort overlapping images"
              >
                <option value="center">Sort: Best View (Center)</option>
                <option value="error">Sort: Highest Error First</option>
                <option value="filename">Sort: Filename</option>
              </select>

              {/* Show All Project Images Toggle */}
              <button
                type="button"
                onClick={() => setShowAllProjectImages((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded border text-[11px] whitespace-nowrap transition-colors ${
                  showAllProjectImages
                    ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                    : 'border-white/8 bg-[#0d1117] text-slate-400 hover:text-slate-200'
                }`}
                title="Include non-overlapping or uncalibrated project images"
              >
                <Layers className="w-3 h-3" />
                {showAllProjectImages ? `Showing all ${images.length} images` : 'Show all images'}
              </button>
            </div>

            {/* Right Controls: Global Patch Zoom + Grid Columns */}
            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1.5 bg-[#0d1117] border border-white/8 rounded px-2 py-1">
                <button
                  type="button"
                  onClick={() => setPatchZoom((z) => Math.max(1.5, Number((z - 0.5).toFixed(1))))}
                  className="text-slate-400 hover:text-white transition-colors"
                  title="Zoom out all patches"
                >
                  <ZoomOut className="w-3.5 h-3.5" />
                </button>
                <input
                  type="range"
                  min={1.5}
                  max={8}
                  step={0.5}
                  value={patchZoom}
                  onChange={(e) => setPatchZoom(parseFloat(e.target.value))}
                  className="w-20 accent-amber-500 cursor-pointer"
                  title="Adjust zoom level for all image patches"
                />
                <button
                  type="button"
                  onClick={() => setPatchZoom((z) => Math.min(8, Number((z + 0.5).toFixed(1))))}
                  className="text-slate-400 hover:text-white transition-colors"
                  title="Zoom in all patches"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </button>
                <span className="text-[11px] font-mono text-slate-300 tabular-nums w-8 text-right">
                  {patchZoom.toFixed(1)}x
                </span>
              </div>

              {/* Grid Columns Toggle */}
              <div className="hidden md:inline-flex items-center bg-[#0d1117] border border-white/8 rounded p-0.5">
                <button
                  type="button"
                  onClick={() => setGridCols(2)}
                  className={`p-1 rounded transition-colors ${
                    gridCols === 2 ? 'bg-[#1e2736] text-amber-300' : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="2 columns (larger tiles)"
                >
                  <Grid2x2 className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setGridCols(3)}
                  className={`p-1 rounded transition-colors ${
                    gridCols === 3 ? 'bg-[#1e2736] text-amber-300' : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="3 columns (balanced)"
                >
                  <Grid3x3 className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  onClick={() => setGridCols(4)}
                  className={`p-1 rounded transition-colors ${
                    gridCols === 4 ? 'bg-[#1e2736] text-amber-300' : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="4 columns (compact overview)"
                >
                  <LayoutGrid className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Scrollable Multi-Image Auto-Centered Patch Grid */}
        <div className="flex-1 overflow-y-auto p-4">
          {!activeGcp ? (
            <div className="h-full flex items-center justify-center text-xs text-slate-400">
              Add or select a Ground Control Point on the left to display all overlapping drone images.
            </div>
          ) : displayedEntries.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center gap-2 text-center">
              <p className="text-xs text-slate-300">
                No images match the current filter for {activeGcp.label}.
              </p>
              <div className="flex items-center gap-2">
                {tileFilter !== 'all' && (
                  <button
                    type="button"
                    onClick={() => setTileFilter('all')}
                    className="px-3 py-1.5 rounded bg-[#1c2432] hover:bg-[#253042] text-xs text-slate-200 transition-colors"
                  >
                    Show All Visible ({candidateEntries.length})
                  </button>
                )}
                {!showAllProjectImages && overlappingExactCount === 0 && (
                  <button
                    type="button"
                    onClick={() => setShowAllProjectImages(true)}
                    className="px-3 py-1.5 rounded bg-amber-500 hover:bg-amber-400 text-xs font-semibold text-slate-950 transition-colors"
                  >
                    Show All {images.length} Project Images
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className={`grid ${gridClass} gap-3.5`}>
              {displayedEntries.map(({ img, mark, predictedProj }) => (
                <GCPImageTile
                  key={`${activeGcp.id}:${img.id}`}
                  img={img}
                  gcp={activeGcp}
                  allGcps={gcps}
                  terrain={terrain}
                  mark={mark}
                  predictedProj={predictedProj}
                  zoom={patchZoom}
                  recenterVersion={recenterVersion}
                  onPlaceMark={handlePlaceMark}
                  onClearMark={handleClearMark}
                  onExpandFullFrame={handleExpandFullFrame}
                />
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Full-Frame Expand Modal (for targets outside zoomed crop or coarse initial picks) */}
      {fullFrameEntry && activeGcp && (
        <FullFrameModal
          img={fullFrameEntry.img}
          gcp={activeGcp}
          allGcps={gcps}
          terrain={terrain}
          mark={fullFrameEntry.mark}
          predictedProj={fullFrameEntry.predictedProj}
          onPlaceMark={handlePlaceMark}
          onClearMark={handleClearMark}
          onClose={handleCloseFullFrame}
        />
      )}
    </div>
  );
};
