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
  CameraIntrinsics,
  CRSDefinition,
  DroneImage,
  GCPImageMark,
  GroundControlPoint,
  LocalSiteCalibration,
  TerrainDataset,
  UnitSystem,
} from '../types/photogrammetry';
import {
  elevationToMeters,
  getCRSUnitLabel,
  METERS_TO_INT_FT,
  METERS_TO_US_FT,
  projectWGS84ToCRS,
  unprojectCRSToWGS84,
  wgs84ToLocal,
} from '../lib/geospatial/crsDatabase';
import {
  projectWorldToDroneImage,
  renderDroneImagePatch,
  triangulateGcpFromMarks,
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
  onReoptimizeBundle: () => string | void;
  activeCRS: CRSDefinition;
  siteCalibration: LocalSiteCalibration;
  unitSystem: UnitSystem;
  camera?: CameraIntrinsics;
}

type TileFilter = 'all' | 'unmarked' | 'marked';
type TileSort = 'center' | 'error' | 'filename';
type CsvCoordOrder = 'xyz' | 'yxz';
type CsvCrsSource = 'project' | 'wgs84';
type CsvElevUnit = 'us-ft' | 'ft' | 'm';

interface PendingCsvImport {
  filename: string;
  rows: string[][];
}

function parseDelimitedLine(line: string): string[] {
  const trimmed = line.trim();
  if (!trimmed) return [];
  if (trimmed.includes(',') || trimmed.includes('\t') || trimmed.includes(';')) {
    return trimmed
      .split(/[,\t;]+/)
      .map((s) => s.trim().replace(/^["']|["']$/g, ''));
  }
  return trimmed
    .split(/\s+/)
    .map((s) => s.trim().replace(/^["']|["']$/g, ''));
}

function getDisplayedGcpCoords(
  g: GroundControlPoint,
  activeCRS: CRSDefinition,
  siteCalibration: LocalSiteCalibration
): { easting: number; northing: number; elevation: number; unitLabel: string } {
  if (!siteCalibration.enabled && g.sourceCoords && g.sourceCoords.crsId === activeCRS.id) {
    return {
      easting: g.sourceCoords.easting,
      northing: g.sourceCoords.northing,
      elevation: g.sourceCoords.elevation,
      unitLabel: g.sourceCoords.unitLabel,
    };
  }
  return projectWGS84ToCRS(g.lat, g.lon, g.elevationM, activeCRS, siteCalibration);
}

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
  globalZoomVersion: number;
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
    globalZoomVersion,
    recenterVersion,
    onPlaceMark,
    onClearMark,
    onExpandFullFrame,
  }) => {
    const baseCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);

    // Per-tile zoom level (scroll wheel zooms just this image; global slider syncs all tiles)
    const [tileZoom, setTileZoom] = useState(zoom);
    const [isPanning, setIsPanning] = useState(false);

    // Stable anchor so fine-tuning clicks don't jump the photo under the user's cursor
    const [anchor, setAnchor] = useState<{ u: number; v: number }>(() => ({
      u: mark?.u ?? predictedProj?.u ?? 0.5,
      v: mark?.v ?? predictedProj?.v ?? 0.5,
    }));

    const [hoverUV, setHoverUV] = useState<{ u: number; v: number } | null>(null);

    // Sync per-tile zoom when global zoom slider is changed or switching GCP/image
    useEffect(() => {
      setTileZoom(zoom);
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [globalZoomVersion, gcp.id, img.id]);

    // Re-center automatically when switching GCP, image, or explicit recenter / Auto-Center trigger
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
      () => computePatchWindow(anchor.u, anchor.v, tileZoom),
      [anchor.u, anchor.v, tileZoom]
    );

    // Keep latest view window in ref for non-passive native wheel listener & middle-click pan
    const viewStateRef = useRef({ tileZoom, patchWindow });
    viewStateRef.current = { tileZoom, patchWindow };

    // Native non-passive wheel listener: hover over image + scroll wheel zooms THIS tile toward cursor
    useEffect(() => {
      const canvas = overlayCanvasRef.current;
      if (!canvas) return;

      const handleWheel = (e: WheelEvent) => {
        e.preventDefault();
        e.stopPropagation();

        const rect = canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;

        const { tileZoom: curZoom, patchWindow: curWin } = viewStateRef.current;
        const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
        const cursorU = curWin.uMin + fx * (curWin.uMax - curWin.uMin);
        const cursorV = curWin.vMin + fy * (curWin.vMax - curWin.vMin);

        const zoomStep = e.deltaY < 0 ? 1.22 : 1 / 1.22;
        const nextZoom = Math.max(1, Math.min(20, Number((curZoom * zoomStep).toFixed(2))));

        // Keep image point (cursorU, cursorV) locked under the pointer while zooming
        const nextSpan = 1 / nextZoom;
        const nextHalf = nextSpan * 0.5;
        const nextU = Math.max(nextHalf, Math.min(1 - nextHalf, cursorU - (fx - 0.5) * nextSpan));
        const nextV = Math.max(nextHalf, Math.min(1 - nextHalf, cursorV - (fy - 0.5) * nextSpan));

        setTileZoom(nextZoom);
        setAnchor({ u: nextU, v: nextV });
        setHoverUV({
          u: Math.max(0, Math.min(1, cursorU)),
          v: Math.max(0, Math.min(1, cursorV)),
        });
      };

      canvas.addEventListener('wheel', handleWheel, { passive: false });
      return () => canvas.removeEventListener('wheel', handleWheel);
    }, []);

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
      if (e.button !== 0 || isPanning) return;
      const { u, v } = pointerToUV(e);
      onPlaceMark(img.id, u, v);
    };

    const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
      if (e.button !== 1) return; // Middle mouse button (scroll wheel click) to pan
      e.preventDefault();
      e.stopPropagation();

      const canvas = overlayCanvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const startX = e.clientX;
      const startY = e.clientY;
      const startWin = viewStateRef.current.patchWindow;
      const startCenterU = (startWin.uMin + startWin.uMax) * 0.5;
      const startCenterV = (startWin.vMin + startWin.vMax) * 0.5;
      const uSpan = startWin.uMax - startWin.uMin;
      const vSpan = startWin.vMax - startWin.vMin;
      const halfU = uSpan * 0.5;
      const halfV = vSpan * 0.5;

      setIsPanning(true);

      const handleWindowMove = (ev: MouseEvent) => {
        const dx = ev.clientX - startX;
        const dy = ev.clientY - startY;
        const nextU = Math.max(halfU, Math.min(1 - halfU, startCenterU - (dx / rect.width) * uSpan));
        const nextV = Math.max(halfV, Math.min(1 - halfV, startCenterV - (dy / rect.height) * vSpan));
        setAnchor({ u: nextU, v: nextV });
      };

      const handleWindowUp = () => {
        setIsPanning(false);
        window.removeEventListener('mousemove', handleWindowMove);
        window.removeEventListener('mouseup', handleWindowUp);
      };

      window.addEventListener('mousemove', handleWindowMove);
      window.addEventListener('mouseup', handleWindowUp);
    };

    const handleAuxClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
      if (e.button === 1) {
        e.preventDefault();
      }
    };

    const handleContextMenu = (e: React.MouseEvent<HTMLCanvasElement>) => {
      e.preventDefault();
      if (mark) {
        onClearMark(img.id);
      }
    };

    const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
      if (isPanning) return;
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
            onMouseDown={handleMouseDown}
            onAuxClick={handleAuxClick}
            onContextMenu={handleContextMenu}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverUV(null)}
            className={`absolute inset-0 w-full h-full block ${
              isPanning ? 'cursor-grabbing' : 'cursor-crosshair'
            }`}
          />
        </div>

        {/* Compact Telemetry Footer */}
        <div className="flex items-center justify-between gap-2 px-2.5 py-1 border-t border-white/6 bg-[#0f141c] text-[10px] font-mono text-slate-400 tabular-nums">
          <span className="truncate">
            {displayPx ? `px (${displayPx.x}, ${displayPx.y})` : 'Click target to mark'}
          </span>
          <div className="flex items-center gap-2 shrink-0">
            <span className="text-slate-300">{tileZoom.toFixed(1)}x</span>
            <span className="text-slate-500">{viewQuality}</span>
          </div>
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
  const [modalZoom, setModalZoom] = useState(1.0);
  const [modalAnchor, setModalAnchor] = useState<{ u: number; v: number }>({
    u: mark?.u ?? predictedProj?.u ?? 0.5,
    v: mark?.v ?? predictedProj?.v ?? 0.5,
  });
  const [isPanning, setIsPanning] = useState(false);

  const patchWindow = useMemo(
    () => computePatchWindow(modalAnchor.u, modalAnchor.v, modalZoom),
    [modalAnchor.u, modalAnchor.v, modalZoom]
  );

  const viewRef = useRef({ modalZoom, patchWindow });
  viewRef.current = { modalZoom, patchWindow };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const { modalZoom: curZoom, patchWindow: curWin } = viewRef.current;
      const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
      const cursorU = curWin.uMin + fx * (curWin.uMax - curWin.uMin);
      const cursorV = curWin.vMin + fy * (curWin.vMax - curWin.vMin);

      const zoomStep = e.deltaY < 0 ? 1.22 : 1 / 1.22;
      const nextZoom = Math.max(1, Math.min(20, Number((curZoom * zoomStep).toFixed(2))));
      const nextSpan = 1 / nextZoom;
      const nextHalf = nextSpan * 0.5;
      const nextU = Math.max(nextHalf, Math.min(1 - nextHalf, cursorU - (fx - 0.5) * nextSpan));
      const nextV = Math.max(nextHalf, Math.min(1 - nextHalf, cursorV - (fy - 0.5) * nextSpan));

      setModalZoom(nextZoom);
      setModalAnchor({ u: nextU, v: nextV });
    };

    canvas.addEventListener('wheel', handleWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', handleWheel);
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { uMin, uMax, vMin, vMax } = patchWindow;
    const uSpan = Math.max(0.001, uMax - uMin);
    const vSpan = Math.max(0.001, vMax - vMin);

    const drawOverlay = () => {
      const w = canvas.width;
      const h = canvas.height;
      const toXY = (u: number, v: number) => ({
        x: ((u - uMin) / uSpan) * w,
        y: ((v - vMin) / vSpan) * h,
      });

      if (predictedProj) {
        const p = toXY(predictedProj.u, predictedProj.v);
        ctx.save();
        ctx.strokeStyle = 'rgba(20, 184, 166, 0.9)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 18, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      if (mark) {
        const m = toXY(mark.u, mark.v);
        ctx.save();
        ctx.strokeStyle = '#f59e0b';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(m.x, m.y, 11, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(m.x - 22, m.y);
        ctx.lineTo(m.x - 5, m.y);
        ctx.moveTo(m.x + 5, m.y);
        ctx.lineTo(m.x + 22, m.y);
        ctx.moveTo(m.x, m.y - 22);
        ctx.lineTo(m.x, m.y - 5);
        ctx.moveTo(m.x, m.y + 5);
        ctx.lineTo(m.x, m.y + 22);
        ctx.stroke();
        ctx.fillStyle = '#fef3c7';
        ctx.beginPath();
        ctx.arc(m.x, m.y, 2.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    };

    if (img.previewUrl) {
      getOrLoadPreviewImage(img.previewUrl, (imgEl) => {
        const sx = uMin * imgEl.naturalWidth;
        const sy = vMin * imgEl.naturalHeight;
        const sw = Math.max(1, uSpan * imgEl.naturalWidth);
        const sh = Math.max(1, vSpan * imgEl.naturalHeight);
        ctx.fillStyle = '#0a0e14';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(imgEl, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
        drawOverlay();
      });
    } else {
      renderDroneImagePatch(canvas, img, terrain, allGcps, uMin, uMax, vMin, vMax);
      drawOverlay();
    }
  }, [img, terrain, allGcps, mark, predictedProj, patchWindow]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 || isPanning) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    const u = Math.max(0, Math.min(1, patchWindow.uMin + fx * (patchWindow.uMax - patchWindow.uMin)));
    const v = Math.max(0, Math.min(1, patchWindow.vMin + fy * (patchWindow.vMax - patchWindow.vMin)));
    onPlaceMark(img.id, u, v);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (e.button !== 1) return;
    e.preventDefault();
    e.stopPropagation();

    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const startX = e.clientX;
    const startY = e.clientY;
    const startWin = viewRef.current.patchWindow;
    const startCenterU = (startWin.uMin + startWin.uMax) * 0.5;
    const startCenterV = (startWin.vMin + startWin.vMax) * 0.5;
    const uSpan = startWin.uMax - startWin.uMin;
    const vSpan = startWin.vMax - startWin.vMin;
    const halfU = uSpan * 0.5;
    const halfV = vSpan * 0.5;

    setIsPanning(true);

    const onMove = (ev: MouseEvent) => {
      const dx = ev.clientX - startX;
      const dy = ev.clientY - startY;
      const nextU = Math.max(halfU, Math.min(1 - halfU, startCenterU - (dx / rect.width) * uSpan));
      const nextV = Math.max(halfV, Math.min(1 - halfV, startCenterV - (dy / rect.height) * vSpan));
      setModalAnchor({ u: nextU, v: nextV });
    };

    const onUp = () => {
      setIsPanning(false);
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };

    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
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
              Full Frame · {img.filename} ({gcp.label}) ·{' '}
              <span className="font-mono text-amber-300">{modalZoom.toFixed(1)}x</span>
            </div>
            <div className="text-[11px] text-slate-400">
              Left-click to mark · Scroll wheel to zoom · Middle-click &amp; drag to pan · Right-click to clear
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            {modalZoom > 1.05 && (
              <button
                type="button"
                onClick={() => {
                  setModalZoom(1.0);
                  setModalAnchor({ u: 0.5, v: 0.5 });
                }}
                className="px-2.5 py-1.5 rounded bg-[#1c2432] hover:bg-[#253042] text-xs text-slate-200 whitespace-nowrap transition-colors"
              >
                Reset View
              </button>
            )}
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
            onMouseDown={handleMouseDown}
            onAuxClick={(e) => {
              if (e.button === 1) e.preventDefault();
            }}
            onContextMenu={(e) => {
              e.preventDefault();
              if (mark) onClearMark(img.id);
            }}
            className={`max-w-full max-h-[72vh] w-auto h-auto border border-white/12 rounded block ${
              isPanning ? 'cursor-grabbing' : 'cursor-crosshair'
            }`}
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
  camera,
}) => {
  const activeGcp = useMemo(
    () => gcps.find((g) => g.id === selectedGcpId) ?? gcps[0] ?? null,
    [gcps, selectedGcpId]
  );

  const activeGcpIndex = useMemo(
    () => (activeGcp ? gcps.findIndex((g) => g.id === activeGcp.id) : -1),
    [gcps, activeGcp]
  );

  const enabledImages = useMemo(
    () => images.filter((img) => img.enabled !== false),
    [images]
  );

  // Compute un-reoptimized scene ground elevation and average camera altitude so GCPs
  // with large barometer-vs-survey vertical offsets still project cleanly into overlapping images.
  const { sceneGroundY, meanCamY } = useMemo(() => {
    let sumCamY = 0;
    for (const img of enabledImages) sumCamY += img.localY;
    const avgCamY = enabledImages.length > 0 ? sumCamY / enabledImages.length : 80;

    let groundY = 0;
    if (terrain.tiePointCount > 0) {
      const ys: number[] = [];
      const step = Math.max(1, Math.floor(terrain.tiePointCount / 500));
      for (let i = 0; i < terrain.tiePointCount; i += step) {
        const y = terrain.tiePointPositions[i * 3 + 1];
        if (Number.isFinite(y)) ys.push(y);
      }
      if (ys.length > 0) {
        ys.sort((a, b) => a - b);
        groundY = ys[Math.floor(ys.length * 0.5)];
      }
    } else if (terrain.pointCloudCount > 0) {
      groundY = (terrain.minElevM + terrain.maxElevM) * 0.5;
    }
    return { sceneGroundY: groundY, meanCamY: avgCamY };
  }, [
    enabledImages,
    terrain.tiePointCount,
    terrain.tiePointPositions,
    terrain.pointCloudCount,
    terrain.minElevM,
    terrain.maxElevM,
  ]);

  const getGcpProjectionAnchor = useCallback(
    (g: GroundControlPoint): { x: number; y: number; z: number } => {
      if (
        g.computedLocalX !== undefined &&
        g.computedLocalY !== undefined &&
        g.computedLocalZ !== undefined &&
        Number.isFinite(g.computedLocalX) &&
        Number.isFinite(g.computedLocalY) &&
        Number.isFinite(g.computedLocalZ)
      ) {
        return { x: g.computedLocalX, y: g.computedLocalY, z: g.computedLocalZ };
      }
      if (g.localY < meanCamY - 5) {
        return { x: g.localX, y: g.localY, z: g.localZ };
      }
      return { x: g.localX, y: sceneGroundY, z: g.localZ };
    },
    [meanCamY, sceneGroundY]
  );

  // Precompute visible overlapping images count per GCP for the left-hand list
  const visibleCountByGcp = useMemo(() => {
    const map = new Map<string, number>();
    for (const g of gcps) {
      const anchor = getGcpProjectionAnchor(g);
      let count = 0;
      for (const img of enabledImages) {
        if (
          g.marks.some((m) => m.imageId === img.id) ||
          projectWorldToDroneImage(anchor.x, anchor.y, anchor.z, img, camera) !== null
        ) {
          count++;
        }
      }
      map.set(g.id, count);
    }
    return map;
  }, [gcps, enabledImages, camera, getGcpProjectionAnchor]);

  const [patchZoom, setPatchZoom] = useState(4.0);
  const [globalZoomVersion, setGlobalZoomVersion] = useState(0);
  const [tileFilter, setTileFilter] = useState<TileFilter>('all');
  const [tileSort, setTileSort] = useState<TileSort>('center');
  const [gridCols, setGridCols] = useState<2 | 3 | 4>(3);
  const [showAllProjectImages, setShowAllProjectImages] = useState(false);
  const [fullFrameImageId, setFullFrameImageId] = useState<string | null>(null);
  const [recenterVersion, setRecenterVersion] = useState(0);
  const [autoCenterNotice, setAutoCenterNotice] = useState<string | null>(null);

  const applyGlobalZoom = useCallback((next: number) => {
    setPatchZoom(next);
    setGlobalZoomVersion((v) => v + 1);
  }, []);

  const [showAddForm, setShowAddForm] = useState(false);
  const [newLabel, setNewLabel] = useState(() => `GCP-${String(gcps.length + 1).padStart(2, '0')}`);
  const [newType, setNewType] = useState<'3d_gcp' | '2d_gcp' | 'checkpoint'>('3d_gcp');
  const originProjected = useMemo(
    () =>
      projectWGS84ToCRS(
        terrain.originLat,
        terrain.originLon,
        terrain.baseElevationM,
        activeCRS,
        siteCalibration
      ),
    [terrain.originLat, terrain.originLon, terrain.baseElevationM, activeCRS, siteCalibration]
  );
  const [newCoordX, setNewCoordX] = useState(() =>
    activeCRS.units === 'deg' ? terrain.originLon.toFixed(6) : originProjected.easting.toFixed(2)
  );
  const [newCoordY, setNewCoordY] = useState(() =>
    activeCRS.units === 'deg' ? terrain.originLat.toFixed(6) : originProjected.northing.toFixed(2)
  );
  const [newCoordZ, setNewCoordZ] = useState(() => originProjected.elevation.toFixed(2));
  const [reoptMessage, setReoptMessage] = useState<string | null>(null);

  // Sync Add GCP form defaults when active CRS or terrain origin changes
  useEffect(() => {
    setNewCoordX(
      activeCRS.units === 'deg' ? terrain.originLon.toFixed(6) : originProjected.easting.toFixed(2)
    );
    setNewCoordY(
      activeCRS.units === 'deg' ? terrain.originLat.toFixed(6) : originProjected.northing.toFixed(2)
    );
    setNewCoordZ(originProjected.elevation.toFixed(2));
  }, [activeCRS.id, activeCRS.units, terrain.originLat, terrain.originLon, originProjected]);

  // CSV Import Modal state (defaults to Active Project CRS — no unwanted reprojection)
  const [pendingCsv, setPendingCsv] = useState<PendingCsvImport | null>(null);
  const [csvCrsSource, setCsvCrsSource] = useState<CsvCrsSource>('project');
  const [csvCoordOrder, setCsvCoordOrder] = useState<CsvCoordOrder>('xyz');
  const [csvElevUnit, setCsvElevUnit] = useState<CsvElevUnit>('us-ft');
  const [csvHasHeader, setCsvHasHeader] = useState(true);

  const csvInputRef = useRef<HTMLInputElement | null>(null);

  // Compute all enabled images where the selected GCP should be visible (plus any already marked)
  const candidateEntries = useMemo(() => {
    if (!activeGcp) return [];

    const markByImageId = new Map<string, GCPImageMark>();
    for (const m of activeGcp.marks) {
      markByImageId.set(m.imageId, m);
    }

    const anchor = getGcpProjectionAnchor(activeGcp);

    const allWithProj = enabledImages.map((img) => {
      const predictedProj = projectWorldToDroneImage(
        anchor.x,
        anchor.y,
        anchor.z,
        img,
        camera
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
  }, [activeGcp, enabledImages, showAllProjectImages, camera, getGcpProjectionAnchor]);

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

  const buildMarkPatch = useCallback(
    (gcp: GroundControlPoint, updatedMarks: GCPImageMark[]): Partial<GroundControlPoint> => {
      if (updatedMarks.length >= 2) {
        const est = triangulateGcpFromMarks(updatedMarks, enabledImages, sceneGroundY, camera);
        if (est) {
          const recomputedMarks = updatedMarks.map((m) => {
            const img = enabledImages.find((i) => i.id === m.imageId);
            if (!img) return m;
            const pred = projectWorldToDroneImage(est.localX, est.localY, est.localZ, img, camera);
            if (!pred) return m;
            const duPx = (m.u - pred.u) * img.width;
            const dvPx = (m.v - pred.v) * img.height;
            return {
              ...m,
              reprojectionErrorPx: Number(Math.min(999, Math.hypot(duPx, dvPx)).toFixed(2)),
            };
          });
          return {
            marks: recomputedMarks,
            computedLocalX: est.localX,
            computedLocalY: est.localY,
            computedLocalZ: est.localZ,
            errorXm: Number((est.localX - gcp.localX).toFixed(4)),
            errorYm: Number((-(est.localZ - gcp.localZ)).toFixed(4)),
            errorZm: Number((est.localY - gcp.localY).toFixed(4)),
          };
        }
      }

      return {
        marks: updatedMarks,
        computedLocalX: undefined,
        computedLocalY: undefined,
        computedLocalZ: undefined,
        errorXm: 0,
        errorYm: 0,
        errorZm: 0,
      };
    },
    [enabledImages, sceneGroundY, camera]
  );

  const handlePlaceMark = useCallback(
    (imageId: string, u: number, v: number) => {
      const gcp = activeGcpRef.current;
      if (!gcp) return;
      const targetImg = images.find((i) => i.id === imageId);
      if (!targetImg) return;

      const anchor = getGcpProjectionAnchor(gcp);
      const pred = projectWorldToDroneImage(anchor.x, anchor.y, anchor.z, targetImg, camera);
      let reprojErrPx = 0;
      if (pred) {
        const duPx = (u - pred.u) * targetImg.width;
        const dvPx = (v - pred.v) * targetImg.height;
        reprojErrPx = Number(Math.min(999, Math.hypot(duPx, dvPx)).toFixed(2));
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

      onUpdateGcp(gcp.id, buildMarkPatch(gcp, updatedMarks));
    },
    [images, camera, getGcpProjectionAnchor, buildMarkPatch, onUpdateGcp]
  );

  const handleClearMark = useCallback(
    (imageId: string) => {
      const gcp = activeGcpRef.current;
      if (!gcp) return;
      const updatedMarks = gcp.marks.filter((m) => m.imageId !== imageId);
      onUpdateGcp(gcp.id, buildMarkPatch(gcp, updatedMarks));
    },
    [buildMarkPatch, onUpdateGcp]
  );

  const handleExpandFullFrame = useCallback((img: DroneImage) => {
    setFullFrameImageId(img.id);
  }, []);

  const handleCloseFullFrame = useCallback(() => {
    setFullFrameImageId(null);
    // Re-center tiles after full-frame editing so newly placed marks are centered in the grid
    setRecenterVersion((v) => v + 1);
  }, []);

  const buildGcpFromCoords = useCallback(
    (
      label: string,
      type: '3d_gcp' | '2d_gcp' | 'checkpoint',
      eastingOrLon: number,
      northingOrLat: number,
      elevVal: number,
      sourceMode: CsvCrsSource,
      elevUnit: CsvElevUnit,
      idPrefix: string
    ): GroundControlPoint => {
      let lat: number;
      let lon: number;
      let elevationM: number;
      let sourceCoords: GroundControlPoint['sourceCoords'];

      if (sourceMode === 'wgs84') {
        lat = northingOrLat;
        lon = eastingOrLon;
        elevationM = elevationToMeters(elevVal, elevUnit);
      } else {
        const unproj = unprojectCRSToWGS84(
          eastingOrLon,
          northingOrLat,
          elevVal,
          activeCRS,
          siteCalibration,
          elevUnit
        );
        lat = unproj.lat;
        lon = unproj.lon;
        elevationM = unproj.elevationM;

        // Preserve exact coordinates in the active project CRS (converting elevation only if CSV vertical unit differed)
        const targetElevUnit = activeCRS.units === 'deg' ? 'm' : activeCRS.units;
        let storedElev = elevVal;
        if (elevUnit !== targetElevUnit) {
          storedElev =
            targetElevUnit === 'us-ft'
              ? elevationM * METERS_TO_US_FT
              : targetElevUnit === 'ft'
                ? elevationM * METERS_TO_INT_FT
                : elevationM;
        }
        sourceCoords = {
          crsId: activeCRS.id,
          easting: eastingOrLon,
          northing: northingOrLat,
          elevation: storedElev,
          unitLabel: getCRSUnitLabel(activeCRS),
        };
      }

      const local = wgs84ToLocal(
        lat,
        lon,
        elevationM,
        terrain.originLat,
        terrain.originLon,
        terrain.baseElevationM
      );

      // Preserve EXACT true surveyed local coordinates & elevation (never clamp or replace with terrain surface)
      return {
        id: `${idPrefix}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        label,
        type,
        lat,
        lon,
        elevationM,
        sourceCoords,
        localX: Number.isFinite(local.localX) ? local.localX : 0,
        localY: Number.isFinite(local.localY) ? local.localY : 0,
        localZ: Number.isFinite(local.localZ) ? local.localZ : 0,
        computedLocalX: undefined,
        computedLocalY: undefined,
        computedLocalZ: undefined,
        accuracyHorizM: 0.02,
        accuracyVertM: 0.03,
        errorXm: 0,
        errorYm: 0,
        errorZm: 0,
        marks: [],
      };
    },
    [activeCRS, siteCalibration, terrain]
  );

  const handleCreateGcp = (e: React.FormEvent) => {
    e.preventDefault();
    const xVal = parseFloat(newCoordX);
    const yVal = parseFloat(newCoordY);
    const zVal = parseFloat(newCoordZ);
    if (!Number.isFinite(xVal) || !Number.isFinite(yVal) || !Number.isFinite(zVal)) return;

    const elevUnit: CsvElevUnit =
      activeCRS.units === 'us-ft' ? 'us-ft' : activeCRS.units === 'ft' ? 'ft' : 'm';

    const newGcp = buildGcpFromCoords(
      newLabel.trim() || `GCP-${gcps.length + 1}`,
      newType,
      xVal,
      yVal,
      zVal,
      'project',
      elevUnit,
      'gcp'
    );
    onAddGcp(newGcp);
    onSelectGcp(newGcp.id);
    setShowAddForm(false);
    setNewLabel(`GCP-${String(gcps.length + 2).padStart(2, '0')}`);
  };

  const handleCsvFilePicked = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const rows = text
      .split(/\r?\n/)
      .map(parseDelimitedLine)
      .filter((cols) => cols.length >= 4);

    e.target.value = '';
    if (rows.length === 0) return;

    // Detect whether row 0 is a non-numeric header
    const first = rows[0];
    const row0IsHeader =
      !Number.isFinite(parseFloat(first[1])) ||
      !Number.isFinite(parseFloat(first[2])) ||
      !Number.isFinite(parseFloat(first[3]));

    // Default to the active Project CRS and its exact units
    let detectedSource: CsvCrsSource = 'project';
    let detectedOrder: CsvCoordOrder = activeCRS.units === 'deg' ? 'yxz' : 'xyz';
    const defaultElevUnit: CsvElevUnit =
      activeCRS.units === 'us-ft' ? 'us-ft' : activeCRS.units === 'ft' ? 'ft' : 'm';

    if (row0IsHeader) {
      const h1 = first[1].toLowerCase();
      const h2 = first[2].toLowerCase();
      if ((h1.includes('lat') && h2.includes('lon')) || (h1.includes('lon') && h2.includes('lat'))) {
        detectedSource = activeCRS.units === 'deg' ? 'project' : 'wgs84';
        detectedOrder = h1.includes('lat') ? 'yxz' : 'xyz';
      } else if (
        (h1.includes('north') || h1 === 'y' || h1 === 'n') &&
        (h2.includes('east') || h2 === 'x' || h2 === 'e')
      ) {
        detectedOrder = 'yxz';
      } else if (
        (h1.includes('east') || h1 === 'x' || h1 === 'e') &&
        (h2.includes('north') || h2 === 'y' || h2 === 'n')
      ) {
        detectedOrder = 'xyz';
      }
    } else if (activeCRS.units !== 'deg') {
      // Heuristic: compare first numeric row against project origin Easting/Northing to spot PNEZD (Northing, Easting)
      const c1 = parseFloat(first[1]);
      const c2 = parseFloat(first[2]);
      if (Number.isFinite(c1) && Number.isFinite(c2)) {
        const dXYZ = Math.hypot(c1 - originProjected.easting, c2 - originProjected.northing);
        const dYXZ = Math.hypot(c2 - originProjected.easting, c1 - originProjected.northing);
        if (dYXZ < dXYZ * 0.5) {
          detectedOrder = 'yxz';
        }
      }
    }

    setCsvHasHeader(row0IsHeader);
    setCsvCrsSource(detectedSource);
    setCsvCoordOrder(detectedOrder);
    setCsvElevUnit(detectedSource === 'wgs84' ? 'm' : defaultElevUnit);
    setPendingCsv({ filename: file.name, rows });
  };

  const parsedCsvPreview = useMemo(() => {
    if (!pendingCsv) return [];
    const dataRows = csvHasHeader ? pendingCsv.rows.slice(1) : pendingCsv.rows;
    const result: Array<{
      label: string;
      x: number;
      y: number;
      z: number;
      type: '3d_gcp' | '2d_gcp' | 'checkpoint';
    }> = [];

    for (const cols of dataRows) {
      if (cols.length < 4) continue;
      const label = cols[0] || `GCP-${result.length + 1}`;
      const v1 = parseFloat(cols[1]);
      const v2 = parseFloat(cols[2]);
      const v3 = parseFloat(cols[3]);
      if (!Number.isFinite(v1) || !Number.isFinite(v2) || !Number.isFinite(v3)) continue;

      const x = csvCoordOrder === 'xyz' ? v1 : v2; // Easting or Longitude
      const y = csvCoordOrder === 'xyz' ? v2 : v1; // Northing or Latitude
      const rawType = (cols[4] ?? '').toLowerCase();
      const type: '3d_gcp' | '2d_gcp' | 'checkpoint' = rawType.includes('check')
        ? 'checkpoint'
        : rawType.includes('2d')
          ? '2d_gcp'
          : '3d_gcp';
      result.push({ label, x, y, z: v3, type });
    }
    return result;
  }, [pendingCsv, csvHasHeader, csvCoordOrder]);

  const handleConfirmCsvImport = () => {
    if (parsedCsvPreview.length === 0) return;
    let firstId: string | null = null;
    for (const item of parsedCsvPreview) {
      const gcp = buildGcpFromCoords(
        item.label,
        item.type,
        item.x,
        item.y,
        item.z,
        csvCrsSource,
        csvElevUnit,
        'gcp-csv'
      );
      if (!firstId) firstId = gcp.id;
      onAddGcp(gcp);
    }
    if (firstId) onSelectGcp(firstId);
    setPendingCsv(null);
  };

  // Global RMS summary across all marked non-checkpoint GCPs
  const rmsStats = useMemo(() => {
    const controlPts = gcps.filter(
      (g) => g.type !== 'checkpoint' && g.marks.length >= 2 && g.computedLocalX !== undefined
    );
    const totalMarks = gcps.reduce((s, g) => s + g.marks.length, 0);
    if (controlPts.length === 0) return { rx: 0, ry: 0, rz: 0, totalMarks, markedGcpCount: 0 };
    const rx = Math.sqrt(controlPts.reduce((s, g) => s + g.errorXm * g.errorXm, 0) / controlPts.length);
    const ry = Math.sqrt(controlPts.reduce((s, g) => s + g.errorYm * g.errorYm, 0) / controlPts.length);
    const rz = Math.sqrt(controlPts.reduce((s, g) => s + g.errorZm * g.errorZm, 0) / controlPts.length);
    return { rx, ry, rz, totalMarks, markedGcpCount: controlPts.length };
  }, [gcps]);

  const errUnit = unitSystem === 'us_ft' ? 'ft' : 'm';
  const errScale = unitSystem === 'us_ft' ? METERS_TO_US_FT : 1;

  const fullFrameEntry = useMemo(() => {
    if (!fullFrameImageId || !activeGcp) return null;
    const img = images.find((i) => i.id === fullFrameImageId);
    if (!img) return null;
    const anchor = getGcpProjectionAnchor(activeGcp);
    return {
      img,
      mark: activeGcp.marks.find((m) => m.imageId === img.id) ?? null,
      predictedProj: projectWorldToDroneImage(anchor.x, anchor.y, anchor.z, img, camera),
    };
  }, [fullFrameImageId, activeGcp, images, camera, getGcpProjectionAnchor]);

  const gridClass =
    gridCols === 2
      ? 'grid-cols-1 md:grid-cols-2'
      : gridCols === 4
        ? 'grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 2xl:grid-cols-4'
        : 'grid-cols-1 md:grid-cols-2 xl:grid-cols-3';

  const handleAutoCenterFromMarks = useCallback(() => {
    const gcp = activeGcpRef.current;
    if (!gcp || gcp.marks.length < 2) return;

    const patch = buildMarkPatch(gcp, gcp.marks);
    if (patch.computedLocalX === undefined) return;

    // Update ONLY computedLocalX/Y/Z & residuals — NEVER overwrite true survey localX/localY/localZ
    onUpdateGcp(gcp.id, patch);

    setRecenterVersion((v) => v + 1);
    setAutoCenterNotice(
      `Auto-centered images on triangulated ${gcp.label} target (${gcp.marks.length} marks). True survey coordinates preserved.`
    );
    window.setTimeout(() => setAutoCenterNotice(null), 3500);
  }, [buildMarkPatch, onUpdateGcp]);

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
                onChange={handleCsvFilePicked}
                className="hidden"
              />
              <button
                onClick={() => csvInputRef.current?.click()}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded bg-[#1c2432] hover:bg-[#253042] text-xs text-slate-200 whitespace-nowrap transition-colors"
                title={`Import GCP CSV in ${activeCRS.epsg} (${activeCRS.name})`}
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
              <div className="text-[11px] text-slate-400 font-mono">
                CRS: <span className="text-amber-300">{activeCRS.epsg}</span> ({getCRSUnitLabel(activeCRS)})
              </div>
              <div className="grid grid-cols-3 gap-2 font-mono">
                <div>
                  <label className="block text-[11px] font-sans text-slate-400 mb-1">
                    {activeCRS.units === 'deg' ? 'Lon (°)' : `Easting (${getCRSUnitLabel(activeCRS)})`}
                  </label>
                  <input
                    value={newCoordX}
                    onChange={(e) => setNewCoordX(e.target.value)}
                    className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-sans text-slate-400 mb-1">
                    {activeCRS.units === 'deg' ? 'Lat (°)' : `Northing (${getCRSUnitLabel(activeCRS)})`}
                  </label>
                  <input
                    value={newCoordY}
                    onChange={(e) => setNewCoordY(e.target.value)}
                    className="w-full px-2 py-1.5 rounded bg-[#141a23] border border-white/10 text-slate-100"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-sans text-slate-400 mb-1">
                    Elev ({activeCRS.units === 'deg' ? 'm' : getCRSUnitLabel(activeCRS)})
                  </label>
                  <input
                    value={newCoordZ}
                    onChange={(e) => setNewCoordZ(e.target.value)}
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
                Click &quot;Add GCP&quot; to enter survey coordinates in {activeCRS.epsg} or click &quot;CSV&quot; to import a control point file.
              </p>
            </div>
          )}
          {gcps.map((g) => {
            const proj = getDisplayedGcpCoords(g, activeCRS, siteCalibration);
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
                <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[10px] tabular-nums">
                  <div className="flex items-center gap-2.5 text-slate-400">
                    <span>dX {(g.errorXm * errScale).toFixed(2)}</span>
                    <span>dY {(g.errorYm * errScale).toFixed(2)}</span>
                    <span
                      className={
                        g.computedLocalX !== undefined && Math.abs(g.errorZm) > 0.25
                          ? 'text-amber-400 font-semibold'
                          : 'text-slate-400'
                      }
                    >
                      dZ {g.errorZm >= 0 ? '+' : ''}
                      {(g.errorZm * errScale).toFixed(2)} {errUnit}
                    </span>
                  </div>
                  {g.computedLocalX !== undefined && (
                    <span
                      className={`text-[10px] font-sans ${
                        Math.hypot(g.errorXm, g.errorYm, g.errorZm) > 0.25
                          ? 'text-rose-400'
                          : 'text-teal-400'
                      }`}
                    >
                      {Math.hypot(g.errorXm, g.errorYm, g.errorZm) > 0.25 ? 'Unoriented' : 'Aligned'}
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Bottom Re-Optimize Bundle Action */}
        <div className="p-3.5 border-t border-white/8 bg-[#11161f] flex items-center justify-between gap-3">
          <button
            onClick={() => {
              const summary = onReoptimizeBundle();
              setRecenterVersion((v) => v + 1);
              setReoptMessage(
                typeof summary === 'string' && summary.length > 0
                  ? summary
                  : 'Reoptimized sparse point cloud and cameras to true survey GCPs.'
              );
              window.setTimeout(() => setReoptMessage(null), 6000);
            }}
            disabled={rmsStats.markedGcpCount === 0}
            title={
              rmsStats.markedGcpCount === 0
                ? 'Mark at least 1 GCP in 2+ images before running Reoptimize'
                : `Orient sparse point cloud & cameras to ${rmsStats.markedGcpCount} marked GCP(s)`
            }
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md bg-teal-600 hover:bg-teal-500 disabled:opacity-40 disabled:cursor-not-allowed text-xs font-semibold text-white transition-colors"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Reoptimize ({rmsStats.markedGcpCount} GCP{rmsStats.markedGcpCount === 1 ? '' : 's'})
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
                  Left-click to mark · Right-click to clear · Scroll wheel to zoom image · Middle-click &amp; drag to pan
                </div>
              </div>
            </div>

            {/* Right Header Actions: Auto-Center from 2+ Marks + Prev/Next GCP Stepper */}
            <div className="flex items-center gap-2 shrink-0">
              {activeGcp && (
                <button
                  type="button"
                  disabled={activeGcp.marks.length < 2}
                  onClick={handleAutoCenterFromMarks}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                    activeGcp.marks.length >= 2
                      ? 'bg-teal-600 hover:bg-teal-500 text-white'
                      : 'bg-[#0d1117] border border-white/8 text-slate-500 cursor-not-allowed'
                  }`}
                  title={
                    activeGcp.marks.length >= 2
                      ? `Triangulate updated approximate GCP position from ${activeGcp.marks.length} marks and re-center all images`
                      : 'Mark this GCP in at least 2 images to enable Auto-Center'
                  }
                >
                  <LocateFixed className="w-3.5 h-3.5" />
                  Auto-Center
                </button>
              )}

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
          </div>

          {autoCenterNotice && (
            <div className="px-3 py-1.5 rounded bg-teal-500/12 border border-teal-500/30 text-[11px] text-teal-300 flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
              <span>{autoCenterNotice}</span>
            </div>
          )}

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
                  onClick={() => applyGlobalZoom(Math.max(1.0, Number((patchZoom - 0.5).toFixed(1))))}
                  className="text-slate-400 hover:text-white transition-colors"
                  title="Zoom out all patches"
                >
                  <ZoomOut className="w-3.5 h-3.5" />
                </button>
                <input
                  type="range"
                  min={1.0}
                  max={12}
                  step={0.5}
                  value={patchZoom}
                  onChange={(e) => applyGlobalZoom(parseFloat(e.target.value))}
                  className="w-20 accent-amber-500 cursor-pointer"
                  title="Adjust zoom level for all image patches"
                />
                <button
                  type="button"
                  onClick={() => applyGlobalZoom(Math.min(12, Number((patchZoom + 0.5).toFixed(1))))}
                  className="text-slate-400 hover:text-white transition-colors"
                  title="Zoom in all patches"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                </button>
                <span className="text-[11px] font-mono text-slate-300 tabular-nums w-9 text-right">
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
                  globalZoomVersion={globalZoomVersion}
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

      {/* CSV GCP Import Options & Live Preview Modal */}
      {pendingCsv && (
        <div
          className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
          onClick={() => setPendingCsv(null)}
        >
          <div
            className="w-full max-w-2xl bg-[#141a23] border border-white/12 rounded-lg shadow-2xl overflow-hidden flex flex-col max-h-[90vh]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-3.5 border-b border-white/8 bg-[#11161f] flex items-center justify-between gap-3">
              <div className="min-w-0">
                <h3 className="text-sm font-semibold text-slate-100">
                  Import Ground Control Points (CSV)
                </h3>
                <p className="text-xs text-slate-400 truncate">
                  {pendingCsv.filename} · {parsedCsvPreview.length} valid points ready
                </p>
              </div>
              <button
                type="button"
                onClick={() => setPendingCsv(null)}
                className="p-1 text-slate-400 hover:text-white rounded"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-5 space-y-4 overflow-y-auto text-xs">
              {/* Coordinate System Source */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">
                    CSV Coordinate System
                  </label>
                  <select
                    value={csvCrsSource}
                    onChange={(e) => {
                      const next = e.target.value as CsvCrsSource;
                      setCsvCrsSource(next);
                      if (next === 'wgs84') {
                        setCsvCoordOrder('yxz');
                        setCsvElevUnit('m');
                      } else {
                        setCsvCoordOrder(activeCRS.units === 'deg' ? 'yxz' : 'xyz');
                        setCsvElevUnit(
                          activeCRS.units === 'us-ft'
                            ? 'us-ft'
                            : activeCRS.units === 'ft'
                              ? 'ft'
                              : 'm'
                        );
                      }
                    }}
                    className="w-full px-2.5 py-2 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                  >
                    <option value="project">
                      Project CRS: {activeCRS.epsg} ({activeCRS.name})
                    </option>
                    {activeCRS.epsg !== 'EPSG:4326' && (
                      <option value="wgs84">WGS 84 Geographic (Lat / Lon)</option>
                    )}
                  </select>
                </div>

                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">
                    Elevation Units in CSV
                  </label>
                  <select
                    value={csvElevUnit}
                    onChange={(e) => setCsvElevUnit(e.target.value as CsvElevUnit)}
                    className="w-full px-2.5 py-2 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                  >
                    <option value="us-ft">US Survey Feet (ftUS)</option>
                    <option value="ft">International Feet (ft)</option>
                    <option value="m">Meters (m)</option>
                  </select>
                </div>
              </div>

              {/* Column Order & Header Toggle */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
                <div>
                  <label className="block text-[11px] text-slate-400 mb-1">
                    Column Order
                  </label>
                  <select
                    value={csvCoordOrder}
                    onChange={(e) => setCsvCoordOrder(e.target.value as CsvCoordOrder)}
                    className="w-full px-2.5 py-2 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                  >
                    {csvCrsSource === 'wgs84' || activeCRS.units === 'deg' ? (
                      <>
                        <option value="yxz">Label, Latitude (Y), Longitude (X), Elevation</option>
                        <option value="xyz">Label, Longitude (X), Latitude (Y), Elevation</option>
                      </>
                    ) : (
                      <>
                        <option value="xyz">Label, Easting (X), Northing (Y), Elevation (Z) [PENZD]</option>
                        <option value="yxz">Label, Northing (Y), Easting (X), Elevation (Z) [PNEZD]</option>
                      </>
                    )}
                  </select>
                </div>

                <label className="inline-flex items-center gap-2 py-2 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={csvHasHeader}
                    onChange={(e) => setCsvHasHeader(e.target.checked)}
                    className="accent-amber-500"
                  />
                  Skip first row (column headers)
                </label>
              </div>

              {/* Live Coordinate Preview Table */}
              <div className="rounded-md border border-white/10 bg-[#0d1117] overflow-hidden">
                <div className="px-3 py-2 border-b border-white/8 bg-[#11161f] flex items-center justify-between text-[11px] text-slate-400">
                  <span>Parsed Preview (first {Math.min(6, parsedCsvPreview.length)} of {parsedCsvPreview.length} points)</span>
                  <span className="font-mono text-teal-400">
                    {csvCrsSource === 'project' ? `${activeCRS.epsg} · Direct (No Reprojection)` : 'WGS84 -> Project CRS'}
                  </span>
                </div>
                {parsedCsvPreview.length === 0 ? (
                  <div className="p-4 text-center text-slate-400">
                    No valid numeric rows found. Check column order or toggle the header checkbox.
                  </div>
                ) : (
                  <table className="w-full text-left font-mono text-[11px] tabular-nums">
                    <thead className="bg-[#141a23] text-slate-400 border-b border-white/8 font-sans">
                      <tr>
                        <th className="py-1.5 px-3 font-medium">Label</th>
                        <th className="py-1.5 px-3 font-medium">
                          {csvCrsSource === 'wgs84' || activeCRS.units === 'deg' ? 'Lon (X)' : 'Easting (X)'}
                        </th>
                        <th className="py-1.5 px-3 font-medium">
                          {csvCrsSource === 'wgs84' || activeCRS.units === 'deg' ? 'Lat (Y)' : 'Northing (Y)'}
                        </th>
                        <th className="py-1.5 px-3 font-medium">
                          Elevation ({csvElevUnit === 'us-ft' ? 'ftUS' : csvElevUnit})
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/5">
                      {parsedCsvPreview.slice(0, 6).map((row, idx) => (
                        <tr key={`${row.label}-${idx}`}>
                          <td className="py-1.5 px-3 text-slate-100">{row.label}</td>
                          <td className="py-1.5 px-3 text-slate-300">{row.x.toFixed(csvCrsSource === 'wgs84' ? 6 : 3)}</td>
                          <td className="py-1.5 px-3 text-slate-300">{row.y.toFixed(csvCrsSource === 'wgs84' ? 6 : 3)}</td>
                          <td className="py-1.5 px-3 text-teal-400">{row.z.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            </div>

            <div className="px-5 py-3.5 border-t border-white/8 bg-[#11161f] flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={() => setPendingCsv(null)}
                className="px-3.5 py-1.5 rounded text-xs text-slate-400 hover:text-white transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={parsedCsvPreview.length === 0}
                onClick={handleConfirmCsvImport}
                className="px-4 py-1.5 rounded bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-xs font-semibold text-slate-950 whitespace-nowrap transition-colors"
              >
                Import {parsedCsvPreview.length} {parsedCsvPreview.length === 1 ? 'GCP' : 'GCPs'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
