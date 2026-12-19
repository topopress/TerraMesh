import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  Layers,
  MapPin,
  Minus,
  Play,
  Plus,
  RotateCcw,
} from 'lucide-react';
import type {
  ContourLine,
  CRSDefinition,
  DroneImage,
  GroundControlPoint,
  LocalSiteCalibration,
  TerrainDataset,
  UnitSystem,
} from '../types/photogrammetry';
import { localToWGS84, METERS_TO_US_FT, projectWGS84ToCRS } from '../lib/geospatial/crsDatabase';
import { sampleTerrainElevation } from '../lib/geospatial/terrainEngine';
import {
  exportOrthomosaicToGeoTIFF,
  exportOrthomosaicToJpgAndJgw,
  renderTransparentOrthomosaicCanvas,
} from '../lib/exporters/geotiffExporter';
import { triggerFileDownload } from '../lib/exporters/orthoExporter';

interface OrthomosaicViewProps {
  terrain: TerrainDataset;
  images: DroneImage[];
  gcps: GroundControlPoint[];
  contours: ContourLine[];
  activeCRS: CRSDefinition;
  siteCalibration: LocalSiteCalibration;
  unitSystem: UnitSystem;
  step3Complete: boolean;
  onRunStep3Now: () => void;
}

export const OrthomosaicView: React.FC<OrthomosaicViewProps> = ({
  terrain,
  images,
  gcps,
  contours,
  activeCRS,
  siteCalibration,
  unitSystem,
  step3Complete,
  onRunStep3Now,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [layerMode, setLayerMode] = useState<'rgb' | 'dsm' | 'hillshade'>('rgb');
  const [showContours, setShowContours] = useState(true);
  const [showGcps, setShowGcps] = useState(true);
  const [transparentMask, setTransparentMask] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 });
  const [cursorLocal, setCursorLocal] = useState<{ x: number; z: number } | null>(null);
  const [exportStatus, setExportStatus] = useState<string | null>(null);

  const baseRaster = useMemo(() => {
    const rw = terrain.orthoWidth ?? 1120;
    const rh =
      terrain.orthoHeight ??
      Math.max(256, Math.min(1440, Math.round((rw * terrain.depthM) / Math.max(1, terrain.widthM))));
    return renderTransparentOrthomosaicCanvas(terrain, layerMode, rw, rh, {
      transparentOutside: transparentMask,
      opaqueBackgroundHex: '#0a0e14',
      images,
    });
  }, [terrain, layerMode, transparentMask, images]);

  useEffect(() => {
    if (!step3Complete) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = '#0a0e14';
    ctx.fillRect(0, 0, w, h);

    const aspect = baseRaster.width / baseRaster.height;
    let drawW = w * 0.92;
    let drawH = drawW / aspect;
    if (drawH > h * 0.9) {
      drawH = h * 0.9;
      drawW = drawH * aspect;
    }
    drawW *= zoom;
    drawH *= zoom;

    const originX = (w - drawW) / 2 + pan.x;
    const originY = (h - drawH) / 2 + pan.y;

    // Subtle transparency checkerboard behind the GeoTIFF extent so alpha transparency is unmistakable
    if (transparentMask) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(originX, originY, drawW, drawH);
      ctx.clip();
      const tile = 14;
      for (let y = originY; y < originY + drawH; y += tile) {
        for (let x = originX; x < originX + drawW; x += tile) {
          const even = (Math.floor((x - originX) / tile) + Math.floor((y - originY) / tile)) % 2 === 0;
          ctx.fillStyle = even ? '#131922' : '#1b2330';
          ctx.fillRect(x, y, tile, tile);
        }
      }
      ctx.restore();
    }

    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(baseRaster, originX, originY, drawW, drawH);

    ctx.strokeStyle = 'rgba(255,255,255,0.16)';
    ctx.lineWidth = 1;
    ctx.strokeRect(originX, originY, drawW, drawH);

    const worldToScreen = (lx: number, lz: number) => ({
      sx: originX + ((lx + terrain.widthM / 2) / terrain.widthM) * drawW,
      sy: originY + ((lz + terrain.depthM / 2) / terrain.depthM) * drawH,
    });

    if (showContours) {
      for (const c of contours) {
        if (c.points.length < 2) continue;
        ctx.beginPath();
        const first = worldToScreen(c.points[0].x, c.points[0].z);
        ctx.moveTo(first.sx, first.sy);
        for (let i = 1; i < c.points.length; i++) {
          const p = worldToScreen(c.points[i].x, c.points[i].z);
          ctx.lineTo(p.sx, p.sy);
        }
        ctx.strokeStyle = c.isMajor ? 'rgba(245, 158, 11, 0.92)' : 'rgba(241, 245, 249, 0.36)';
        ctx.lineWidth = c.isMajor ? 1.6 : 0.85;
        ctx.stroke();

        if (c.isMajor && c.points.length >= 10) {
          const mid = c.points[Math.floor(c.points.length / 2)];
          const mp = worldToScreen(mid.x, mid.z);
          const elevDisp =
            unitSystem === 'us_ft'
              ? `${(c.elevationM * METERS_TO_US_FT).toFixed(0)}'`
              : `${c.elevationM.toFixed(0)}m`;
          ctx.font = '600 10px "IBM Plex Mono", monospace';
          ctx.fillStyle = 'rgba(13, 17, 23, 0.85)';
          ctx.fillRect(mp.sx - 18, mp.sy - 7, 36, 13);
          ctx.fillStyle = '#fbbf24';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(elevDisp, mp.sx, mp.sy);
        }
      }
    }

    if (showGcps) {
      for (const gcp of gcps) {
        const sp = worldToScreen(gcp.localX, gcp.localZ);
        const col = gcp.type === 'checkpoint' ? '#a78bfa' : '#14b8a6';
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 6.5, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(13, 17, 23, 0.85)';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = col;
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(sp.sx - 9, sp.sy);
        ctx.lineTo(sp.sx + 9, sp.sy);
        ctx.moveTo(sp.sx, sp.sy - 9);
        ctx.lineTo(sp.sx, sp.sy + 9);
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = col;
        ctx.stroke();

        ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        const tw = ctx.measureText(gcp.label).width;
        ctx.fillStyle = 'rgba(13, 17, 23, 0.88)';
        ctx.fillRect(sp.sx + 10, sp.sy - 9, tw + 10, 18);
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(gcp.label, sp.sx + 15, sp.sy);
      }
    }
  }, [step3Complete, baseRaster, contours, gcps, showContours, showGcps, transparentMask, zoom, pan, terrain, unitSystem]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (dragging) {
      setPan({
        x: dragStartRef.current.panX + (e.clientX - dragStartRef.current.x),
        y: dragStartRef.current.panY + (e.clientY - dragStartRef.current.y),
      });
      return;
    }

    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;

    const aspect = baseRaster.width / baseRaster.height;
    let drawW = canvas.width * 0.92;
    let drawH = drawW / aspect;
    if (drawH > canvas.height * 0.9) {
      drawH = canvas.height * 0.9;
      drawW = drawH * aspect;
    }
    drawW *= zoom;
    drawH *= zoom;
    const originX = (canvas.width - drawW) / 2 + pan.x;
    const originY = (canvas.height - drawH) / 2 + pan.y;

    const u = (cx - originX) / drawW;
    const v = (cy - originY) / drawH;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1) {
      setCursorLocal({
        x: -terrain.widthM / 2 + u * terrain.widthM,
        z: -terrain.depthM / 2 + v * terrain.depthM,
      });
    } else {
      setCursorLocal(null);
    }
  };

  const cursorCRS = useMemo(() => {
    const lx = cursorLocal?.x ?? 0;
    const lz = cursorLocal?.z ?? 0;
    const ly = sampleTerrainElevation(terrain, lx, lz);
    const wgs = localToWGS84(lx, ly, lz, terrain.originLat, terrain.originLon, terrain.baseElevationM);
    return projectWGS84ToCRS(wgs.lat, wgs.lon, wgs.elevationM, activeCRS, siteCalibration);
  }, [cursorLocal, terrain, activeCRS, siteCalibration]);

  const handleExportGeoTIFF = () => {
    setExportStatus('Building RGBA GeoTIFF...');
    window.setTimeout(() => {
      try {
        const blob = exportOrthomosaicToGeoTIFF(
          terrain,
          activeCRS,
          layerMode,
          siteCalibration,
          images
        );
        const slug = layerMode === 'rgb' ? 'orthomosaic_transparent' : layerMode;
        triggerFileDownload(blob, `terramesh_${slug}_${activeCRS.epsg.replace(':', '_')}.tif`);
      } finally {
        setExportStatus(null);
      }
    }, 30);
  };

  const handleExportJpgJgw = async () => {
    setExportStatus('Exporting JPG + JGW...');
    try {
      const { jpgBlob, jgwText } = await exportOrthomosaicToJpgAndJgw(
        terrain,
        activeCRS,
        layerMode,
        siteCalibration,
        images
      );
      const slug = layerMode === 'rgb' ? 'orthomosaic' : layerMode;
      triggerFileDownload(jpgBlob, `terramesh_${slug}.jpg`);
      window.setTimeout(() => {
        triggerFileDownload(new Blob([jgwText], { type: 'text/plain' }), `terramesh_${slug}.jgw`);
      }, 280);
    } finally {
      setExportStatus(null);
    }
  };

  if (!step3Complete) {
    return (
      <div className="flex flex-col items-center justify-center w-full h-full bg-[#0d1117] p-6 text-center">
        <div className="max-w-md p-6 rounded-lg border border-white/10 bg-[#141a23] space-y-3">
          <h2 className="text-sm font-semibold text-slate-100">
            Step 3 (DSM &amp; Orthomosaic) Not Processed Yet
          </h2>
          <p className="text-xs text-slate-400 leading-relaxed">
            Run Step 3 in the bottom Processing Bar to generate the transparent RGBA GeoTIFF orthomosaic, Digital Surface Model (DSM), and contour lines.
          </p>
          <button
            onClick={onRunStep3Now}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold transition-colors"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Run Step 3 Now
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col w-full h-full bg-[#0d1117]">
      {/* Mosaic Editor Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 border-b border-white/8 bg-[#141a23]">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-0.5 rounded bg-[#0d1117]">
            {(
              [
                { id: 'rgb', label: 'Orthomosaic' },
                { id: 'dsm', label: 'DSM Elevation' },
                { id: 'hillshade', label: 'Hillshade' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                onClick={() => setLayerMode(opt.id)}
                className={`px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                  layerMode === opt.id
                    ? 'bg-amber-500 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <button
            onClick={() => setTransparentMask((v) => !v)}
            className={`px-2.5 py-1 rounded text-xs font-medium border transition-colors whitespace-nowrap ${
              transparentMask
                ? 'border-teal-500/40 bg-teal-500/10 text-teal-300'
                : 'border-white/10 text-slate-400 hover:text-slate-200'
            }`}
          >
            Alpha Transparency
          </button>

          <button
            onClick={() => setShowContours((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium border transition-colors whitespace-nowrap ${
              showContours
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                : 'border-white/10 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            Contours
          </button>

          <button
            onClick={() => setShowGcps((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium border transition-colors whitespace-nowrap ${
              showGcps
                ? 'border-teal-500/40 bg-teal-500/10 text-teal-300'
                : 'border-white/10 text-slate-400 hover:text-slate-200'
            }`}
          >
            <MapPin className="w-3.5 h-3.5" />
            GCPs
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-0.5 bg-[#0d1117] rounded p-0.5 border border-white/8">
            <button
              onClick={() => setZoom((z) => Math.max(0.6, Number((z - 0.25).toFixed(2))))}
              className="p-1 text-slate-300 hover:text-white"
            >
              <Minus className="w-3.5 h-3.5" />
            </button>
            <span className="px-1.5 text-[11px] font-mono text-slate-300 tabular-nums">
              {Math.round(zoom * 100)}%
            </span>
            <button
              onClick={() => setZoom((z) => Math.min(4.5, Number((z + 0.25).toFixed(2))))}
              className="p-1 text-slate-300 hover:text-white"
            >
              <Plus className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
              className="p-1 text-slate-300 hover:text-white"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>

          <button
            onClick={handleExportGeoTIFF}
            disabled={exportStatus !== null}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-teal-600 hover:bg-teal-500 text-white text-xs font-semibold whitespace-nowrap transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            {exportStatus ? exportStatus : 'GeoTIFF (.tif Alpha)'}
          </button>

          <button
            onClick={handleExportJpgJgw}
            disabled={exportStatus !== null}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#1f2937] hover:bg-[#2a384c] text-slate-100 text-xs font-medium whitespace-nowrap transition-colors"
          >
            <Download className="w-3.5 h-3.5" />
            JPG + JGW
          </button>
        </div>
      </div>

      {/* Interactive Map Canvas */}
      <div className="relative flex-1 overflow-hidden">
        <canvas
          ref={canvasRef}
          width={1400}
          height={860}
          onMouseDown={(e) => {
            setDragging(true);
            dragStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
          }}
          onMouseUp={() => setDragging(false)}
          onMouseLeave={() => {
            setDragging(false);
            setCursorLocal(null);
          }}
          onMouseMove={handleMouseMove}
          onWheel={(e) => {
            e.preventDefault();
            const delta = e.deltaY < 0 ? 0.15 : -0.15;
            setZoom((z) => Math.max(0.6, Math.min(5, Number((z + delta).toFixed(2)))));
          }}
          className={`w-full h-full object-contain ${dragging ? 'cursor-grabbing' : 'cursor-crosshair'}`}
        />

        <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
          <div className="pointer-events-auto inline-flex items-center gap-4 px-3 py-1.5 rounded bg-[#141a23]/95 border border-white/10 text-[11px] font-mono tabular-nums">
            <span className="text-amber-400">{activeCRS.epsg}</span>
            <span>E {cursorCRS.easting.toFixed(2)}</span>
            <span>N {cursorCRS.northing.toFixed(2)}</span>
            <span className="text-teal-400">
              Z {cursorCRS.elevation.toFixed(2)} {cursorCRS.unitLabel}
            </span>
          </div>

          {layerMode === 'dsm' && (
            <div className="pointer-events-auto flex items-center gap-2 px-3 py-1.5 rounded bg-[#141a23]/95 border border-white/10 text-[11px] font-mono tabular-nums">
              <span className="text-slate-400">
                {(
                  (terrain.baseElevationM + terrain.minElevM) *
                  (unitSystem === 'us_ft' ? METERS_TO_US_FT : 1)
                ).toFixed(1)}
                {unitSystem === 'us_ft' ? ' ft' : ' m'}
              </span>
              <div
                className="w-28 h-2 rounded-sm"
                style={{
                  background:
                    'linear-gradient(90deg, #1e3a8a 0%, #0d9488 25%, #84a95c 50%, #d99236 75%, #e2e8f0 100%)',
                }}
              />
              <span className="text-slate-200">
                {(
                  (terrain.baseElevationM + terrain.maxElevM) *
                  (unitSystem === 'us_ft' ? METERS_TO_US_FT : 1)
                ).toFixed(1)}
                {unitSystem === 'us_ft' ? ' ft' : ' m'}
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
