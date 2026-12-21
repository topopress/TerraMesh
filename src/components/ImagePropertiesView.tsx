import React, { useMemo, useRef, useState } from 'react';
import {
  ArrowUpDown,
  Camera,
  Check,
  CheckCircle2,
  Eye,
  EyeOff,
  Image as ImageIcon,
  Layers,
  Search,
  Upload,
  XCircle,
} from 'lucide-react';
import type {
  CRSDefinition,
  DroneImage,
  LocalSiteCalibration,
  TerrainDataset,
  UnitSystem,
} from '../types/photogrammetry';
import {
  getCRSUnitLabel,
  METERS_TO_US_FT,
  projectWGS84ToCRS,
} from '../lib/geospatial/crsDatabase';

interface ImagePropertiesViewProps {
  images: DroneImage[];
  terrain: TerrainDataset;
  activeCRS: CRSDefinition;
  siteCalibration: LocalSiteCalibration;
  unitSystem: UnitSystem;
  onUpdateImages: (updater: (prev: DroneImage[]) => DroneImage[]) => void;
  onUploadDroneFiles?: (files: FileList) => void;
}

type StatusFilter = 'all' | 'enabled' | 'disabled';
type AltitudeEditMode = 'set' | 'offset';

export const ImagePropertiesView: React.FC<ImagePropertiesViewProps> = ({
  images,
  terrain,
  activeCRS,
  siteCalibration,
  unitSystem,
  onUpdateImages,
  onUploadDroneFiles,
}) => {
  const isFt = unitSystem === 'us_ft';
  const altUnitLabel = isFt ? 'ft' : 'm';
  const toDisplayAlt = (altM: number) => (isFt ? altM * METERS_TO_US_FT : altM);
  const fromDisplayAlt = (val: number) => (isFt ? val / METERS_TO_US_FT : val);

  const [selectedIds, setSelectedIds] = useState<Set<string>>(() => new Set());
  const [lastClickedIdx, setLastClickedIdx] = useState<number | null>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');

  // Batch altitude editor state
  const [altMode, setAltMode] = useState<AltitudeEditMode>('set');
  const [altInput, setAltInput] = useState('');
  const [notice, setNotice] = useState<string | null>(null);

  // Inline altitude editing state (single row)
  const [editingAltId, setEditingAltId] = useState<string | null>(null);
  const [editingAltText, setEditingAltText] = useState('');

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const showNotice = (msg: string) => {
    setNotice(msg);
    window.setTimeout(() => {
      setNotice((cur) => (cur === msg ? null : cur));
    }, 4500);
  };

  // Precompute CRS projection + enabled count + altitude bounds
  const { enabledCount, disabledCount, minAltM, maxAltM } = useMemo(() => {
    let en = 0;
    let dis = 0;
    let minA = Infinity;
    let maxA = -Infinity;
    for (const im of images) {
      if (im.enabled === false) {
        dis++;
      } else {
        en++;
      }
      if (Number.isFinite(im.altitudeM)) {
        if (im.altitudeM < minA) minA = im.altitudeM;
        if (im.altitudeM > maxA) maxA = im.altitudeM;
      }
    }
    return {
      enabledCount: en,
      disabledCount: dis,
      minAltM: Number.isFinite(minA) ? minA : 0,
      maxAltM: Number.isFinite(maxA) ? maxA : 0,
    };
  }, [images]);

  // Filtered view rows
  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return images
      .map((img, originalIndex) => ({
        img,
        originalIndex,
        projected: projectWGS84ToCRS(
          img.lat,
          img.lon,
          img.altitudeM,
          activeCRS,
          siteCalibration
        ),
      }))
      .filter(({ img }) => {
        const isEnabled = img.enabled !== false;
        if (statusFilter === 'enabled' && !isEnabled) return false;
        if (statusFilter === 'disabled' && isEnabled) return false;
        if (q && !img.filename.toLowerCase().includes(q) && !img.cameraModel.toLowerCase().includes(q)) {
          return false;
        }
        return true;
      });
  }, [images, searchQuery, statusFilter, activeCRS, siteCalibration]);

  // Clean selected count restricted to images currently present in project
  const validSelectedIds = useMemo(() => {
    const idSet = new Set(images.map((im) => im.id));
    const next = new Set<string>();
    for (const id of selectedIds) {
      if (idSet.has(id)) next.add(id);
    }
    return next;
  }, [images, selectedIds]);

  const selectedCount = validSelectedIds.size;

  const selectedAvgAltDisplay = useMemo(() => {
    if (selectedCount === 0) return null;
    let sum = 0;
    let cnt = 0;
    for (const im of images) {
      if (validSelectedIds.has(im.id)) {
        sum += im.altitudeM;
        cnt++;
      }
    }
    return cnt > 0 ? toDisplayAlt(sum / cnt) : null;
  }, [images, validSelectedIds, selectedCount, isFt]);

  // Row selection handler (Click, Shift+Click range, Ctrl/Cmd+Click toggle)
  const handleRowClick = (
    e: React.MouseEvent,
    rowIndex: number,
    imgId: string
  ) => {
    // Ignore clicks coming from interactive controls inside the row
    const target = e.target as HTMLElement;
    if (target.closest('input, button, label')) return;

    if (e.shiftKey && lastClickedIdx !== null) {
      const start = Math.min(lastClickedIdx, rowIndex);
      const end = Math.max(lastClickedIdx, rowIndex);
      setSelectedIds((prev) => {
        const next = e.ctrlKey || e.metaKey ? new Set(prev) : new Set<string>();
        for (let i = start; i <= end; i++) {
          const r = filteredRows[i];
          if (r) next.add(r.img.id);
        }
        return next;
      });
    } else if (e.ctrlKey || e.metaKey) {
      setSelectedIds((prev) => {
        const next = new Set(prev);
        if (next.has(imgId)) next.delete(imgId);
        else next.add(imgId);
        return next;
      });
      setLastClickedIdx(rowIndex);
    } else {
      setSelectedIds(new Set([imgId]));
      setLastClickedIdx(rowIndex);
    }
  };

  const toggleRowSelectionCheckbox = (imgId: string, rowIndex: number, shiftKey: boolean) => {
    if (shiftKey && lastClickedIdx !== null) {
      const start = Math.min(lastClickedIdx, rowIndex);
      const end = Math.max(lastClickedIdx, rowIndex);
      setSelectedIds((prev) => {
        const next = new Set(prev);
        for (let i = start; i <= end; i++) {
          const r = filteredRows[i];
          if (r) next.add(r.img.id);
        }
        return next;
      });
    } else {
      setSelectedIds((prev) => {
        const next = new Set(prev);
        if (next.has(imgId)) next.delete(imgId);
        else next.add(imgId);
        return next;
      });
    }
    setLastClickedIdx(rowIndex);
  };

  // Selection helpers
  const selectAllVisible = () => {
    setSelectedIds(new Set(filteredRows.map((r) => r.img.id)));
  };
  const selectNone = () => {
    setSelectedIds(new Set());
    setLastClickedIdx(null);
  };
  const invertSelection = () => {
    setSelectedIds((prev) => {
      const next = new Set<string>();
      for (const r of filteredRows) {
        if (!prev.has(r.img.id)) next.add(r.img.id);
      }
      return next;
    });
  };
  const selectByEnabled = (wantEnabled: boolean) => {
    setSelectedIds(
      new Set(
        filteredRows
          .filter((r) => (r.img.enabled !== false) === wantEnabled)
          .map((r) => r.img.id)
      )
    );
  };

  // Single-image enabled toggle
  const toggleImageEnabled = (imgId: string) => {
    onUpdateImages((prev) =>
      prev.map((im) => {
        if (im.id !== imgId) return im;
        const nextEnabled = im.enabled === false ? true : false;
        return {
          ...im,
          enabled: nextEnabled,
          calibrated: nextEnabled ? im.calibrated : false,
        };
      })
    );
  };

  // Batch enable / disable selected images
  const applyBatchEnabled = (nextEnabled: boolean) => {
    if (selectedCount === 0) return;
    onUpdateImages((prev) =>
      prev.map((im) => {
        if (!validSelectedIds.has(im.id)) return im;
        return {
          ...im,
          enabled: nextEnabled,
          calibrated: nextEnabled ? im.calibrated : false,
        };
      })
    );
    showNotice(
      `${nextEnabled ? 'Enabled' : 'Disabled'} ${selectedCount} selected image${selectedCount === 1 ? '' : 's'}.`
    );
  };

  // Batch altitude update (Set Exact or Shift +/- deltaZ)
  const applyBatchAltitude = () => {
    if (selectedCount === 0) return;
    const parsed = Number.parseFloat(altInput.trim());
    if (!Number.isFinite(parsed)) {
      showNotice('Enter a valid numeric altitude value.');
      return;
    }

    const deltaOrTargetM = fromDisplayAlt(parsed);
    const baseElevM = terrain.baseElevationM;

    onUpdateImages((prev) =>
      prev.map((im) => {
        if (!validSelectedIds.has(im.id)) return im;
        const nextAltM =
          altMode === 'set' ? deltaOrTargetM : im.altitudeM + deltaOrTargetM;
        const deltaM = nextAltM - im.altitudeM;
        return {
          ...im,
          altitudeM: Number(nextAltM.toFixed(4)),
          localY: Number((nextAltM - baseElevM).toFixed(4)),
          relativeAltitudeM:
            im.relativeAltitudeM !== undefined
              ? Number((im.relativeAltitudeM + deltaM).toFixed(4))
              : undefined,
        };
      })
    );

    if (altMode === 'set') {
      showNotice(
        `Set altitude to ${parsed.toFixed(2)} ${altUnitLabel} on ${selectedCount} image${selectedCount === 1 ? '' : 's'}.`
      );
    } else {
      const sign = parsed >= 0 ? '+' : '';
      showNotice(
        `Shifted altitude by ${sign}${parsed.toFixed(2)} ${altUnitLabel} on ${selectedCount} image${selectedCount === 1 ? '' : 's'}.`
      );
    }
  };

  // Commit single-row inline altitude edit
  const commitInlineAltitude = (imgId: string) => {
    const parsed = Number.parseFloat(editingAltText.trim());
    setEditingAltId(null);
    if (!Number.isFinite(parsed)) return;

    const nextAltM = fromDisplayAlt(parsed);
    const baseElevM = terrain.baseElevationM;

    onUpdateImages((prev) =>
      prev.map((im) => {
        if (im.id !== imgId) return im;
        const deltaM = nextAltM - im.altitudeM;
        return {
          ...im,
          altitudeM: Number(nextAltM.toFixed(4)),
          localY: Number((nextAltM - baseElevM).toFixed(4)),
          relativeAltitudeM:
            im.relativeAltitudeM !== undefined
              ? Number((im.relativeAltitudeM + deltaM).toFixed(4))
              : undefined,
        };
      })
    );
  };

  const coordUnitLabel = getCRSUnitLabel(activeCRS);
  const allVisibleSelected =
    filteredRows.length > 0 &&
    filteredRows.every((r) => validSelectedIds.has(r.img.id));

  return (
    <div className="w-full h-full flex flex-col bg-[#0d1117] text-slate-100 overflow-hidden">
      {/* Header & KPI Strip */}
      <div className="shrink-0 px-5 py-3.5 border-b border-white/8 bg-[#121821] flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-9 h-9 rounded-lg bg-amber-500/12 border border-amber-500/25 flex items-center justify-center shrink-0">
            <Camera className="w-4.5 h-4.5 text-amber-400" />
          </div>
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-slate-100 tracking-tight">
              Image Properties Editor
            </h2>
            <p className="text-[11px] text-slate-400 truncate">
              Enable or disable photos, or highlight multiple rows (Click, Shift+Click, Ctrl+Click) to batch-edit image altitude.
            </p>
          </div>
        </div>

        {/* KPI Metrics */}
        <div className="flex items-center gap-5 text-xs">
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-500">Images</div>
            <div className="font-mono font-semibold text-slate-100 tabular-nums">
              {enabledCount}
              <span className="text-slate-500 font-normal"> / {images.length} enabled</span>
            </div>
          </div>
          <div className="h-6 w-px bg-white/10" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-500">Disabled</div>
            <div
              className={`font-mono font-semibold tabular-nums ${
                disabledCount > 0 ? 'text-rose-400' : 'text-slate-400'
              }`}
            >
              {disabledCount}
            </div>
          </div>
          <div className="h-6 w-px bg-white/10" />
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-500">
              Altitude Range ({altUnitLabel})
            </div>
            <div className="font-mono font-semibold text-teal-300 tabular-nums">
              {images.length > 0
                ? `${toDisplayAlt(minAltM).toFixed(1)} – ${toDisplayAlt(maxAltM).toFixed(1)}`
                : '—'}
            </div>
          </div>

          {onUploadDroneFiles && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/tiff"
                multiple
                className="hidden"
                onChange={(e) => {
                  if (e.target.files && e.target.files.length > 0) {
                    onUploadDroneFiles(e.target.files);
                    e.target.value = '';
                  }
                }}
              />
              <button
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#1f2937] hover:bg-[#2a384c] text-slate-100 text-xs font-medium transition-colors"
              >
                <Upload className="w-3.5 h-3.5 text-amber-400" />
                Add Images
              </button>
            </>
          )}
        </div>
      </div>

      {/* Batch Operations & Selection Toolbar */}
      <div className="shrink-0 px-5 py-2.5 border-b border-white/8 bg-[#10151e] flex flex-wrap items-center justify-between gap-3">
        {/* Left: Search, Status Filter, Selection Helpers */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter filename..."
              className="pl-8 pr-2.5 py-1.5 w-44 rounded-md bg-[#0b0f15] border border-white/10 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-400/60"
            />
          </div>

          <div className="inline-flex rounded-md bg-[#0b0f15] border border-white/10 p-0.5 text-[11px]">
            {(
              [
                { id: 'all', label: `All (${images.length})` },
                { id: 'enabled', label: `Enabled (${enabledCount})` },
                { id: 'disabled', label: `Disabled (${disabledCount})` },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                onClick={() => setStatusFilter(opt.id)}
                className={`px-2.5 py-1 rounded transition-colors ${
                  statusFilter === opt.id
                    ? 'bg-amber-500/20 text-amber-300 font-medium'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="h-5 w-px bg-white/10 mx-0.5" />

          <div className="flex items-center gap-1 text-[11px]">
            <span className="text-slate-500 mr-1">Select:</span>
            <button
              onClick={selectAllVisible}
              className="px-2 py-1 rounded bg-[#18212f] hover:bg-[#233044] text-slate-200 transition-colors"
            >
              All
            </button>
            <button
              onClick={selectNone}
              className="px-2 py-1 rounded bg-[#18212f] hover:bg-[#233044] text-slate-200 transition-colors"
            >
              None
            </button>
            <button
              onClick={invertSelection}
              className="px-2 py-1 rounded bg-[#18212f] hover:bg-[#233044] text-slate-200 transition-colors"
            >
              Invert
            </button>
            <button
              onClick={() => selectByEnabled(true)}
              className="px-2 py-1 rounded bg-[#18212f] hover:bg-[#233044] text-teal-300 transition-colors"
            >
              Enabled
            </button>
            <button
              onClick={() => selectByEnabled(false)}
              className="px-2 py-1 rounded bg-[#18212f] hover:bg-[#233044] text-rose-300 transition-colors"
            >
              Disabled
            </button>
          </div>
        </div>

        {/* Right: Batch Enable/Disable + Batch Altitude Editor */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="px-2.5 py-1 rounded bg-amber-500/12 border border-amber-500/25 text-[11px] font-mono text-amber-300 tabular-nums">
            {selectedCount} highlighted
          </div>

          <button
            onClick={() => applyBatchEnabled(true)}
            disabled={selectedCount === 0}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-teal-500/15 hover:bg-teal-500/25 disabled:opacity-40 disabled:cursor-not-allowed border border-teal-500/30 text-teal-300 text-xs font-medium transition-colors"
            title="Enable all highlighted images"
          >
            <Eye className="w-3.5 h-3.5" />
            Enable
          </button>

          <button
            onClick={() => applyBatchEnabled(false)}
            disabled={selectedCount === 0}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md bg-rose-500/15 hover:bg-rose-500/25 disabled:opacity-40 disabled:cursor-not-allowed border border-rose-500/30 text-rose-300 text-xs font-medium transition-colors"
            title="Disable all highlighted images (excluded from Steps 1–3 & Reoptimize)"
          >
            <EyeOff className="w-3.5 h-3.5" />
            Disable
          </button>

          <div className="h-5 w-px bg-white/10 mx-0.5" />

          {/* Batch Altitude Control */}
          <div className="flex items-center gap-1.5 bg-[#0b0f15] border border-white/12 rounded-md p-1">
            <div className="inline-flex rounded bg-[#141c27] p-0.5 text-[11px]">
              <button
                onClick={() => setAltMode('set')}
                className={`px-2 py-1 rounded transition-colors ${
                  altMode === 'set'
                    ? 'bg-amber-500 text-slate-950 font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
                title="Set exact altitude for all highlighted images"
              >
                Set Z
              </button>
              <button
                onClick={() => setAltMode('offset')}
                className={`px-2 py-1 rounded transition-colors ${
                  altMode === 'offset'
                    ? 'bg-amber-500 text-slate-950 font-semibold'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
                title="Add or subtract an altitude offset (±ΔZ) for all highlighted images"
              >
                Shift ±ΔZ
              </button>
            </div>

            <div className="relative flex items-center">
              <input
                type="number"
                step="any"
                value={altInput}
                onChange={(e) => setAltInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') applyBatchAltitude();
                }}
                placeholder={
                  altMode === 'set'
                    ? selectedAvgAltDisplay !== null
                      ? selectedAvgAltDisplay.toFixed(2)
                      : `Altitude`
                    : `± Offset`
                }
                className="w-28 pl-2 pr-7 py-1 rounded bg-[#141c27] border border-white/10 text-xs font-mono text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-400/70 tabular-nums"
              />
              <span className="absolute right-2 text-[10px] font-mono text-slate-400 pointer-events-none">
                {altUnitLabel}
              </span>
            </div>

            <button
              onClick={applyBatchAltitude}
              disabled={selectedCount === 0 || altInput.trim() === ''}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-amber-500 hover:bg-amber-400 disabled:bg-slate-700 disabled:text-slate-500 text-slate-950 text-xs font-semibold transition-colors whitespace-nowrap"
            >
              <ArrowUpDown className="w-3.5 h-3.5" />
              Apply ({selectedCount})
            </button>
          </div>
        </div>
      </div>

      {/* Confirmation Notice Banner */}
      {notice && (
        <div className="shrink-0 px-5 py-2 bg-teal-500/12 border-b border-teal-500/25 flex items-center justify-between text-xs text-teal-200">
          <span className="inline-flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-teal-400 shrink-0" />
            {notice}
          </span>
          <span className="text-[11px] text-teal-300/80">
            Re-run Step 1 or Reoptimize to apply updated image selection & altitudes to the 3D model.
          </span>
        </div>
      )}

      {/* Main Scrollable Image Table */}
      <div className="flex-1 min-h-0 overflow-auto">
        {images.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center p-8 text-slate-400">
            <ImageIcon className="w-10 h-10 text-slate-600 mb-3" />
            <div className="text-sm font-medium text-slate-200">No images in this project yet</div>
            <p className="text-xs text-slate-500 mt-1 max-w-md">
              Add drone photographs using the button above to inspect coordinates, toggle image participation, or batch-adjust image altitudes.
            </p>
          </div>
        ) : (
          <table className="w-full border-collapse text-xs select-none">
            <thead className="sticky top-0 z-10 bg-[#141a23] border-b border-white/10 text-[11px] text-slate-400">
              <tr>
                <th className="w-10 py-2.5 pl-4 pr-2 text-left">
                  <input
                    type="checkbox"
                    checked={allVisibleSelected}
                    onChange={(e) => (e.target.checked ? selectAllVisible() : selectNone())}
                    className="accent-amber-500 cursor-pointer"
                    title="Highlight all visible rows"
                  />
                </th>
                <th className="w-20 py-2.5 px-2 text-center font-semibold">Enabled</th>
                <th className="py-2.5 px-3 text-left font-semibold">Image</th>
                <th className="w-28 py-2.5 px-2 text-left font-semibold">Status</th>
                <th className="py-2.5 px-3 text-right font-semibold">
                  {activeCRS.units === 'deg' ? 'Longitude (°)' : `Easting (${coordUnitLabel})`}
                </th>
                <th className="py-2.5 px-3 text-right font-semibold">
                  {activeCRS.units === 'deg' ? 'Latitude (°)' : `Northing (${coordUnitLabel})`}
                </th>
                <th className="w-36 py-2.5 px-3 text-right font-semibold text-amber-300">
                  Altitude ({altUnitLabel})
                </th>
                <th className="py-2.5 px-3 text-right font-semibold">Omega / Phi / Kappa (°)</th>
                <th className="w-24 py-2.5 pr-4 pl-2 text-right font-semibold">Keypoints</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/6">
              {filteredRows.map(({ img, projected }, rowIdx) => {
                const isSelected = validSelectedIds.has(img.id);
                const isEnabled = img.enabled !== false;
                const altDisplay = toDisplayAlt(img.altitudeM);
                const isEditingInline = editingAltId === img.id;

                return (
                  <tr
                    key={img.id}
                    onClick={(e) => handleRowClick(e, rowIdx, img.id)}
                    className={`transition-colors cursor-pointer ${
                      isSelected
                        ? 'bg-amber-500/12 hover:bg-amber-500/18'
                        : 'hover:bg-[#161e2b]'
                    } ${!isEnabled ? 'opacity-55' : ''}`}
                  >
                    {/* Multi-select highlight checkbox */}
                    <td
                      className={`py-2 pl-4 pr-2 border-l-2 ${
                        isSelected ? 'border-l-amber-400' : 'border-l-transparent'
                      }`}
                    >
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={(e) =>
                          toggleRowSelectionCheckbox(
                            img.id,
                            rowIdx,
                            (e.nativeEvent as MouseEvent).shiftKey
                          )
                        }
                        className="accent-amber-500 cursor-pointer"
                      />
                    </td>

                    {/* Enabled toggle checkbox */}
                    <td className="py-2 px-2 text-center">
                      <button
                        type="button"
                        onClick={() => toggleImageEnabled(img.id)}
                        className={`inline-flex items-center justify-center w-6 h-6 rounded border transition-colors ${
                          isEnabled
                            ? 'bg-teal-500/20 border-teal-400/50 text-teal-300 hover:bg-teal-500/30'
                            : 'bg-rose-500/10 border-rose-500/35 text-rose-400 hover:bg-rose-500/20'
                        }`}
                        title={
                          isEnabled
                            ? 'Image is Enabled — click to disable'
                            : 'Image is Disabled — click to enable'
                        }
                      >
                        {isEnabled ? (
                          <Check className="w-3.5 h-3.5" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5" />
                        )}
                      </button>
                    </td>

                    {/* Thumbnail + Filename */}
                    <td className="py-2 px-3">
                      <div className="flex items-center gap-2.5 min-w-0">
                        <div className="w-10 h-7 rounded bg-[#18212f] border border-white/10 overflow-hidden shrink-0 flex items-center justify-center">
                          {img.previewUrl ? (
                            <img
                              src={img.previewUrl}
                              alt={img.filename}
                              className="w-full h-full object-cover"
                              loading="lazy"
                            />
                          ) : (
                            <ImageIcon className="w-3.5 h-3.5 text-slate-500" />
                          )}
                        </div>
                        <div className="min-w-0">
                          <div
                            className={`font-medium truncate ${
                              isEnabled ? 'text-slate-100' : 'text-slate-400 line-through'
                            }`}
                          >
                            {img.filename}
                          </div>
                          <div className="text-[10px] font-mono text-slate-500 truncate">
                            {img.width}×{img.height} · {img.cameraModel}
                          </div>
                        </div>
                      </div>
                    </td>

                    {/* Status */}
                    <td className="py-2 px-2">
                      {!isEnabled ? (
                        <span className="inline-flex items-center gap-1 text-[11px] font-medium text-rose-400">
                          <EyeOff className="w-3 h-3" />
                          Disabled
                        </span>
                      ) : img.calibrated ? (
                        <span className="inline-flex items-center gap-1 text-[11px] font-medium text-teal-400">
                          <CheckCircle2 className="w-3 h-3" />
                          Calibrated
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                          <Layers className="w-3 h-3" />
                          Enabled
                        </span>
                      )}
                    </td>

                    {/* Easting / Longitude */}
                    <td className="py-2 px-3 text-right font-mono text-slate-300 tabular-nums">
                      {activeCRS.units === 'deg'
                        ? img.lon.toFixed(6)
                        : projected.easting.toLocaleString(undefined, {
                            minimumFractionDigits: 2,
                            maximumFractionDigits: 2,
                          })}
                    </td>

                    {/* Northing / Latitude */}
                    <td className="py-2 px-3 text-right font-mono text-slate-300 tabular-nums">
                      {activeCRS.units === 'deg'
                        ? img.lat.toFixed(6)
                        : projected.northing.toLocaleString(undefined, {
                            minimumFractionDigits: 2,
                            maximumFractionDigits: 2,
                          })}
                    </td>

                    {/* Inline-Editable Altitude */}
                    <td className="py-2 px-3 text-right font-mono tabular-nums">
                      {isEditingInline ? (
                        <input
                          type="number"
                          step="any"
                          autoFocus
                          value={editingAltText}
                          onChange={(e) => setEditingAltText(e.target.value)}
                          onBlur={() => commitInlineAltitude(img.id)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') commitInlineAltitude(img.id);
                            if (e.key === 'Escape') setEditingAltId(null);
                          }}
                          className="w-28 px-2 py-0.5 text-right rounded bg-[#0b0f15] border border-amber-400 text-amber-200 text-xs font-mono focus:outline-none"
                        />
                      ) : (
                        <button
                          type="button"
                          onClick={() => {
                            setEditingAltId(img.id);
                            setEditingAltText(altDisplay.toFixed(2));
                          }}
                          title="Click to edit this image's altitude directly"
                          className="px-2 py-0.5 rounded hover:bg-amber-500/15 text-amber-200 hover:text-amber-100 transition-colors"
                        >
                          {altDisplay.toFixed(2)}
                        </button>
                      )}
                    </td>

                    {/* Omega / Phi / Kappa */}
                    <td className="py-2 px-3 text-right font-mono text-[11px] text-slate-400 tabular-nums">
                      {img.omegaDeg.toFixed(1)}° / {img.phiDeg.toFixed(1)}° / {img.kappaDeg.toFixed(1)}°
                    </td>

                    {/* Keypoints */}
                    <td className="py-2 pr-4 pl-2 text-right font-mono text-slate-400 tabular-nums">
                      {isEnabled && img.keypointsCount > 0
                        ? img.keypointsCount.toLocaleString()
                        : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </div>

      {/* Footer Hint Bar */}
      <div className="shrink-0 px-5 py-2 border-t border-white/8 bg-[#121821] flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
        <div>
          Tip: Click any row, hold <span className="text-slate-200 font-mono">Shift+Click</span> to
          highlight a range, or <span className="text-slate-200 font-mono">Ctrl+Click</span> to
          pick specific images, then enter an altitude or ±ΔZ offset and click Apply.
        </div>
        <div className="font-mono text-slate-500">
          CRS: {activeCRS.epsg} · Vertical Unit: {altUnitLabel}
        </div>
      </div>
    </div>
  );
};
