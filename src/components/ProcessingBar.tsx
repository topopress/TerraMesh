import React, { useState } from 'react';
import { Check, Loader2, Play, RotateCcw, SlidersHorizontal, Square, X } from 'lucide-react';
import type {
  DenseCloudOptions,
  GPUInfo,
  ProcessingStepKey,
  StepCompletion,
  StepSelection,
} from '../types/photogrammetry';
import { DEFAULT_DENSE_CLOUD_OPTIONS } from '../types/photogrammetry';

interface ProcessingBarProps {
  selectedSteps: StepSelection;
  onToggleStep: (key: ProcessingStepKey) => void;
  onSelectAllSteps: () => void;
  completedSteps: StepCompletion;
  isProcessing: boolean;
  runningStep: ProcessingStepKey | null;
  progressPct: number;
  statusDetail: string;
  gpuInfo: GPUInfo;
  denseCloudOptions: DenseCloudOptions;
  onChangeDenseCloudOptions: (next: DenseCloudOptions) => void;
  onStartProcessing: () => void;
  onStopProcessing: () => void;
}

const STEP_META: Array<{
  key: ProcessingStepKey;
  num: string;
  title: string;
  subtitle: string;
}> = [
  {
    key: 'step1',
    num: '1',
    title: 'Initial Point Matching',
    subtitle: 'Keypoints, auto calibration & rolling shutter',
  },
  {
    key: 'step2',
    num: '2',
    title: 'Dense Point Cloud & Mesh',
    subtitle: 'MVS densification, multi-view filtering & 3D DSM mesh',
  },
  {
    key: 'step3',
    num: '3',
    title: 'Orthomosaic & Elevation',
    subtitle: 'DSM, transparent GeoTIFF, JPG+JGW & contours',
  },
];

export const ProcessingBar: React.FC<ProcessingBarProps> = ({
  selectedSteps,
  onToggleStep,
  onSelectAllSteps,
  completedSteps,
  isProcessing,
  runningStep,
  progressPct,
  statusDetail,
  gpuInfo,
  denseCloudOptions,
  onChangeDenseCloudOptions,
  onStartProcessing,
  onStopProcessing,
}) => {
  const [optionsOpen, setOptionsOpen] = useState(false);
  const anySelected = selectedSteps.step1 || selectedSteps.step2 || selectedSteps.step3;
  const allSelected = selectedSteps.step1 && selectedSteps.step2 && selectedSteps.step3;

  const updateOpt = <K extends keyof DenseCloudOptions>(key: K, val: DenseCloudOptions[K]) => {
    onChangeDenseCloudOptions({ ...denseCloudOptions, [key]: val });
  };

  return (
    <footer className="relative shrink-0 border-t border-white/10 bg-[#11161f] px-4 py-2.5">
      {/* Live Progress Strip (or completed/info status message) */}
      {isProcessing ? (
        <div className="mb-2.5 space-y-1">
          <div className="flex items-center justify-between text-[11px] font-mono">
            <span className="text-amber-300 truncate">{statusDetail}</span>
            <span className="text-slate-300 tabular-nums shrink-0">{Math.round(progressPct)}%</span>
          </div>
          <div className="w-full h-1.5 rounded-full bg-[#0a0e14] overflow-hidden">
            <div
              className="h-full bg-amber-500 transition-all duration-200"
              style={{ width: `${Math.min(100, progressPct)}%` }}
            />
          </div>
        </div>
      ) : statusDetail ? (
        <div className="mb-2 text-[11px] font-mono text-teal-300 truncate">{statusDetail}</div>
      ) : null}

      <div className="flex flex-wrap items-center justify-between gap-3">
        {/* 3 Step Checkboxes (Pix4Dmapper Processing Bar) */}
        <div className="flex flex-wrap items-center gap-2">
          {STEP_META.map((step) => {
            const checked = selectedSteps[step.key];
            const done = completedSteps[step.key];
            const running = runningStep === step.key;

            return (
              <label
                key={step.key}
                title={step.subtitle}
                className={`inline-flex items-center gap-2.5 px-3 py-1.5 rounded-md border text-xs cursor-pointer select-none transition-colors ${
                  running
                    ? 'border-amber-500 bg-amber-500/15 text-amber-200'
                    : checked
                      ? 'border-white/20 bg-[#18212f] text-slate-100'
                      : 'border-white/8 bg-[#0d1117] text-slate-400 hover:text-slate-200'
                }`}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  disabled={isProcessing}
                  onChange={() => onToggleStep(step.key)}
                  className="accent-amber-500"
                />
                <span className="font-mono text-[11px] text-slate-400">{step.num}.</span>
                <span className="font-medium whitespace-nowrap">{step.title}</span>
                {running ? (
                  <Loader2 className="w-3.5 h-3.5 text-amber-400 animate-spin shrink-0" />
                ) : done ? (
                  <Check className="w-3.5 h-3.5 text-teal-400 shrink-0" />
                ) : null}
              </label>
            );
          })}

          <button
            type="button"
            disabled={isProcessing}
            onClick={onSelectAllSteps}
            className={`px-2.5 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
              allSelected
                ? 'text-teal-300 bg-teal-500/10 border border-teal-500/30'
                : 'text-slate-300 hover:text-white bg-[#18212f] border border-white/10'
            }`}
          >
            Select All 3
          </button>

          <button
            type="button"
            disabled={isProcessing}
            onClick={() => setOptionsOpen((v) => !v)}
            title="Step 2 Point Cloud Densification & Noise Filtering Options"
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded text-xs font-medium whitespace-nowrap border transition-colors ${
              optionsOpen
                ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                : 'border-white/10 bg-[#18212f] text-slate-300 hover:text-white hover:border-white/20'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Processing Options
            <span className="font-mono text-[10px] text-slate-400 tabular-nums">
              ({denseCloudOptions.minMatches}v · {denseCloudOptions.matchingWindow}×
              {denseCloudOptions.matchingWindow})
            </span>
          </button>
        </div>

        {/* Right side: GPU Info & Start/Stop Processing Action */}
        <div className="flex items-center gap-3 shrink-0">
          <span className="hidden xl:inline text-[11px] font-mono text-slate-400 whitespace-nowrap">
            {gpuInfo.backend}
          </span>

          {isProcessing ? (
            <button
              type="button"
              onClick={onStopProcessing}
              className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold whitespace-nowrap transition-colors"
            >
              <Square className="w-3 h-3 fill-current" />
              Cancel
            </button>
          ) : (
            <button
              type="button"
              onClick={() => {
                setOptionsOpen(false);
                onStartProcessing();
              }}
              disabled={!anySelected}
              className="inline-flex items-center gap-1.5 px-5 py-1.5 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed text-slate-950 text-xs font-semibold whitespace-nowrap transition-colors"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              Start
            </button>
          )}
        </div>
      </div>

      {/* Pix4Dmapper-style Step 2 Point Cloud Densification Options Modal */}
      {optionsOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4">
          <div className="w-full max-w-lg rounded-lg border border-white/15 bg-[#121822] shadow-2xl text-slate-100">
            <div className="flex items-center justify-between border-b border-white/10 px-4 py-3">
              <div>
                <h2 className="text-sm font-semibold tracking-tight text-white">
                  Step 2 — Point Cloud Densification Options
                </h2>
                <p className="text-[11px] text-slate-400 mt-0.5">
                  Multi-view depth consistency, oriented patch matching, and 3D noise filtering
                </p>
              </div>
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                className="p-1 rounded text-slate-400 hover:text-white hover:bg-white/5"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-4 space-y-4 text-xs">
              {/* Image Scale + Multiscale */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <label className="block text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    Image Scale
                  </label>
                  <select
                    value={denseCloudOptions.imageScale}
                    onChange={(e) =>
                      updateOpt('imageScale', Number(e.target.value) as 1 | 0.5 | 0.25)
                    }
                    className="w-full rounded border border-white/15 bg-[#0b1018] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                  >
                    <option value={1}>1 (Original — Slow, Highest Detail)</option>
                    <option value={0.5}>1/2 (Half — Default)</option>
                    <option value={0.25}>1/4 (Quarter — Fast, Smoother)</option>
                  </select>
                </div>

                <div className="space-y-1.5">
                  <label className="block text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    Multiscale Pyramid
                  </label>
                  <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0b1018] px-2.5 py-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={denseCloudOptions.multiscale}
                      onChange={(e) => updateOpt('multiscale', e.target.checked)}
                      className="accent-amber-500"
                    />
                    <span className="text-slate-200">Coarse-to-fine matching</span>
                  </label>
                </div>
              </div>

              {/* Minimum Number of Matches (Pix4D Core Noise Control) */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    Minimum Number of Matches
                  </label>
                  <span className="font-mono text-[11px] text-amber-300 tabular-nums">
                    {denseCloudOptions.minMatches} calibrated views
                  </span>
                </div>
                <div className="grid grid-cols-5 gap-1.5">
                  {([2, 3, 4, 5, 6] as const).map((cnt) => {
                    const active = denseCloudOptions.minMatches === cnt;
                    return (
                      <button
                        key={cnt}
                        type="button"
                        onClick={() => updateOpt('minMatches', cnt)}
                        className={`py-1.5 rounded border font-mono text-xs tabular-nums transition-colors ${
                          active
                            ? 'border-amber-500 bg-amber-500/20 text-amber-200 font-semibold'
                            : 'border-white/10 bg-[#0b1018] text-slate-300 hover:border-white/25'
                        }`}
                      >
                        {cnt}
                        {cnt === 3 ? ' *' : ''}
                      </button>
                    );
                  })}
                </div>
                <p className="text-[11px] text-slate-400 leading-relaxed">
                  Every 3D point must be geometrically verified in at least this many overlapping
                  images. Use <span className="text-slate-200 font-mono">3</span> (default) for
                  standard surveys or <span className="text-slate-200 font-mono">4–5</span> to
                  aggressively suppress floating noise.
                </p>
              </div>

              {/* Matching Window Size & Noise Filtering */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <label className="block text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    Matching Window Size
                  </label>
                  <div className="grid grid-cols-2 gap-1.5">
                    {([7, 9] as const).map((win) => (
                      <button
                        key={win}
                        type="button"
                        onClick={() => updateOpt('matchingWindow', win)}
                        className={`py-1.5 px-2 rounded border text-xs font-mono transition-colors ${
                          denseCloudOptions.matchingWindow === win
                            ? 'border-amber-500 bg-amber-500/20 text-amber-200 font-semibold'
                            : 'border-white/10 bg-[#0b1018] text-slate-300 hover:border-white/25'
                        }`}
                      >
                        {win}×{win} {win === 7 ? 'Nadir' : 'Oblique'}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="space-y-1.5">
                  <label className="block text-[11px] font-medium uppercase tracking-wider text-slate-400">
                    3D Noise Filtering (SOR)
                  </label>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(['mild', 'standard', 'strict'] as const).map((lvl) => (
                      <button
                        key={lvl}
                        type="button"
                        onClick={() => updateOpt('noiseFiltering', lvl)}
                        className={`py-1.5 px-2 rounded border text-xs capitalize transition-colors ${
                          denseCloudOptions.noiseFiltering === lvl
                            ? 'border-teal-400 bg-teal-500/20 text-teal-200 font-semibold'
                            : 'border-white/10 bg-[#0b1018] text-slate-300 hover:border-white/25'
                        }`}
                      >
                        {lvl}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-white/10 px-4 py-3 bg-[#0d121a] rounded-b-lg">
              <button
                type="button"
                onClick={() => onChangeDenseCloudOptions({ ...DEFAULT_DENSE_CLOUD_OPTIONS })}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-white/10 text-xs text-slate-300 hover:text-white hover:border-white/25"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset Defaults
              </button>
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                className="px-4 py-1.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}
    </footer>
  );
};
