import React, { useState } from 'react';
import { Check, Loader2, Play, RefreshCw, SlidersHorizontal, Square } from 'lucide-react';
import type {
  AllProcessingOptions,
  ContourSettings,
  GPUInfo,
  ProcessingStepKey,
  StepCompletion,
  StepSelection,
  UnitSystem,
} from '../types/photogrammetry';
import { ProcessingOptionsModal } from './ProcessingOptionsModal';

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
  processingOptions: AllProcessingOptions;
  onChangeProcessingOptions: (next: AllProcessingOptions) => void;
  contourSettings: ContourSettings;
  onChangeContourSettings: (next: ContourSettings) => void;
  unitSystem: UnitSystem;
  onStartProcessing: () => void;
  onStopProcessing: () => void;
  canReoptimize?: boolean;
  markedGcpCount?: number;
  onReoptimize?: () => void;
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
    title: 'Initial Processing',
    subtitle: 'Keypoints, matching, auto calibration & rematch',
  },
  {
    key: 'step2',
    num: '2',
    title: 'Point Cloud and Mesh',
    subtitle: 'Multi-resolution MVS densification, classification & 3D mesh',
  },
  {
    key: 'step3',
    num: '3',
    title: 'DSM, Orthomosaic & Index',
    subtitle: 'DSM filtering, true orthomosaic & contour lines',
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
  processingOptions,
  onChangeProcessingOptions,
  contourSettings,
  onChangeContourSettings,
  unitSystem,
  onStartProcessing,
  onStopProcessing,
  canReoptimize = false,
  markedGcpCount = 0,
  onReoptimize,
}) => {
  const [optionsOpen, setOptionsOpen] = useState(false);
  const anySelected = selectedSteps.step1 || selectedSteps.step2 || selectedSteps.step3;
  const allSelected = selectedSteps.step1 && selectedSteps.step2 && selectedSteps.step3;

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
            onClick={() => setOptionsOpen(true)}
            title="Configure Processing Options for Steps 1, 2, and 3"
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded text-xs font-medium whitespace-nowrap border transition-colors ${
              optionsOpen
                ? 'border-amber-500/60 bg-amber-500/15 text-amber-200'
                : 'border-white/10 bg-[#18212f] text-slate-300 hover:text-white hover:border-white/20'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            Processing Options
            <span className="font-mono text-[10px] text-slate-400 tabular-nums capitalize">
              ({processingOptions.step2.pointDensity} · {processingOptions.step2.minMatches}v)
            </span>
          </button>

          {canReoptimize && onReoptimize && (
            <button
              type="button"
              disabled={isProcessing}
              onClick={onReoptimize}
              title="Reoptimize Step 1 sparse point cloud and cameras to true survey GCP locations"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs font-semibold whitespace-nowrap bg-teal-600 hover:bg-teal-500 disabled:opacity-40 text-white transition-colors"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Reoptimize ({markedGcpCount} GCP{markedGcpCount === 1 ? '' : 's'})
            </button>
          )}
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

      <ProcessingOptionsModal
        open={optionsOpen}
        onClose={() => setOptionsOpen(false)}
        options={processingOptions}
        onChangeOptions={onChangeProcessingOptions}
        contourSettings={contourSettings}
        onChangeContourSettings={onChangeContourSettings}
        unitSystem={unitSystem}
      />
    </footer>
  );
};

