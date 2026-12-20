import React, { useState } from 'react';
import { Layers, Map, RotateCcw, SlidersHorizontal, Sparkles, X } from 'lucide-react';
import type {
  AllProcessingOptions,
  ContourSettings,
  DenseCloudOptions,
  ProcessingStepKey,
  Step1Options,
  Step3Options,
  UnitSystem,
} from '../types/photogrammetry';
import {
  DEFAULT_DENSE_CLOUD_OPTIONS,
  DEFAULT_PROCESSING_OPTIONS,
  DEFAULT_STEP1_OPTIONS,
  DEFAULT_STEP3_OPTIONS,
} from '../types/photogrammetry';
import { METERS_TO_US_FT } from '../lib/geospatial/crsDatabase';

interface ProcessingOptionsModalProps {
  open: boolean;
  onClose: () => void;
  options: AllProcessingOptions;
  onChangeOptions: (next: AllProcessingOptions) => void;
  contourSettings: ContourSettings;
  onChangeContourSettings: (next: ContourSettings) => void;
  unitSystem: UnitSystem;
}

const TABS: Array<{
  key: ProcessingStepKey;
  num: string;
  label: string;
  sublabel: string;
  icon: React.ReactNode;
}> = [
  {
    key: 'step1',
    num: '1.',
    label: 'Initial Processing',
    sublabel: 'Keypoints, Matching & Calibration',
    icon: <Sparkles className="w-4 h-4" />,
  },
  {
    key: 'step2',
    num: '2.',
    label: 'Point Cloud and Mesh',
    sublabel: 'Densification, Classification & Mesh',
    icon: <Layers className="w-4 h-4" />,
  },
  {
    key: 'step3',
    num: '3.',
    label: 'DSM, Orthomosaic & Index',
    sublabel: 'DSM Filtering, Ortho & Contours',
    icon: <Map className="w-4 h-4" />,
  },
];

export const ProcessingOptionsModal: React.FC<ProcessingOptionsModalProps> = ({
  open,
  onClose,
  options,
  onChangeOptions,
  contourSettings,
  onChangeContourSettings,
  unitSystem,
}) => {
  const [activeTab, setActiveTab] = useState<ProcessingStepKey>('step1');
  if (!open) return null;

  const isFt = unitSystem === 'us_ft';
  const unitLabel = isFt ? 'ft' : 'm';
  const toDisplay = (m: number) => (isFt ? m * METERS_TO_US_FT : m);
  const fromDisplay = (v: number) => (isFt ? v / METERS_TO_US_FT : v);

  const updateStep1 = <K extends keyof Step1Options>(key: K, val: Step1Options[K]) => {
    onChangeOptions({ ...options, step1: { ...options.step1, [key]: val } });
  };
  const updateStep2 = <K extends keyof DenseCloudOptions>(key: K, val: DenseCloudOptions[K]) => {
    onChangeOptions({ ...options, step2: { ...options.step2, [key]: val } });
  };
  const updateStep3 = <K extends keyof Step3Options>(key: K, val: Step3Options[K]) => {
    onChangeOptions({ ...options, step3: { ...options.step3, [key]: val } });
  };

  const resetCurrentTab = () => {
    if (activeTab === 'step1') {
      onChangeOptions({ ...options, step1: { ...DEFAULT_STEP1_OPTIONS } });
    } else if (activeTab === 'step2') {
      onChangeOptions({ ...options, step2: { ...DEFAULT_DENSE_CLOUD_OPTIONS } });
    } else {
      onChangeOptions({ ...options, step3: { ...DEFAULT_STEP3_OPTIONS } });
    }
  };

  const s1 = options.step1;
  const s2 = options.step2;
  const s3 = options.step3;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div className="w-full max-w-3xl max-h-[88vh] flex flex-col rounded-lg border border-white/15 bg-[#111722] shadow-2xl text-slate-100 overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-white/10 px-5 py-3.5 bg-[#0e131c]">
          <div className="flex items-center gap-2.5">
            <SlidersHorizontal className="w-4 h-4 text-amber-400" />
            <div>
              <h2 className="text-sm font-semibold tracking-tight text-white">
                Processing Options
              </h2>
              <p className="text-[11px] text-slate-400">
                Configure Initial Processing, Dense Point Cloud & Mesh, and DSM / Orthomosaic / Contours
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1 rounded text-slate-400 hover:text-white hover:bg-white/10"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body: Left Step Navigation + Right Option Form */}
        <div className="flex-1 flex flex-col sm:flex-row min-h-0 overflow-hidden">
          {/* Left Navigation Rail */}
          <nav className="sm:w-56 shrink-0 border-b sm:border-b-0 sm:border-r border-white/10 bg-[#0c1119] p-2.5 flex sm:flex-col gap-1.5 overflow-x-auto">
            {TABS.map((tab) => {
              const active = activeTab === tab.key;
              return (
                <button
                  key={tab.key}
                  type="button"
                  onClick={() => setActiveTab(tab.key)}
                  className={`flex items-start gap-2.5 px-3 py-2.5 rounded-md text-left transition-colors shrink-0 sm:shrink ${
                    active
                      ? 'bg-amber-500/15 border border-amber-500/50 text-amber-200'
                      : 'border border-transparent text-slate-400 hover:text-slate-200 hover:bg-white/5'
                  }`}
                >
                  <span className={`mt-0.5 ${active ? 'text-amber-400' : 'text-slate-500'}`}>
                    {tab.icon}
                  </span>
                  <div className="min-w-0">
                    <div className="text-xs font-semibold leading-tight">
                      {tab.num} {tab.label}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5 leading-snug hidden sm:block">
                      {tab.sublabel}
                    </div>
                  </div>
                </button>
              );
            })}
          </nav>

          {/* Right Form Scrollable Pane */}
          <div className="flex-1 overflow-y-auto p-5 space-y-5 text-xs">
            {/* ==================== STEP 1 ==================== */}
            {activeTab === 'step1' && (
              <>
                <section className="space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400 border-b border-white/10 pb-1.5">
                    General — Keypoints Image Scale
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Extraction Scale
                      </label>
                      <select
                        value={s1.keypointsImageScale}
                        onChange={(e) =>
                          updateStep1(
                            'keypointsImageScale',
                            Number(e.target.value) as 2 | 1 | 0.5 | 0.25
                          )
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value={2}>2 (Double — Low-Res / Blurry Photos)</option>
                        <option value={1}>1 (Full — Default, Highest Tie Density)</option>
                        <option value={0.5}>1/2 (Half — Rapid)</option>
                        <option value={0.25}>1/4 (Quarter — Ultra Rapid)</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Targeted Number of Keypoints
                      </label>
                      <div className="flex items-center gap-2">
                        <select
                          value={s1.targetedKeypointsMode}
                          onChange={(e) =>
                            updateStep1(
                              'targetedKeypointsMode',
                              e.target.value as 'automatic' | 'custom'
                            )
                          }
                          className="rounded border border-white/15 bg-[#0a0f17] px-2 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                        >
                          <option value="automatic">Automatic</option>
                          <option value="custom">Custom</option>
                        </select>
                        {s1.targetedKeypointsMode === 'custom' && (
                          <input
                            type="number"
                            min={1000}
                            max={20000}
                            step={1000}
                            value={s1.targetedKeypointsCount}
                            onChange={(e) =>
                              updateStep1(
                                'targetedKeypointsCount',
                                Math.max(800, Math.min(20000, Number(e.target.value) || 4000))
                              )
                            }
                            className="w-24 rounded border border-white/15 bg-[#0a0f17] px-2 py-1.5 text-xs font-mono text-slate-100 focus:border-amber-500 focus:outline-none"
                          />
                        )}
                      </div>
                    </div>
                  </div>
                </section>

                <section className="space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400 border-b border-white/10 pb-1.5">
                    Matching — Image Pairs
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Matching Strategy
                      </label>
                      <select
                        value={s1.matchingPairsMode}
                        onChange={(e) =>
                          updateStep1(
                            'matchingPairsMode',
                            e.target.value as 'aerial_grid' | 'free_flight' | 'exhaustive'
                          )
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value="aerial_grid">Aerial Grid or Corridor (Default)</option>
                        <option value="free_flight">Free Flight or Terrestrial (Wider Search)</option>
                        <option value="exhaustive">Exhaustive (Match All Pairs)</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Geometric Verification
                      </label>
                      <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-2.5 py-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={s1.geometricallyVerifiedMatching}
                          onChange={(e) =>
                            updateStep1('geometricallyVerifiedMatching', e.target.checked)
                          }
                          className="accent-amber-500"
                        />
                        <span className="text-slate-200">
                          Geometrically Verified Matching (F-Matrix RANSAC)
                        </span>
                      </label>
                    </div>
                  </div>
                </section>

                <section className="space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400 border-b border-white/10 pb-1.5">
                    Calibration — Bundle Block Adjustment & Rematch
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Calibration Method
                      </label>
                      <select
                        value={s1.calibrationMethod}
                        onChange={(e) =>
                          updateStep1(
                            'calibrationMethod',
                            e.target.value as 'standard' | 'alternative' | 'accurate_geo'
                          )
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value="standard">Standard (Balanced)</option>
                        <option value="alternative">Alternative (Flat / Agriculture / Forest)</option>
                        <option value="accurate_geo">Accurate Geolocation & Orientation (RTK/PPK)</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Rematch (Pass 2 Epipolar Densification)
                      </label>
                      <select
                        value={s1.rematch}
                        onChange={(e) =>
                          updateStep1('rematch', e.target.value as 'auto' | 'custom' | 'disabled')
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value="auto">Automatic (Recommended — 5×–15× Tie Points)</option>
                        <option value="custom">Custom (Always Force Rematch)</option>
                        <option value="disabled">Disabled (Pass 1 Only)</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Internal Parameters Optimization
                      </label>
                      <select
                        value={s1.internalParamsOpt}
                        onChange={(e) =>
                          updateStep1(
                            'internalParamsOpt',
                            e.target.value as 'all' | 'all_prior' | 'leading' | 'none'
                          )
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value="all">All (Focal, Principal Pt, R1/R2)</option>
                        <option value="all_prior">All Prior (Constrained to EXIF Calibration)</option>
                        <option value="leading">Leading (Focal + R1 Only)</option>
                        <option value="none">None (Lock Camera Intrinsics)</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        External Parameters Optimization
                      </label>
                      <select
                        value={s1.externalParamsOpt}
                        onChange={(e) =>
                          updateStep1('externalParamsOpt', e.target.value as 'all' | 'none')
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value="all">All (Optimize Position & Omega/Phi/Kappa)</option>
                        <option value="none">None (Keep Fixed Telemetry Poses)</option>
                      </select>
                    </div>
                  </div>
                </section>
              </>
            )}

            {/* ==================== STEP 2 ==================== */}
            {activeTab === 'step2' && (
              <>
                <section className="space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400 border-b border-white/10 pb-1.5">
                    Point Cloud Densification
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Image Scale
                      </label>
                      <select
                        value={s2.imageScale}
                        onChange={(e) =>
                          updateStep2(
                            'imageScale',
                            Number(e.target.value) as 1 | 0.5 | 0.25 | 0.125
                          )
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value={1}>1 (Original Image Size — Slow, Max Detail)</option>
                        <option value={0.5}>1/2 (Half Image Size — Default)</option>
                        <option value={0.25}>1/4 (Quarter Image Size — Fast)</option>
                        <option value={0.125}>1/8 (Eighth Image Size — Very Fast)</option>
                      </select>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Multiscale Pyramid
                      </label>
                      <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-2.5 py-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={s2.multiscale}
                          onChange={(e) => updateStep2('multiscale', e.target.checked)}
                          className="accent-amber-500"
                        />
                        <span className="text-slate-200">
                          Multiscale (Coarse-to-fine matching)
                        </span>
                      </label>
                    </div>
                  </div>

                  {/* Point Density */}
                  <div className="space-y-1.5">
                    <label className="block text-[11px] text-slate-300 font-medium">
                      Point Density
                    </label>
                    <div className="grid grid-cols-3 gap-2">
                      {(
                        [
                          { id: 'low', label: 'Low (Fast)', desc: '1 pt / 3 px' },
                          { id: 'optimal', label: 'Optimal (Default)', desc: '1 pt / 2 px' },
                          { id: 'high', label: 'High (Slow)', desc: 'Every pixel (1M+)' },
                        ] as const
                      ).map((opt) => (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => updateStep2('pointDensity', opt.id)}
                          className={`px-2.5 py-2 rounded border text-left transition-colors ${
                            s2.pointDensity === opt.id
                              ? 'border-amber-500 bg-amber-500/20 text-amber-200'
                              : 'border-white/10 bg-[#0a0f17] text-slate-300 hover:border-white/25'
                          }`}
                        >
                          <div className="font-semibold text-xs">{opt.label}</div>
                          <div className="text-[10px] text-slate-400 font-mono">{opt.desc}</div>
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Minimum Number of Matches */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <label className="text-[11px] text-slate-300 font-medium">
                        Minimum Number of Matches
                      </label>
                      <span className="font-mono text-[11px] text-amber-300 tabular-nums">
                        {s2.minMatches} calibrated views
                      </span>
                    </div>
                    <div className="grid grid-cols-5 gap-1.5">
                      {([2, 3, 4, 5, 6] as const).map((cnt) => (
                        <button
                          key={cnt}
                          type="button"
                          onClick={() => updateStep2('minMatches', cnt)}
                          className={`py-1.5 rounded border font-mono text-xs tabular-nums transition-colors ${
                            s2.minMatches === cnt
                              ? 'border-amber-500 bg-amber-500/20 text-amber-200 font-semibold'
                              : 'border-white/10 bg-[#0a0f17] text-slate-300 hover:border-white/25'
                          }`}
                        >
                          {cnt}
                          {cnt === 3 ? ' *' : ''}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Matching Window Size
                      </label>
                      <div className="grid grid-cols-2 gap-1.5">
                        {([7, 9] as const).map((win) => (
                          <button
                            key={win}
                            type="button"
                            onClick={() => updateStep2('matchingWindow', win)}
                            className={`py-1.5 px-2 rounded border text-xs font-mono transition-colors ${
                              s2.matchingWindow === win
                                ? 'border-amber-500 bg-amber-500/20 text-amber-200 font-semibold'
                                : 'border-white/10 bg-[#0a0f17] text-slate-300 hover:border-white/25'
                            }`}
                          >
                            {win}×{win} {win === 7 ? 'Nadir' : 'Oblique'}
                          </button>
                        ))}
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        3D Noise Filtering (SOR)
                      </label>
                      <div className="grid grid-cols-3 gap-1.5">
                        {(['mild', 'standard', 'strict'] as const).map((lvl) => (
                          <button
                            key={lvl}
                            type="button"
                            onClick={() => updateStep2('noiseFiltering', lvl)}
                            className={`py-1.5 px-2 rounded border text-xs capitalize transition-colors ${
                              s2.noiseFiltering === lvl
                                ? 'border-teal-400 bg-teal-500/20 text-teal-200 font-semibold'
                                : 'border-white/10 bg-[#0a0f17] text-slate-300 hover:border-white/25'
                            }`}
                          >
                            {lvl}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </section>

                <section className="space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400 border-b border-white/10 pb-1.5">
                    Classification & 3D Textured Mesh
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-3 py-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={s2.classifyPointCloud}
                        onChange={(e) => updateStep2('classifyPointCloud', e.target.checked)}
                        className="accent-amber-500"
                      />
                      <span className="text-slate-200">
                        Classify Point Cloud (Ground / Veg / Building)
                      </span>
                    </label>

                    <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-3 py-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={s2.generateMesh}
                        onChange={(e) => updateStep2('generateMesh', e.target.checked)}
                        className="accent-amber-500"
                      />
                      <span className="text-slate-200">Generate 3D Textured Mesh</span>
                    </label>
                  </div>

                  {s2.generateMesh && (
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Mesh & DSM Grid Resolution
                      </label>
                      <div className="grid grid-cols-3 gap-2">
                        {(['low', 'medium', 'high'] as const).map((res) => (
                          <button
                            key={res}
                            type="button"
                            onClick={() => updateStep2('meshResolution', res)}
                            className={`py-1.5 rounded border text-xs capitalize transition-colors ${
                              s2.meshResolution === res
                                ? 'border-amber-500 bg-amber-500/20 text-amber-200 font-semibold'
                                : 'border-white/10 bg-[#0a0f17] text-slate-300 hover:border-white/25'
                            }`}
                          >
                            {res} Resolution
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                </section>
              </>
            )}

            {/* ==================== STEP 3 ==================== */}
            {activeTab === 'step3' && (
              <>
                <section className="space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400 border-b border-white/10 pb-1.5">
                    Resolution & DSM Generation
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        DSM & Orthomosaic Resolution
                      </label>
                      <div className="flex items-center gap-2">
                        <select
                          value={s3.resolutionMode}
                          onChange={(e) =>
                            updateStep3(
                              'resolutionMode',
                              e.target.value as 'automatic' | 'custom'
                            )
                          }
                          className="flex-1 rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                        >
                          <option value="automatic">Automatic (1× GSD)</option>
                          <option value="custom">Custom (cm/pixel)</option>
                        </select>
                        {s3.resolutionMode === 'custom' && (
                          <div className="flex items-center gap-1">
                            <input
                              type="number"
                              min={0.5}
                              max={50}
                              step={0.5}
                              value={s3.customResolutionCmPx}
                              onChange={(e) =>
                                updateStep3(
                                  'customResolutionCmPx',
                                  Math.max(0.5, Number(e.target.value) || 2.5)
                                )
                              }
                              className="w-20 rounded border border-white/15 bg-[#0a0f17] px-2 py-1.5 text-xs font-mono text-slate-100 focus:border-amber-500 focus:outline-none"
                            />
                            <span className="text-[11px] text-slate-400">cm/px</span>
                          </div>
                        )}
                      </div>
                    </div>

                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        DSM Interpolation Method
                      </label>
                      <select
                        value={s3.dsmMethod}
                        onChange={(e) =>
                          updateStep3('dsmMethod', e.target.value as 'idw' | 'triangulation')
                        }
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs text-slate-100 focus:border-amber-500 focus:outline-none"
                      >
                        <option value="idw">Inverse Distance Weighting (IDW — Default)</option>
                        <option value="triangulation">Triangulation (Faceted Planar)</option>
                      </select>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-3 py-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={s3.dsmNoiseFiltering}
                        onChange={(e) => updateStep3('dsmNoiseFiltering', e.target.checked)}
                        className="accent-amber-500"
                      />
                      <span className="text-slate-200">DSM Noise Filtering (MAD Spike Removal)</span>
                    </label>

                    <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-3 py-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={s3.dsmSurfaceSmoothing}
                        onChange={(e) => updateStep3('dsmSurfaceSmoothing', e.target.checked)}
                        className="accent-amber-500"
                      />
                      <span className="text-slate-200">Surface Smoothing</span>
                    </label>
                  </div>

                  {s3.dsmSurfaceSmoothing && (
                    <div className="space-y-1.5">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Surface Smoothing Type
                      </label>
                      <div className="grid grid-cols-3 gap-2">
                        {(['sharp', 'medium', 'smooth'] as const).map((st) => (
                          <button
                            key={st}
                            type="button"
                            onClick={() => updateStep3('dsmSmoothingType', st)}
                            className={`py-1.5 rounded border text-xs capitalize transition-colors ${
                              s3.dsmSmoothingType === st
                                ? 'border-amber-500 bg-amber-500/20 text-amber-200 font-semibold'
                                : 'border-white/10 bg-[#0a0f17] text-slate-300 hover:border-white/25'
                            }`}
                          >
                            {st}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  <p className="text-[11px] text-teal-300/90 bg-teal-500/10 border border-teal-500/25 rounded px-3 py-2">
                    Points assigned to the <span className="font-semibold">Disabled</span> layer in
                    the rayCloud editor are automatically excluded during Step 3 DSM and Contour
                    generation.
                  </p>
                </section>

                <section className="space-y-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-400 border-b border-white/10 pb-1.5">
                    Orthomosaic & Contour Lines ({isFt ? 'US Survey Feet' : 'Meters'})
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-3 py-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={s3.generateOrthomosaic}
                        onChange={(e) => updateStep3('generateOrthomosaic', e.target.checked)}
                        className="accent-amber-500"
                      />
                      <span className="text-slate-200">Generate True Orthomosaic</span>
                    </label>

                    <label className="flex items-center gap-2 rounded border border-white/10 bg-[#0a0f17] px-3 py-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={s3.orthoTransparency}
                        onChange={(e) => updateStep3('orthoTransparency', e.target.checked)}
                        disabled={!s3.generateOrthomosaic}
                        className="accent-amber-500"
                      />
                      <span className="text-slate-200">Transparent NoData Background</span>
                    </label>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
                    <div className="space-y-1">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Contour Interval ({unitLabel})
                      </label>
                      <input
                        type="number"
                        step={isFt ? 0.5 : 0.25}
                        min={isFt ? 0.25 : 0.1}
                        max={isFt ? 100 : 30}
                        value={Number(toDisplay(contourSettings.intervalM).toFixed(2))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (Number.isFinite(v) && v > 0) {
                            onChangeContourSettings({
                              ...contourSettings,
                              intervalM: fromDisplay(v),
                            });
                          }
                        }}
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs font-mono text-slate-100 focus:border-amber-500 focus:outline-none"
                      />
                    </div>

                    <div className="space-y-1">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Resolution ({unitLabel})
                      </label>
                      <input
                        type="number"
                        step={isFt ? 0.5 : 0.25}
                        min={isFt ? 0.5 : 0.2}
                        max={isFt ? 50 : 15}
                        value={Number(toDisplay(contourSettings.resolutionM).toFixed(2))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (Number.isFinite(v) && v > 0) {
                            onChangeContourSettings({
                              ...contourSettings,
                              resolutionM: fromDisplay(v),
                            });
                          }
                        }}
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs font-mono text-slate-100 focus:border-amber-500 focus:outline-none"
                      />
                    </div>

                    <div className="space-y-1">
                      <label className="block text-[11px] text-slate-300 font-medium">
                        Contour Base ({unitLabel})
                      </label>
                      <input
                        type="number"
                        step={isFt ? 1 : 0.5}
                        value={Number(toDisplay(contourSettings.baseElevationM ?? 0).toFixed(2))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (Number.isFinite(v)) {
                            onChangeContourSettings({
                              ...contourSettings,
                              baseElevationM: fromDisplay(v),
                            });
                          }
                        }}
                        className="w-full rounded border border-white/15 bg-[#0a0f17] px-2.5 py-1.5 text-xs font-mono text-slate-100 focus:border-amber-500 focus:outline-none"
                      />
                    </div>
                  </div>
                </section>
              </>
            )}
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-white/10 px-5 py-3 bg-[#0c1119]">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={resetCurrentTab}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-white/10 text-xs text-slate-300 hover:text-white hover:border-white/25"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Tab
            </button>
            <button
              type="button"
              onClick={() =>
                onChangeOptions({
                  step1: { ...DEFAULT_PROCESSING_OPTIONS.step1 },
                  step2: { ...DEFAULT_PROCESSING_OPTIONS.step2 },
                  step3: { ...DEFAULT_PROCESSING_OPTIONS.step3 },
                })
              }
              className="px-2.5 py-1.5 rounded border border-white/10 text-xs text-slate-400 hover:text-white hover:border-white/25"
            >
              Reset All 3 Steps
            </button>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="px-5 py-1.5 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold"
          >
            OK
          </button>
        </div>
      </div>
    </div>
  );
};
