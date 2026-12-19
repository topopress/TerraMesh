import React, { useEffect, useState } from 'react';

interface StartupSplashProps {
  onComplete: () => void;
}

const STAGES: Array<{ delayMs: number; percent: number; message: string }> = [
  { delayMs: 0, percent: 15, message: 'Starting TerraMesh runtime...' },
  { delayMs: 300, percent: 38, message: 'Initializing GPU acceleration & WebGL2 engine...' },
  { delayMs: 650, percent: 68, message: 'Loading coordinate systems & photogrammetry modules...' },
  { delayMs: 1020, percent: 90, message: 'Preparing 3D rayCloud & project workspace...' },
  { delayMs: 1320, percent: 100, message: 'Launching TerraMesh workstation...' },
];

export const StartupSplash: React.FC<StartupSplashProps> = ({ onComplete }) => {
  const [percent, setPercent] = useState(15);
  const [message, setMessage] = useState(STAGES[0].message);
  const [fadingOut, setFadingOut] = useState(false);

  useEffect(() => {
    const timers: number[] = [];

    for (const stage of STAGES) {
      timers.push(
        window.setTimeout(() => {
          setPercent(stage.percent);
          setMessage(stage.message);
        }, stage.delayMs)
      );
    }

    timers.push(
      window.setTimeout(() => {
        setFadingOut(true);
      }, 1520)
    );

    timers.push(
      window.setTimeout(() => {
        onComplete();
      }, 1780)
    );

    return () => {
      timers.forEach((id) => window.clearTimeout(id));
    };
  }, [onComplete]);

  return (
    <div
      className={`fixed inset-0 z-50 flex items-center justify-center bg-[#090d12]/95 p-4 transition-opacity duration-250 ${
        fadingOut ? 'opacity-0 pointer-events-none' : 'opacity-100'
      }`}
    >
      <div className="w-full max-w-[520px] h-[380px] flex flex-col rounded-md overflow-hidden border border-white/12 shadow-2xl bg-[#0d1117]">
        {/* Luminous Brand Showcase matching native Windows Electron splash */}
        <div className="relative flex-1 flex items-center justify-center px-7 py-5 bg-[radial-gradient(circle_at_50%_38%,#ffffff_0%,#f1f5f9_100%)]">
          <img
            src={`${import.meta.env.BASE_URL}assets/aistudio/terra_mesh_logo_f7d3d4f5.png`}
            alt="TerraMesh Drone Photogrammetry"
            className="w-[248px] h-[248px] object-contain select-none"
          />
          <div className="absolute inset-x-0 bottom-0 h-[3px] bg-gradient-to-r from-blue-900 via-sky-600 to-teal-500" />
        </div>

        {/* Obsidian Loading Progress Footer */}
        <div className="h-[102px] px-6 py-4 bg-[#0d1117] flex flex-col justify-between">
          <div className="flex items-center justify-between gap-3">
            <span className="text-xs text-slate-300 truncate">{message}</span>
            <span className="text-xs font-mono font-semibold text-teal-400 tabular-nums shrink-0">
              {percent}%
            </span>
          </div>

          <div
            className="w-full h-1.5 rounded-full bg-[#1c2432] overflow-hidden"
            role="progressbar"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={percent}
          >
            <div
              className="h-full rounded-full bg-gradient-to-r from-blue-600 via-teal-600 to-teal-400 transition-[width] duration-250 ease-out"
              style={{ width: `${percent}%` }}
            />
          </div>

          <div className="flex items-center justify-between text-[10.5px] text-slate-500">
            <span>TerraMesh v1.0.0 · Windows x64</span>
            <span>GPU Accelerated</span>
          </div>
        </div>
      </div>
    </div>
  );
};
