import React, { useRef } from 'react';
import {
  Check,
  Clock,
  Cpu,
  FolderOpen,
  Layers,
  MapPin,
  Plus,
  Trash2,
} from 'lucide-react';
import type { GPUInfo, ProjectSummary } from '../types/photogrammetry';

interface ProjectStartScreenProps {
  recentProjects: ProjectSummary[];
  gpuInfo: GPUInfo;
  openError?: string | null;
  onStartNewProject: () => void;
  onOpenRecentProject: (project: ProjectSummary) => void;
  onOpenProjectFile: (file: File) => void;
  onOpenDesktopProject?: () => void;
  onDeleteRecentProject: (id: string) => void;
}

export const ProjectStartScreen: React.FC<ProjectStartScreenProps> = ({
  recentProjects,
  gpuInfo,
  openError,
  onStartNewProject,
  onOpenRecentProject,
  onOpenProjectFile,
  onOpenDesktopProject,
  onDeleteRecentProject,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const isDesktop = Boolean(
    (window as Window & { terrameshDesktop?: { isDesktop?: boolean } }).terrameshDesktop?.isDesktop
  );

  const handleOpenClick = () => {
    if (isDesktop && onOpenDesktopProject) {
      onOpenDesktopProject();
    } else {
      fileInputRef.current?.click();
    }
  };

  return (
    <div className="flex flex-col w-screen h-screen bg-[#0d1117] text-slate-100 overflow-hidden">
      {/* Minimal Workstation Title Bar */}
      <header className="h-14 shrink-0 flex items-center justify-between gap-8 px-6 border-b border-white/8 bg-[#141a23]">
        <div className="inline-flex items-center gap-2 whitespace-nowrap shrink-0">
          <img
            src={`${import.meta.env.BASE_URL}assets/aistudio/mesh_only_f24e297d.png`}
            alt="TerraMesh logo"
            className="h-8 w-8 object-contain shrink-0"
          />
          <span className="text-base font-bold tracking-tight text-slate-100">
            TerraMesh
          </span>
        </div>
        <div className="hidden sm:flex items-center gap-6 text-xs text-slate-400">
          <span className="whitespace-nowrap">Photogrammetry &amp; Mapping Workstation</span>
          <span className="text-slate-600" aria-hidden="true">·</span>
          <span className="font-mono text-slate-300 whitespace-nowrap">
            {gpuInfo.backend}
          </span>
        </div>
        <button
          onClick={onStartNewProject}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold whitespace-nowrap shrink-0 transition-colors"
        >
          <Plus className="w-3.5 h-3.5" />
          New Project
        </button>
      </header>

      {/* Center Content */}
      <main className="flex-1 overflow-y-auto px-6 py-10">
        <div className="max-w-5xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Column: Primary Actions (Create / Open) */}
          <div className="lg:col-span-5 space-y-6">
            <div className="space-y-2">
              <h1 className="text-2xl font-bold tracking-tight text-slate-100 text-balance">
                Start a Photogrammetry Project
              </h1>
              <p className="text-sm text-slate-400 leading-relaxed">
                Create a new drone mapping project with the guided setup wizard, or open an existing TerraMesh workspace file.
              </p>
            </div>

            <div className="space-y-3">
              <button
                onClick={onStartNewProject}
                className="w-full text-left p-5 rounded-lg border border-amber-500/40 bg-[#141a23] hover:bg-[#1a2230] transition-colors group"
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-sm font-semibold text-slate-100">
                    New Project...
                  </span>
                  <Plus className="w-4 h-4 text-amber-400" />
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Import drone imagery, detect EXIF GPS &amp; camera optics, configure rolling shutter &amp; CRS, and run 3-step processing.
                </p>
              </button>

              <input
                ref={fileInputRef}
                type="file"
                accept=".tmproj,.zip,.json"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    onOpenProjectFile(file);
                    e.target.value = '';
                  }
                }}
                className="hidden"
              />
              <button
                onClick={handleOpenClick}
                className="w-full text-left p-5 rounded-lg border border-white/10 bg-[#141a23] hover:bg-[#1a2230] transition-colors"
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="text-sm font-semibold text-slate-100">
                    Open Project...
                  </span>
                  <FolderOpen className="w-4 h-4 text-teal-400" />
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Open an existing <span className="font-mono text-slate-300">.tmproj</span> project workspace with its saved point cloud, 3D mesh, DSM, orthomosaic, contours, and GCPs.
                </p>
              </button>
              {openError && (
                <p className="text-xs text-rose-400 px-1">{openError}</p>
              )}
            </div>

            {/* Hardware & Workflow Summary */}
            <div className="pt-4 border-t border-white/8 space-y-2.5 text-xs text-slate-400">
              <div className="flex items-center gap-2 text-slate-300 font-medium">
                <Cpu className="w-3.5 h-3.5 text-teal-400 shrink-0" />
                <span className="truncate">{gpuInfo.rendererName}</span>
              </div>
              <div className="grid grid-cols-3 gap-2 pt-1 text-[11px] font-mono text-slate-400">
                <div>1. Initial Match</div>
                <div>2. Dense Cloud</div>
                <div>3. Ortho &amp; DSM</div>
              </div>
            </div>
          </div>

          {/* Right Column: Recent Projects */}
          <div className="lg:col-span-7 rounded-lg border border-white/10 bg-[#141a23] overflow-hidden">
            <div className="px-5 py-4 border-b border-white/8 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Clock className="w-4 h-4 text-slate-400" />
                <h2 className="text-sm font-semibold text-slate-100">Recent Projects</h2>
              </div>
              <span className="text-xs font-mono text-slate-400 tabular-nums">
                {recentProjects.length} saved
              </span>
            </div>

            <div className="divide-y divide-white/6">
              {recentProjects.map((proj) => {
                const doneCount = [
                  proj.completedSteps.step1,
                  proj.completedSteps.step2,
                  proj.completedSteps.step3,
                ].filter(Boolean).length;

                return (
                  <div
                    key={proj.id}
                    onClick={() => onOpenRecentProject(proj)}
                    className="px-5 py-4 hover:bg-[#192230] cursor-pointer transition-colors flex items-start justify-between gap-4"
                  >
                    <div className="min-w-0 space-y-1">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-slate-100 truncate">
                          {proj.name}
                        </span>
                      </div>
                      <div className="text-[11px] font-mono text-slate-500 truncate">
                        {proj.locationPath}
                      </div>
                      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-400 pt-0.5">
                        <span className="inline-flex items-center gap-1 font-mono tabular-nums">
                          <Layers className="w-3 h-3 text-slate-500" />
                          {proj.imageCount} images
                        </span>
                        <span aria-hidden="true">·</span>
                        <span className="inline-flex items-center gap-1 font-mono">
                          <MapPin className="w-3 h-3 text-slate-500" />
                          {proj.crsEpsg} ({proj.unitSystem === 'us_ft' ? 'ftUS' : 'm'})
                        </span>
                        <span aria-hidden="true">·</span>
                        <span className="inline-flex items-center gap-1 text-teal-400 font-mono">
                          {doneCount === 3 && <Check className="w-3 h-3" />}
                          Steps {doneCount}/3 complete
                        </span>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onOpenRecentProject(proj);
                        }}
                        className="px-3 py-1.5 rounded bg-[#1f2937] hover:bg-[#2a384c] text-xs font-medium text-slate-100 whitespace-nowrap transition-colors"
                      >
                        Open
                      </button>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteRecentProject(proj.id);
                        }}
                        className="p-1.5 text-slate-500 hover:text-rose-400 rounded"
                        title="Remove from recent projects"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}

              {recentProjects.length === 0 && (
                <div className="p-10 text-center text-xs text-slate-400">
                  No recent projects yet. Click &quot;New Project...&quot; or &quot;Open Project...&quot; to begin.
                </div>
              )}
            </div>
          </div>
        </div>
      </main>
    </div>
  );
};
