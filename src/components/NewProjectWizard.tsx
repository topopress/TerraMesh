import React, { useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Folder,
  Globe,
  ImagePlus,
  Search,
  Sliders,
  Trash2,
  X,
} from 'lucide-react';
import type {
  CRSDefinition,
  DroneImage,
  ProcessingTemplateId,
  StepSelection,
  UnitSystem,
} from '../types/photogrammetry';
import {
  CRS_CATALOG,
  DEFAULT_CRS,
  validateProj4String,
  wgs84ToLocal,
} from '../lib/geospatial/crsDatabase';
import { parseJpegExif } from '../lib/geospatial/exifParser';

export interface NewProjectWizardResult {
  name: string;
  locationPath: string;
  images: DroneImage[];
  crs: CRSDefinition;
  unitSystem: UnitSystem;
  template: ProcessingTemplateId;
  initialStepSelection: StepSelection;
  startImmediately: boolean;
}

interface NewProjectWizardProps {
  onCancel: () => void;
  onFinish: (result: NewProjectWizardResult) => void;
}

const TEMPLATES: Array<{
  id: ProcessingTemplateId;
  title: string;
  subtitle: string;
  detail: string;
}> = [
  {
    id: '3d_maps',
    title: '3D Maps (Standard)',
    subtitle: 'Nadir aerial surveys, quarries & earthworks',
    detail: 'Balanced dense point cloud, 3D mesh, transparent GeoTIFF orthomosaic, DSM, and contours.',
  },
  {
    id: '3d_models',
    title: '3D Models (High Detail)',
    subtitle: 'Oblique structures, towers & textured SLPK meshes',
    detail: 'Full-scale point densification with high-resolution textured mesh and rolling shutter compensation.',
  },
  {
    id: 'rapid',
    title: 'Rapid / Low Res',
    subtitle: 'Fast on-site quality check',
    detail: 'Rapid keypoint matching and quick orthomosaic preview to verify flight overlap in the field.',
  },
  {
    id: 'ag_ortho',
    title: 'Orthomosaic & Elevation',
    subtitle: '2D mapping, contours & volume calculation',
    detail: 'Optimized for flat-to-rolling sites prioritizing GeoTIFF / JPG+JGW orthomosaics and DXF contours.',
  },
];

export const NewProjectWizard: React.FC<NewProjectWizardProps> = ({ onCancel, onFinish }) => {
  const [step, setStep] = useState<1 | 2 | 3 | 4>(1);

  // Step 1: Project Name & Location
  const [projectName, setProjectName] = useState('Site_Survey_2026');
  const [baseFolder, setBaseFolder] = useState('C:\\Users\\Surveyor\\Documents\\TerraMesh');

  // Step 2: Drone Imagery
  const [images, setImages] = useState<DroneImage[]>([]);
  const [parsingImages, setParsingImages] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Step 3: Coordinate System & Units
  const [unitSystem, setUnitSystem] = useState<UnitSystem>('us_ft');
  const [selectedCRS, setSelectedCRS] = useState<CRSDefinition>(DEFAULT_CRS);
  const [crsSearch, setCrsSearch] = useState('');
  const [datumFilter, setDatumFilter] = useState<'all' | 'NAD83' | 'NAD27' | 'NAD83(2011)' | 'WGS84'>('all');
  const [useCustomProj4, setUseCustomProj4] = useState(false);
  const [customName, setCustomName] = useState('Custom Site Projection');
  const [customProj4, setCustomProj4] = useState(
    '+proj=tmerc +lat_0=40.0 +lon_0=-105.25 +k=1.0 +x_0=50000 +y_0=50000 +ellps=GRS80 +units=us-ft +no_defs'
  );
  const [customError, setCustomError] = useState<string | null>(null);

  // Step 4: Template & Initial Processing Choices
  const [template, setTemplate] = useState<ProcessingTemplateId>('3d_maps');
  const [initialStepSelection, setInitialStepSelection] = useState<StepSelection>({
    step1: true,
    step2: true,
    step3: true,
  });
  const [startImmediately, setStartImmediately] = useState(false);

  const fullPath = `${baseFolder.replace(/[\\/]+$/, '')}\\${projectName.trim() || 'Untitled'}.tmproj`;

  const allMatchingCRS = useMemo(() => {
    const q = crsSearch.trim().toLowerCase();
    return CRS_CATALOG.filter((c) => {
      if (datumFilter !== 'all' && c.datum !== datumFilter) {
        return false;
      }
      // Prioritize matching units if no search query (except NAD27 State Plane which is ftUS-only)
      if (!q && datumFilter !== 'NAD27') {
        if (unitSystem === 'us_ft' && c.category === 'state_plane_m') return false;
        if (unitSystem === 'metric' && c.category === 'state_plane_ft') return false;
      }
      if (!q) return true;
      return (
        c.name.toLowerCase().includes(q) ||
        c.epsg.toLowerCase().includes(q) ||
        c.datum.toLowerCase().includes(q) ||
        (c.state && c.state.toLowerCase().includes(q)) ||
        (c.zone && c.zone.toLowerCase().includes(q))
      );
    });
  }, [crsSearch, unitSystem, datumFilter]);

  const filteredCRS = useMemo(() => allMatchingCRS.slice(0, 150), [allMatchingCRS]);

  const handleUnitChange = (nextUnit: UnitSystem) => {
    setUnitSystem(nextUnit);
    // Flip between State Plane ftUS/ft and Meters while preserving the selected datum
    if (selectedCRS.state && selectedCRS.zone) {
      const targetCat = nextUnit === 'us_ft' ? 'state_plane_ft' : 'state_plane_m';
      const sameDatumMatch = CRS_CATALOG.find(
        (c) =>
          c.state === selectedCRS.state &&
          c.zone === selectedCRS.zone &&
          c.datum === selectedCRS.datum &&
          c.category === targetCat
      );
      if (sameDatumMatch) {
        setSelectedCRS(sameDatumMatch);
        return;
      }
      const fallbackMatch = CRS_CATALOG.find(
        (c) =>
          c.state === selectedCRS.state &&
          c.zone === selectedCRS.zone &&
          c.category === targetCat
      );
      if (fallbackMatch) setSelectedCRS(fallbackMatch);
    }
  };

  const handleFileSelect = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    setParsingImages(true);
    try {
      const files = Array.from(fileList);
      const parsed: DroneImage[] = [];

      // First pass: extract EXIF to compute centroid if GPS present
      const rawItems: Array<{
        file: File;
        exif: ReturnType<typeof parseJpegExif>;
        previewUrl: string;
        dims: { w: number; h: number };
      }> = [];

      for (const file of files) {
        const buffer = await file.arrayBuffer();
        const exif = parseJpegExif(buffer);
        const previewUrl: string = await new Promise((resolve) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result || ''));
          reader.readAsDataURL(file);
        });
        const dims = await new Promise<{ w: number; h: number }>((resolve) => {
          const im = new Image();
          im.onload = () => resolve({ w: im.naturalWidth || 4000, h: im.naturalHeight || 3000 });
          im.onerror = () => resolve({ w: 4000, h: 3000 });
          im.src = previewUrl;
        });
        rawItems.push({ file, exif, previewUrl, dims });
      }

      const gpsItems = rawItems.filter((r) => r.exif.lat !== undefined && r.exif.lon !== undefined);
      const originLat =
        gpsItems.length > 0
          ? gpsItems.reduce((s, r) => s + (r.exif.lat || 0), 0) / gpsItems.length
          : 40.015;
      const originLon =
        gpsItems.length > 0
          ? gpsItems.reduce((s, r) => s + (r.exif.lon || 0), 0) / gpsItems.length
          : -105.2705;

      rawItems.forEach((item, i) => {
        const cols = Math.max(1, Math.min(6, Math.ceil(Math.sqrt(rawItems.length))));
        const rows = Math.max(1, Math.ceil(rawItems.length / cols));
        const col = i % cols;
        const row = Math.floor(i / cols);
        const gridX = cols === 1 ? 0 : -60 + (col / (cols - 1)) * 120;
        const gridZ = rows === 1 ? 0 : -45 + (row / (rows - 1)) * 90;

        const hasGps = item.exif.lat !== undefined && item.exif.lon !== undefined;
        const local = hasGps
          ? wgs84ToLocal(
              item.exif.lat!,
              item.exif.lon!,
              item.exif.altitudeM ?? 1708,
              originLat,
              originLon,
              1640
            )
          : { localX: gridX, localY: 68, localZ: gridZ };

        parsed.push({
          id: `wiz_img_${Date.now()}_${i}`,
          filename: item.file.name,
          width: item.dims.w,
          height: item.dims.h,
          lat: item.exif.lat ?? originLat + -gridZ / 111132,
          lon: item.exif.lon ?? originLon + gridX / 85300,
          altitudeM: item.exif.altitudeM ?? 1708,
          localX: Math.max(-80, Math.min(80, local.localX || gridX)),
          localY: Math.max(25, Math.min(130, local.localY || 68)),
          localZ: Math.max(-68, Math.min(68, local.localZ || gridZ)),
          omegaDeg: 0.3,
          phiDeg: -0.2,
          kappaDeg: row % 2 === 1 ? 180 : 0,
          focalLengthMm: item.exif.focalLengthMm ?? 12.29,
          cameraModel:
            [item.exif.make, item.exif.model].filter(Boolean).join(' ') ||
            'DJI Mavic 3 Enterprise (M3E)',
          timestamp: item.exif.dateTime ?? new Date().toISOString(),
          calibrated: false,
          previewUrl: item.previewUrl,
          isUserUpload: true,
          keypointsCount: 19500 + ((i * 1423) % 7500),
        });
      });

      setImages((prev) => [...prev, ...parsed]);
    } finally {
      setParsingImages(false);
    }
  };

  const handleNext = () => {
    if (step === 3 && useCustomProj4) {
      const check = validateProj4String(customProj4);
      if (!check.valid) {
        setCustomError(check.error || 'Invalid PROJ4 string');
        return;
      }
      setCustomError(null);
      setSelectedCRS({
        id: `custom_${Date.now()}`,
        epsg: 'CUSTOM:PROJ4',
        name: customName.trim() || 'Custom Coordinate System',
        category: 'custom',
        units: unitSystem === 'us_ft' ? 'us-ft' : 'm',
        datum: 'Custom',
        proj4: customProj4.trim(),
      });
    }
    if (step < 4) setStep((s) => (s + 1) as 1 | 2 | 3 | 4);
  };

  const handleComplete = () => {
    if (images.length === 0) return;
    onFinish({
      name: projectName.trim() || 'Untitled Survey',
      locationPath: fullPath,
      images,
      crs: selectedCRS,
      unitSystem,
      template,
      initialStepSelection,
      startImmediately,
    });
  };

  const stepLabels = [
    { num: 1, title: 'Project Info' },
    { num: 2, title: 'Select Images' },
    { num: 3, title: 'Coordinate System & Units' },
    { num: 4, title: 'Processing Options' },
  ];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#080b10]/90 p-4">
      <div className="w-full max-w-4xl max-h-[90vh] flex flex-col rounded-lg border border-white/12 bg-[#141a23] shadow-2xl overflow-hidden">
        {/* Wizard Header */}
        <div className="px-6 py-4 border-b border-white/8 flex items-center justify-between bg-[#11161f]">
          <div>
            <h2 className="text-base font-semibold text-slate-100">New Project Wizard</h2>
            <p className="text-xs text-slate-400">
              Step {step} of 4 — {stepLabels[step - 1].title}
            </p>
          </div>
          <button
            onClick={onCancel}
            className="p-1.5 text-slate-400 hover:text-white rounded transition-colors"
            title="Cancel wizard"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Step Progress Strip */}
        <div className="grid grid-cols-4 border-b border-white/8 bg-[#0f141c] text-xs">
          {stepLabels.map((s) => {
            const active = s.num === step;
            const done = s.num < step;
            return (
              <div
                key={s.num}
                className={`px-4 py-2.5 flex items-center gap-2 border-b-2 transition-colors ${
                  active
                    ? 'border-amber-500 text-slate-100 font-medium'
                    : done
                      ? 'border-teal-500/60 text-teal-300'
                      : 'border-transparent text-slate-500'
                }`}
              >
                <span className="font-mono text-[11px]">
                  {done ? <Check className="w-3.5 h-3.5" /> : `0${s.num}`}
                </span>
                <span className="truncate">{s.title}</span>
              </div>
            );
          })}
        </div>

        {/* Step Content Area */}
        <div className="flex-1 overflow-y-auto p-6">
          {/* STEP 1: Project Name & Location */}
          {step === 1 && (
            <div className="max-w-xl space-y-5">
              <div>
                <h3 className="text-sm font-semibold text-slate-100 mb-1">
                  Project Name &amp; Storage Path
                </h3>
                <p className="text-xs text-slate-400">
                  Specify a name and project directory for your TerraMesh deliverables (.las, .slpk, GeoTIFF, JPG+JGW, and .dxf contours).
                </p>
              </div>

              <div className="space-y-4 text-xs">
                <div>
                  <label className="block text-slate-300 font-medium mb-1.5">Project Name</label>
                  <input
                    type="text"
                    value={projectName}
                    onChange={(e) => setProjectName(e.target.value)}
                    placeholder="e.g. North_Quarry_Oct2026"
                    className="w-full px-3 py-2 rounded-md bg-[#0d1117] border border-white/12 text-slate-100 focus:outline-none focus:border-amber-500"
                  />
                </div>

                <div>
                  <label className="block text-slate-300 font-medium mb-1.5">
                    Create In Directory
                  </label>
                  <div className="flex items-center gap-2">
                    <div className="relative flex-1">
                      <Folder className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                      <input
                        type="text"
                        value={baseFolder}
                        onChange={(e) => setBaseFolder(e.target.value)}
                        className="w-full pl-9 pr-3 py-2 rounded-md bg-[#0d1117] border border-white/12 font-mono text-slate-200 focus:outline-none focus:border-amber-500"
                      />
                    </div>
                  </div>
                </div>

                <div className="p-3.5 rounded-md bg-[#0d1117] border border-white/8 font-mono text-[11px] text-slate-400">
                  <div className="text-slate-500 font-sans mb-1">Project File Path</div>
                  <div className="text-slate-200 break-all">{fullPath}</div>
                </div>
              </div>
            </div>
          )}

          {/* STEP 2: Select Drone Imagery */}
          {step === 2 && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Select Drone Images for Processing
                  </h3>
                  <p className="text-xs text-slate-400">
                    Add geotagged drone JPEGs or PNGs to extract EXIF GPS coordinates, altitude, and camera optics.
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/jpeg,image/png"
                    multiple
                    onChange={(e) => {
                      handleFileSelect(e.target.files);
                      e.target.value = '';
                    }}
                    className="hidden"
                  />
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={parsingImages}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-amber-500 hover:bg-amber-400 text-slate-950 text-xs font-semibold whitespace-nowrap transition-colors"
                  >
                    <ImagePlus className="w-3.5 h-3.5" />
                    {parsingImages ? 'Reading EXIF...' : 'Add Images...'}
                  </button>
                </div>
              </div>

              {images.length === 0 ? (
                <div
                  onClick={() => fileInputRef.current?.click()}
                  className="py-12 px-6 border border-dashed border-white/20 hover:border-amber-500/60 rounded-lg bg-[#0d1117] text-center cursor-pointer transition-colors"
                >
                  <ImagePlus className="w-7 h-7 text-slate-500 mx-auto mb-2.5" />
                  <p className="text-sm font-medium text-slate-200 mb-1">
                    No images selected yet
                  </p>
                  <p className="text-xs text-slate-400 max-w-md mx-auto">
                    Click here or choose &quot;Add Images...&quot; above to select drone photos (.jpg / .png) for this project.
                  </p>
                </div>
              ) : (
                <div className="rounded-lg border border-white/10 bg-[#0d1117] overflow-hidden">
                  <div className="px-4 py-2.5 border-b border-white/8 flex items-center justify-between text-xs bg-[#11161f]">
                    <span className="font-mono text-teal-400 tabular-nums">
                      {images.length} images selected · Geolocation EXIF ready
                    </span>
                    <button
                      onClick={() => setImages([])}
                      className="text-slate-400 hover:text-rose-400 text-xs"
                    >
                      Clear All
                    </button>
                  </div>
                  <div className="max-h-[280px] overflow-y-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-[#141a23] text-[11px] text-slate-400 border-b border-white/8">
                        <tr>
                          <th className="py-2 px-3 font-medium">Image File</th>
                          <th className="py-2 px-3 font-medium">Latitude</th>
                          <th className="py-2 px-3 font-medium">Longitude</th>
                          <th className="py-2 px-3 font-medium">Alt (m)</th>
                          <th className="py-2 px-3 font-medium">Camera</th>
                          <th className="py-2 px-3 font-medium w-8" />
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/5 font-mono text-[11px] tabular-nums">
                        {images.map((img) => (
                          <tr key={img.id} className="hover:bg-[#161e2a]">
                            <td className="py-2 px-3 text-slate-100">{img.filename}</td>
                            <td className="py-2 px-3 text-slate-300">{img.lat.toFixed(6)}°</td>
                            <td className="py-2 px-3 text-slate-300">{img.lon.toFixed(6)}°</td>
                            <td className="py-2 px-3 text-teal-400">{img.altitudeM.toFixed(1)}</td>
                            <td className="py-2 px-3 font-sans text-slate-400 truncate max-w-[160px]">
                              {img.cameraModel}
                            </td>
                            <td className="py-2 px-2">
                              <button
                                onClick={() =>
                                  setImages((prev) => prev.filter((x) => x.id !== img.id))
                                }
                                className="text-slate-500 hover:text-rose-400"
                                title="Remove image"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* STEP 3: Output Coordinate System & Units */}
          {step === 3 && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">
                    Select Output Coordinate System &amp; Linear Units
                  </h3>
                  <p className="text-xs text-slate-400">
                    Choose US Survey Feet or Meters and pick any US State Plane zone, UTM zone, or Custom PROJ4 definition.
                  </p>
                </div>

                {/* Linear Units Selector */}
                <div className="flex items-center gap-1 p-0.5 rounded-md bg-[#0d1117] border border-white/10">
                  <button
                    type="button"
                    onClick={() => handleUnitChange('us_ft')}
                    className={`px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                      unitSystem === 'us_ft'
                        ? 'bg-amber-500 text-slate-950'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    US Survey Feet (ftUS)
                  </button>
                  <button
                    type="button"
                    onClick={() => handleUnitChange('metric')}
                    className={`px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors ${
                      unitSystem === 'metric'
                        ? 'bg-amber-500 text-slate-950'
                        : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    Meters (m)
                  </button>
                </div>
              </div>

              {/* Known CRS vs Custom PROJ4 Toggle */}
              <div className="flex items-center gap-4 text-xs border-b border-white/8 pb-3">
                <label className="inline-flex items-center gap-2 cursor-pointer text-slate-200">
                  <input
                    type="radio"
                    checked={!useCustomProj4}
                    onChange={() => setUseCustomProj4(false)}
                    className="accent-amber-500"
                  />
                  Known Coordinate System (All US State Plane / UTM / WGS84)
                </label>
                <label className="inline-flex items-center gap-2 cursor-pointer text-slate-200">
                  <input
                    type="radio"
                    checked={useCustomProj4}
                    onChange={() => setUseCustomProj4(true)}
                    className="accent-amber-500"
                  />
                  Custom Coordinate System (PROJ4)
                </label>
              </div>

              {!useCustomProj4 ? (
                <div className="space-y-3">
                  <div className="relative">
                    <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
                    <input
                      type="text"
                      value={crsSearch}
                      onChange={(e) => setCrsSearch(e.target.value)}
                      placeholder="Search State Plane (e.g. Virginia, Texas), datum (NAD83, NAD27), or EPSG (2284)..."
                      className="w-full pl-9 pr-3 py-2 rounded-md bg-[#0d1117] border border-white/10 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
                    />
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {(
                        [
                          { id: 'all', label: 'All Datums' },
                          { id: 'NAD83', label: 'NAD83' },
                          { id: 'NAD27', label: 'NAD27' },
                          { id: 'NAD83(2011)', label: 'NAD83(2011)' },
                          { id: 'WGS84', label: 'WGS84' },
                        ] as const
                      ).map((d) => (
                        <button
                          key={d.id}
                          type="button"
                          onClick={() => setDatumFilter(d.id)}
                          className={`px-2.5 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap ${
                            datumFilter === d.id
                              ? 'bg-amber-500/20 text-amber-300 border border-amber-500/40'
                              : 'bg-[#0d1117] text-slate-400 hover:text-slate-200 border border-white/8'
                          }`}
                        >
                          {d.label}
                        </button>
                      ))}
                    </div>
                    <span className="text-[11px] font-mono text-slate-400 tabular-nums">
                      {allMatchingCRS.length} zones
                    </span>
                  </div>

                  <div className="max-h-[240px] overflow-y-auto rounded-md border border-white/10 bg-[#0d1117] divide-y divide-white/5">
                    {filteredCRS.map((crs) => {
                      const active = selectedCRS.id === crs.id;
                      return (
                        <button
                          key={crs.id}
                          type="button"
                          onClick={() => {
                            setSelectedCRS(crs);
                            if (crs.units === 'us-ft' || crs.units === 'ft') {
                              setUnitSystem('us_ft');
                            } else if (crs.units === 'm') {
                              setUnitSystem('metric');
                            }
                          }}
                          className={`w-full text-left px-3.5 py-2.5 flex items-center justify-between gap-3 transition-colors ${
                            active ? 'bg-[#1c2838]' : 'hover:bg-[#151d29]'
                          }`}
                        >
                          <div className="min-w-0">
                            <div className="text-xs font-medium text-slate-100 truncate">
                              {crs.name}
                            </div>
                            <div className="text-[11px] font-mono text-slate-400">
                              {crs.epsg} · {crs.datum} · {crs.units}
                            </div>
                          </div>
                          {active && <Check className="w-4 h-4 text-teal-400 shrink-0" />}
                        </button>
                      );
                    })}
                    {allMatchingCRS.length > filteredCRS.length && (
                      <div className="px-3.5 py-2 text-[11px] text-slate-400 text-center bg-[#10151e]">
                        Showing first {filteredCRS.length} of {allMatchingCRS.length} matches — type a state or EPSG code to narrow results.
                      </div>
                    )}
                    {allMatchingCRS.length === 0 && (
                      <div className="px-3.5 py-6 text-xs text-slate-400 text-center">
                        No coordinate systems match the current filters.
                      </div>
                    )}
                  </div>

                  <div className="px-3.5 py-2.5 rounded bg-[#0d1117] border border-white/8 flex items-center gap-2 text-xs">
                    <Globe className="w-3.5 h-3.5 text-teal-400 shrink-0" />
                    <span className="text-slate-400">Selected:</span>
                    <span className="font-mono text-amber-400">{selectedCRS.epsg}</span>
                    <span className="text-slate-200 truncate">{selectedCRS.name}</span>
                  </div>
                </div>
              ) : (
                <div className="space-y-3 text-xs">
                  <div>
                    <label className="block text-slate-300 mb-1">Custom System Name</label>
                    <input
                      value={customName}
                      onChange={(e) => setCustomName(e.target.value)}
                      className="w-full px-3 py-2 rounded bg-[#0d1117] border border-white/10 text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block text-slate-300 mb-1">PROJ4 Definition String</label>
                    <textarea
                      rows={4}
                      value={customProj4}
                      onChange={(e) => setCustomProj4(e.target.value)}
                      className="w-full px-3 py-2 rounded bg-[#0d1117] border border-white/10 font-mono text-[11px] text-slate-100"
                    />
                  </div>
                  {customError && <p className="text-rose-400">{customError}</p>}
                </div>
              )}
            </div>
          )}

          {/* STEP 4: Processing Template & 3-Step Run Selection */}
          {step === 4 && (
            <div className="space-y-5">
              <div>
                <h3 className="text-sm font-semibold text-slate-100 mb-1">
                  Processing Options Template
                </h3>
                <p className="text-xs text-slate-400">
                  Choose a processing profile and select which of the 3 processing steps will be enabled when the project opens.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {TEMPLATES.map((t) => {
                  const active = template === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setTemplate(t.id)}
                      className={`text-left p-4 rounded-lg border transition-colors ${
                        active
                          ? 'border-amber-500 bg-[#1c2534]'
                          : 'border-white/10 bg-[#0d1117] hover:border-white/20'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-xs font-semibold text-slate-100">{t.title}</span>
                        {active && <Check className="w-4 h-4 text-amber-400" />}
                      </div>
                      <div className="text-[11px] text-teal-400 mb-1.5">{t.subtitle}</div>
                      <p className="text-[11px] text-slate-400 leading-relaxed">{t.detail}</p>
                    </button>
                  );
                })}
              </div>

              {/* Pre-select which of the 3 steps to run */}
              <div className="p-4 rounded-lg bg-[#0d1117] border border-white/10 space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2 font-semibold text-slate-200">
                    <Sliders className="w-3.5 h-3.5 text-amber-400" />
                    <span>3-Step Processing Selection</span>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      setInitialStepSelection({ step1: true, step2: true, step3: true })
                    }
                    className="text-[11px] text-teal-400 hover:text-teal-300"
                  >
                    Select All 3 Steps
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
                  <label className="flex items-start gap-2.5 p-2.5 rounded bg-[#141a23] border border-white/8 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={initialStepSelection.step1}
                      onChange={(e) =>
                        setInitialStepSelection((s) => ({ ...s, step1: e.target.checked }))
                      }
                      className="mt-0.5 accent-amber-500"
                    />
                    <div>
                      <div className="font-medium text-slate-100">1. Initial Processing</div>
                      <div className="text-[11px] text-slate-400">
                        Keypoint matching, camera calibration &amp; rolling shutter
                      </div>
                    </div>
                  </label>

                  <label className="flex items-start gap-2.5 p-2.5 rounded bg-[#141a23] border border-white/8 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={initialStepSelection.step2}
                      onChange={(e) =>
                        setInitialStepSelection((s) => ({ ...s, step2: e.target.checked }))
                      }
                      className="mt-0.5 accent-amber-500"
                    />
                    <div>
                      <div className="font-medium text-slate-100">2. Dense Point Cloud</div>
                      <div className="text-[11px] text-slate-400">
                        Dense MVS point cloud (LAS) &amp; 3D textured mesh (SLPK)
                      </div>
                    </div>
                  </label>

                  <label className="flex items-start gap-2.5 p-2.5 rounded bg-[#141a23] border border-white/8 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={initialStepSelection.step3}
                      onChange={(e) =>
                        setInitialStepSelection((s) => ({ ...s, step3: e.target.checked }))
                      }
                      className="mt-0.5 accent-amber-500"
                    />
                    <div>
                      <div className="font-medium text-slate-100">3. Ortho &amp; DSM</div>
                      <div className="text-[11px] text-slate-400">
                        Transparent GeoTIFF, JPG+JGW, DSM &amp; DXF contours
                      </div>
                    </div>
                  </label>
                </div>

                <label className="inline-flex items-center gap-2 pt-1 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={startImmediately}
                    onChange={(e) => setStartImmediately(e.target.checked)}
                    className="accent-teal-500"
                  />
                  Start processing immediately after opening workspace (uncheck to review &amp; choose steps manually first)
                </label>
              </div>
            </div>
          )}
        </div>

        {/* Wizard Footer */}
        <div className="px-6 py-4 border-t border-white/8 bg-[#11161f] flex items-center justify-between">
          <div className="text-xs font-mono text-slate-400 tabular-nums">
            {images.length > 0
              ? `${images.length} ${images.length === 1 ? 'image' : 'images'} · ${selectedCRS.epsg}`
              : step === 2
                ? 'Select at least 1 drone image to continue'
                : selectedCRS.epsg}
          </div>

          <div className="flex items-center gap-2.5">
            {step > 1 ? (
              <button
                type="button"
                onClick={() => setStep((s) => (s - 1) as 1 | 2 | 3 | 4)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#1c2432] hover:bg-[#253042] text-xs font-medium text-slate-200 transition-colors"
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                Back
              </button>
            ) : (
              <button
                type="button"
                onClick={onCancel}
                className="px-3.5 py-2 rounded-md text-xs text-slate-400 hover:text-slate-100"
              >
                Cancel
              </button>
            )}

            {step < 4 ? (
              <button
                type="button"
                onClick={handleNext}
                disabled={(step === 1 && !projectName.trim()) || (step === 2 && images.length === 0)}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-md bg-amber-500 hover:bg-amber-400 disabled:opacity-40 text-slate-950 text-xs font-semibold transition-colors"
              >
                Next
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            ) : (
              <button
                type="button"
                onClick={handleComplete}
                disabled={images.length === 0}
                className="inline-flex items-center gap-1.5 px-5 py-2 rounded-md bg-teal-600 hover:bg-teal-500 disabled:opacity-40 text-white text-xs font-semibold transition-colors"
              >
                <Check className="w-3.5 h-3.5" />
                Finish &amp; Open Workspace
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
