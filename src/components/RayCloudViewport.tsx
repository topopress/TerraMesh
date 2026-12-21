import React, { useEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import {
  Box,
  ChevronDown,
  ChevronUp,
  Compass,
  Crosshair,
  Download,
  EyeOff,
  Lasso,
  LocateFixed,
  MousePointer2,
  Pentagon,
  RefreshCw,
  RotateCcw,
  Ruler,
  SlidersHorizontal,
  SquareDashedMousePointer,
  Trash2,
  Undo2,
  Check,
  X,
} from 'lucide-react';
import type {
  CameraIntrinsics,
  ContourLine,
  CRSDefinition,
  DroneImage,
  GroundControlPoint,
  LocalSiteCalibration,
  MeasurementItem,
  MeasurementMode,
  ShadingMode,
  StepCompletion,
  SurveyPoint3D,
  TerrainDataset,
  UnitSystem,
  VolumeBasePlane,
} from '../types/photogrammetry';
import { localToWGS84, METERS_TO_US_FT, projectWGS84ToCRS } from '../lib/geospatial/crsDatabase';
import { computeMeasurementMetrics } from '../lib/geospatial/measurements';
import {
  hypsometricColor,
  renderOrthomosaicCanvas,
  sampleTerrainElevation,
  triangulateGcpFromMarks,
} from '../lib/geospatial/terrainEngine';
import {
  applyInfiniteCursorZoom,
  applyPivotOrbit,
  buildPointSpatialGrid,
  pickMeshVertexFast,
  pickPointInSpatialGrid,
  type PickHit,
  type PointSpatialGrid,
} from '../lib/photogrammetry/rayCloudPicker';
import { triggerFileDownload } from '../lib/exporters/orthoExporter';
import { buildWorldToCamMatrix } from '../lib/photogrammetry/sfmMath';

export interface RayCloudLayersState {
  cameras: boolean;
  tiePoints: boolean;
  gcps: boolean;
  denseCloud: boolean;
  disabledPoints: boolean;
  mesh: boolean;
  contours: boolean;
}

type CloudEditTool = 'none' | 'polygon' | 'box' | 'orbit';
type SelectionOp = 'new' | 'add' | 'subtract';

interface RayCloudViewportProps {
  terrain: TerrainDataset;
  images: DroneImage[];
  gcps: GroundControlPoint[];
  contours: ContourLine[];
  layers: RayCloudLayersState;
  completedSteps: StepCompletion;
  measurements: MeasurementItem[];
  onAddMeasurement: (item: MeasurementItem) => void;
  onUpdateMeasurement: (id: string, patch: Partial<MeasurementItem>) => void;
  onDeleteMeasurement: (id: string) => void;
  onUpdatePointDisabledMask: (nextMask: Uint8Array, rebuildSurface?: boolean) => void;
  onEnsureDenseCloudVisible?: () => void;
  activeCRS: CRSDefinition;
  siteCalibration: LocalSiteCalibration;
  unitSystem: UnitSystem;
  onUnitSystemChange: (u: UnitSystem) => void;
  selectedGcpId: string | null;
  camera?: CameraIntrinsics;
  onReoptimizeBundle?: () => string | void;
}

const M3_TO_YD3 = 1.30795062;
const M2_TO_FT2 = METERS_TO_US_FT * METERS_TO_US_FT;

const _targetPos = new THREE.Vector3();
const _targetLook = new THREE.Vector3();

function disposeGroupDeep(grp: THREE.Group): void {
  const disposableGeoms = new Set<THREE.BufferGeometry>();
  const disposableMats = new Set<THREE.Material>();
  const disposableTex = new Set<THREE.Texture>();

  grp.traverse((obj) => {
    const meshLike = obj as THREE.Mesh | THREE.Line | THREE.LineSegments | THREE.Sprite;
    if ('geometry' in meshLike && meshLike.geometry) {
      disposableGeoms.add(meshLike.geometry as THREE.BufferGeometry);
    }
    if ('material' in meshLike && meshLike.material) {
      const mats = Array.isArray(meshLike.material) ? meshLike.material : [meshLike.material];
      for (const m of mats) {
        disposableMats.add(m);
        if ('map' in m && (m as THREE.SpriteMaterial).map) {
          disposableTex.add((m as THREE.SpriteMaterial).map as THREE.Texture);
        }
      }
    }
  });

  while (grp.children.length > 0) grp.remove(grp.children[0]);
  for (const t of disposableTex) t.dispose();
  for (const m of disposableMats) m.dispose();
  for (const g of disposableGeoms) g.dispose();
}

function createGcpLabelSprite(
  text: string,
  bgHex: string,
  borderHex: string,
  textHex: string,
  scaleW: number
): THREE.Sprite {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 56;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = bgHex;
    ctx.strokeStyle = borderHex;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.roundRect(4, 6, canvas.width - 8, canvas.height - 12, 8);
    ctx.fill();
    ctx.stroke();

    ctx.font = 'bold 23px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = textHex;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, canvas.width / 2, canvas.height / 2 + 1, canvas.width - 24);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  const mat = new THREE.SpriteMaterial({
    map: tex,
    transparent: true,
    depthTest: false,
    depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(scaleW, scaleW * (56 / 256), 1);
  sprite.renderOrder = 12;
  return sprite;
}

function buildTerrainGeometry(terrain: TerrainDataset, shading: ShadingMode): THREE.BufferGeometry {
  const { widthM, depthM, gridCols, gridRows, elevations, coverageMask, minElevM, maxElevM } = terrain;
  const geom = new THREE.PlaneGeometry(widthM, depthM, gridCols - 1, gridRows - 1);
  geom.rotateX(-Math.PI / 2);

  const posAttr = geom.attributes.position as THREE.BufferAttribute;
  const count = posAttr.count;
  const colors = new Float32Array(count * 3);
  const elevSpan = Math.max(0.01, maxElevM - minElevM);
  const dxStep = widthM / Math.max(1, gridCols - 1);
  const dzStep = depthM / Math.max(1, gridRows - 1);

  for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
      const idx = r * gridCols + c;
      const h = elevations[idx];
      posAttr.setY(idx, h);

      if (shading === 'elevation') {
        const t = Math.max(0, Math.min(1, (h - minElevM) / elevSpan));
        const [cr, cg, cb] = hypsometricColor(t);
        colors[idx * 3] = cr / 255;
        colors[idx * 3 + 1] = cg / 255;
        colors[idx * 3 + 2] = cb / 255;
      } else if (shading === 'slope') {
        const hL = elevations[r * gridCols + Math.max(0, c - 1)];
        const hR = elevations[r * gridCols + Math.min(gridCols - 1, c + 1)];
        const hU = elevations[Math.max(0, r - 1) * gridCols + c];
        const hD = elevations[Math.min(gridRows - 1, r + 1) * gridCols + c];
        const slope = Math.hypot((hR - hL) / (2 * dxStep), (hD - hU) / (2 * dzStep));
        const t = Math.min(1, slope / 1.15);
        colors[idx * 3] = t < 0.5 ? 0.12 + t * 1.65 : 0.94;
        colors[idx * 3 + 1] = t < 0.5 ? 0.65 + t * 0.12 : 0.72 - (t - 0.5) * 1.15;
        colors[idx * 3 + 2] = t < 0.5 ? 0.54 - t * 0.85 : 0.12;
      } else {
        colors[idx * 3] = 1;
        colors[idx * 3 + 1] = 1;
        colors[idx * 3 + 2] = 1;
      }
    }
  }

  // Filter triangle index buffer to only covered cells so reconstructed mesh has an authentic flight perimeter
  if (coverageMask && coverageMask.length === count && geom.index) {
    const srcIdx = geom.index.array;
    const kept: number[] = [];
    for (let i = 0; i < srcIdx.length; i += 3) {
      const a = srcIdx[i];
      const b = srcIdx[i + 1];
      const c = srcIdx[i + 2];
      if (coverageMask[a] && coverageMask[b] && coverageMask[c]) {
        kept.push(a, b, c);
      }
    }
    geom.setIndex(kept);
  }

  geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geom.computeVertexNormals();
  geom.computeBoundingBox();
  geom.computeBoundingSphere();
  return geom;
}

export const RayCloudViewport: React.FC<RayCloudViewportProps> = ({
  terrain,
  images,
  gcps,
  contours,
  layers,
  completedSteps,
  measurements,
  onAddMeasurement,
  onUpdateMeasurement,
  onDeleteMeasurement,
  onUpdatePointDisabledMask,
  onEnsureDenseCloudVisible,
  activeCRS,
  siteCalibration,
  unitSystem,
  onUnitSystemChange,
  selectedGcpId,
  camera: droneCamera,
  onReoptimizeBundle,
}) => {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const [webglLost, setWebglLost] = useState(false);
  const [reoptBanner, setReoptBanner] = useState<string | null>(null);

  const [shadingMode, setShadingMode] = useState<ShadingMode>('rgb');
  const [pointSizeScale, setPointSizeScale] = useState<number>(() => {
    try {
      const saved = Number(localStorage.getItem('terramesh_raycloud_point_size_v1'));
      if (Number.isFinite(saved) && saved >= 0.2 && saved <= 5.0) return saved;
    } catch {
      // Ignore storage errors
    }
    return 1.0;
  });
  const pointSizeScaleRef = useRef<number>(pointSizeScale);
  pointSizeScaleRef.current = pointSizeScale;
  const [measureMode, setMeasureMode] = useState<MeasurementMode>('orbit');
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [selectedMeasurementId, setSelectedMeasurementId] = useState<string | null>(
    measurements[0]?.id ?? null
  );

  const [draftPoints, setDraftPoints] = useState<SurveyPoint3D[]>([]);
  const [hoverPoint, setHoverPoint] = useState<SurveyPoint3D | null>(null);

  // Interactive Point Cloud Editing state (Polygon/Box selection + Disabled layer assignment)
  const [cloudEditTool, setCloudEditTool] = useState<CloudEditTool>('none');
  const [selectionOp, setSelectionOp] = useState<SelectionOp>('new');
  const [selectedCount, setSelectedCount] = useState(0);
  const [selectedDisabledCount, setSelectedDisabledCount] = useState(0);
  const [lassoPolyPx, setLassoPolyPx] = useState<Array<{ x: number; y: number }>>([]);
  const [lassoCursorPx, setLassoCursorPx] = useState<{ x: number; y: number } | null>(null);
  const [boxDragPx, setBoxDragPx] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);
  const [undoDepth, setUndoDepth] = useState(0);
  const [gpuDisplayedCount, setGpuDisplayedCount] = useState(0);

  const selectedMaskRef = useRef<Uint8Array>(new Uint8Array(0));
  const undoStackRef = useRef<Array<{ indices: Int32Array; prevVals: Uint8Array }>>([]);
  const activeIndicesRef = useRef<Int32Array>(new Int32Array(0));
  const disabledIndicesRef = useRef<Int32Array>(new Int32Array(0));
  const activeBaseColorsRef = useRef<Uint8Array>(new Uint8Array(0));
  const disabledBaseColorsRef = useRef<Uint8Array>(new Uint8Array(0));
  const activeCloudGridRef = useRef<PointSpatialGrid | null>(null);
  const disabledCloudGridRef = useRef<PointSpatialGrid | null>(null);
  const tiePointsGridRef = useRef<PointSpatialGrid | null>(null);

  const measureModeRef = useRef<MeasurementMode>(measureMode);
  measureModeRef.current = measureMode;
  const cloudEditToolRef = useRef<CloudEditTool>(cloudEditTool);
  cloudEditToolRef.current = cloudEditTool;
  const selectionOpRef = useRef<SelectionOp>(selectionOp);
  selectionOpRef.current = selectionOp;
  const terrainRef = useRef<TerrainDataset>(terrain);
  terrainRef.current = terrain;
  const layersRef = useRef<RayCloudLayersState>(layers);
  layersRef.current = layers;
  const lassoPolyRef = useRef<Array<{ x: number; y: number }>>(lassoPolyPx);
  lassoPolyRef.current = lassoPolyPx;
  const boxDragRef = useRef<{ x0: number; y0: number; x1: number; y1: number } | null>(boxDragPx);
  boxDragRef.current = boxDragPx;

  const sceneRefs = useRef<{
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    renderer: THREE.WebGLRenderer;
    controls: OrbitControls;
    keyLight: THREE.DirectionalLight;
    gridHelper: THREE.GridHelper;
    terrainMesh: THREE.Mesh;
    tiePointsObj: THREE.Points;
    pointCloudObj: THREE.Points;
    disabledCloudObj: THREE.Points;
    camerasGroup: THREE.Group;
    gcpsGroup: THREE.Group;
    contoursGroup: THREE.Group;
    measurementsGroup: THREE.Group;
    draftGroup: THREE.Group;
    hoverMarker: THREE.Mesh;
    orthoTexture: THREE.CanvasTexture;
    lastFramedSpan: number;
    requestRender: () => void;
    flyTo: (pos: [number, number, number], target: [number, number, number]) => void;
  } | null>(null);

  // Initialize Three.js Scene ONCE
  useEffect(() => {
    const container = canvasMountRef.current;
    if (!container) return;

    const isSoftwareGl = (() => {
      const gl = document.createElement('canvas').getContext('webgl2');
      if (!gl) return true;
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
      const gpu = String(gl.getParameter(param));
      gl.getExtension('WEBGL_lose_context')?.loseContext();
      return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
    })();

    const width = Math.max(300, container.clientWidth);
    const height = Math.max(300, container.clientHeight);
    const initSpan = Math.max(80, terrain.widthM, terrain.depthM);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color('#0d1117');
    scene.fog = new THREE.FogExp2('#0d1117', 0.0008);

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.5, Math.max(2500, initSpan * 12));
    camera.position.set(initSpan * 0.65, initSpan * 0.58, initSpan * 0.68);

    const renderer = new THREE.WebGLRenderer({
      antialias: !isSoftwareGl,
      powerPreference: 'high-performance',
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    renderer.setPixelRatio(isSoftwareGl ? 1 : Math.min(window.devicePixelRatio, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = !isSoftwareGl;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const onContextLost = (e: Event) => {
      e.preventDefault();
      setWebglLost(true);
    };
    const onContextRestored = () => {
      setWebglLost(false);
      requestRender();
    };
    renderer.domElement.addEventListener('webglcontextlost', onContextLost);
    renderer.domElement.addEventListener('webglcontextrestored', onContextRestored);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envTex = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environment = envTex;
    pmremGenerator.dispose();

    const hemiLight = new THREE.HemisphereLight('#b9d6ff', '#2a2620', 0.75);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight('#fff4e2', 1.55);
    keyLight.position.set(-initSpan * 0.6, initSpan * 0.9, -initSpan * 0.5);
    if (!isSoftwareGl) {
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(2048, 2048);
      const halfBound = Math.max(120, initSpan * 0.7);
      keyLight.shadow.camera.left = -halfBound;
      keyLight.shadow.camera.right = halfBound;
      keyLight.shadow.camera.top = halfBound;
      keyLight.shadow.camera.bottom = -halfBound;
      keyLight.shadow.camera.near = 10;
      keyLight.shadow.camera.far = Math.max(500, initSpan * 3.5);
      keyLight.shadow.bias = -0.0005;
      keyLight.shadow.normalBias = 0.03;
    }
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight('#7dd3fc', 0.45);
    rimLight.position.set(130, 65, 110);
    scene.add(rimLight);

    const gridHelper = new THREE.GridHelper(Math.max(160, initSpan * 1.4), 28, '#283548', '#17202c');
    gridHelper.position.y = -0.5;
    scene.add(gridHelper);

    // 3D Textured Mesh (Step 2)
    const orthoCanvas = renderOrthomosaicCanvas(terrain, 'rgb', 1024, 1024);
    const orthoTexture = new THREE.CanvasTexture(orthoCanvas);
    orthoTexture.colorSpace = THREE.SRGBColorSpace;
    orthoTexture.anisotropy = renderer.capabilities.getMaxAnisotropy();

    const terrainGeom = buildTerrainGeometry(terrain, 'rgb');
    const terrainMat = new THREE.MeshStandardMaterial({
      map: orthoTexture,
      roughness: 0.9,
      metalness: 0.04,
      vertexColors: false,
      alphaTest: 0.1,
      side: THREE.DoubleSide,
    });
    const terrainMesh = new THREE.Mesh(terrainGeom, terrainMat);
    terrainMesh.receiveShadow = true;
    terrainMesh.castShadow = true;
    terrainMesh.layers.enable(1);
    scene.add(terrainMesh);

    // Step 1: Real Sparse SfM 3D Automatic Tie Points Cloud (updated dynamically from terrain.tiePointPositions)
    const tieGeom = new THREE.BufferGeometry();
    tieGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    tieGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(0), 3));
    const tieMat = new THREE.PointsMaterial({
      size: 1.8,
      sizeAttenuation: true,
      vertexColors: true,
    });
    const tiePointsObj = new THREE.Points(tieGeom, tieMat);
    tiePointsObj.frustumCulled = false;
    scene.add(tiePointsObj);

    // Step 2: Real Dense MVS Point Cloud (Active Layer — normalized Uint8Array colors for 2M-pt VRAM efficiency)
    const pcGeom = new THREE.BufferGeometry();
    pcGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    pcGeom.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(0), 3, true));
    const pcMat = new THREE.PointsMaterial({
      size: 1.05,
      sizeAttenuation: true,
      vertexColors: true,
    });
    const pointCloudObj = new THREE.Points(pcGeom, pcMat);
    pointCloudObj.frustumCulled = false;
    scene.add(pointCloudObj);

    // Step 2: Disabled Point Cloud Layer (excluded from DSM & Contours, rendered crimson when toggled visible)
    const disGeom = new THREE.BufferGeometry();
    disGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    disGeom.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(0), 3, true));
    const disMat = new THREE.PointsMaterial({
      size: 1.15,
      sizeAttenuation: true,
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
    });
    const disabledCloudObj = new THREE.Points(disGeom, disMat);
    disabledCloudObj.frustumCulled = false;
    scene.add(disabledCloudObj);

    const camerasGroup = new THREE.Group();
    const gcpsGroup = new THREE.Group();
    const contoursGroup = new THREE.Group();
    const measurementsGroup = new THREE.Group();
    const draftGroup = new THREE.Group();
    scene.add(camerasGroup, gcpsGroup, contoursGroup, measurementsGroup, draftGroup);

    const hoverMarker = new THREE.Mesh(
      new THREE.SphereGeometry(0.95, 16, 16),
      new THREE.MeshBasicMaterial({ color: '#f59e0b' })
    );
    hoverMarker.visible = false;
    scene.add(hoverMarker);

    // Screen-size-invariant 3D cursor highlight reticle for picked point cloud point / model vertex
    const pickDotGeom = new THREE.SphereGeometry(0.44, 14, 14);
    const pickDotMat = new THREE.MeshBasicMaterial({
      color: '#2dd4bf',
      depthTest: false,
      transparent: true,
      opacity: 0.95,
    });
    const pickRingGeom = new THREE.RingGeometry(0.82, 1.24, 24);
    const pickRingMat = new THREE.MeshBasicMaterial({
      color: '#2dd4bf',
      side: THREE.DoubleSide,
      depthTest: false,
      transparent: true,
      opacity: 0.9,
    });
    const pickHighlightGroup = new THREE.Group();
    const pickDotMesh = new THREE.Mesh(pickDotGeom, pickDotMat);
    const pickRingMesh = new THREE.Mesh(pickRingGeom, pickRingMat);
    pickDotMesh.renderOrder = 26;
    pickRingMesh.renderOrder = 25;
    pickHighlightGroup.add(pickDotMesh, pickRingMesh);
    pickHighlightGroup.visible = false;
    scene.add(pickHighlightGroup);

    const setHighlightVisual = (pos: THREE.Vector3 | null, activePivotMode = false) => {
      if (!pos) {
        pickHighlightGroup.visible = false;
        return;
      }
      pickHighlightGroup.position.copy(pos);
      const col = activePivotMode ? '#f59e0b' : '#2dd4bf';
      pickDotMat.color.set(col);
      pickRingMat.color.set(col);
      pickHighlightGroup.visible = true;
    };

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI - 0.02;
    controls.minDistance = 0.001;
    controls.maxDistance = Infinity;
    controls.enableZoom = false; // Handled by custom infinite cursor-centered zoom (wheel + right-drag)
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.ROTATE,
      MIDDLE: THREE.MOUSE.PAN,
      RIGHT: null as unknown as THREE.MOUSE,
    };
    controls.target.set(0, 2, 0);
    controls.update();

    const syncDynamicClipPlanes = (focusDistHint?: number) => {
      const targetDist = camera.position.distanceTo(controls.target);
      const refDist =
        focusDistHint !== undefined && Number.isFinite(focusDistHint)
          ? Math.min(targetDist, focusDistHint)
          : targetDist;
      const t = terrainRef.current;
      const span = Math.max(80, t.widthM, t.depthM);
      const nextNear = Math.max(0.005, Math.min(0.5, refDist * 0.01));
      const nextFar = Math.max(8000, refDist * 40, span * 25);
      if (
        Math.abs(nextNear - camera.near) > camera.near * 0.05 ||
        Math.abs(nextFar - camera.far) > camera.far * 0.1
      ) {
        camera.near = nextNear;
        camera.far = nextFar;
        camera.updateProjectionMatrix();
      }
    };

    let frameId = 0;
    let renderBusy = false;
    let renderDirty = false;
    let isFlying = false;
    let lastTickMs = performance.now();

    function afterDraw(cb: () => void) {
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
      gl.flush();
      const poll = () => {
        const state = sync && gl.getSyncParameter(sync, gl.SYNC_STATUS);
        if (state === gl.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) gl.deleteSync(sync);
          frameId = window.setTimeout(cb, 80);
        }
      };
      frameId = window.setTimeout(poll, 5);
    }

    function requestRender() {
      if (renderBusy) {
        renderDirty = true;
        return;
      }
      renderBusy = true;
      frameId = requestAnimationFrame((now) => {
        renderDirty = false;
        const dt = Math.min(0.1, (now - lastTickMs) / 1000);
        lastTickMs = now;

        let needsMore = false;
        if (isFlying) {
          const factor = 1 - Math.exp(-6.5 * dt);
          camera.position.lerp(_targetPos, factor);
          controls.target.lerp(_targetLook, factor);
          if (
            camera.position.distanceTo(_targetPos) < 0.25 &&
            controls.target.distanceTo(_targetLook) < 0.25
          ) {
            camera.position.copy(_targetPos);
            controls.target.copy(_targetLook);
            isFlying = false;
          } else {
            needsMore = true;
          }
        }

        if (controls.enabled) {
          const damped = controls.update();
          if (damped && controls.enableDamping) {
            needsMore = true;
          }
        }

        // Keep cursor highlight reticle crisp & ~9px regardless of zoom distance
        if (pickHighlightGroup.visible) {
          const dist = Math.max(0.01, camera.position.distanceTo(pickHighlightGroup.position));
          const vpH = Math.max(200, renderer.domElement.clientHeight);
          const worldPerPx =
            (2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5))) / vpH;
          const reticleRadius = Math.max(0.001, worldPerPx * 7.5);
          pickHighlightGroup.scale.setScalar(reticleRadius);
          pickHighlightGroup.quaternion.copy(camera.quaternion);
        }

        renderer.render(scene, camera);

        const done = () => {
          renderBusy = false;
          if (renderDirty || needsMore) requestRender();
        };
        if (isSoftwareGl) afterDraw(done);
        else done();
      });
    }

    function flyTo(pos: [number, number, number], target: [number, number, number]) {
      _targetPos.set(pos[0], pos[1], pos[2]);
      _targetLook.set(target[0], target[1], target[2]);
      if (isSoftwareGl) {
        camera.position.copy(_targetPos);
        controls.target.copy(_targetLook);
        controls.update();
        syncDynamicClipPlanes();
        isFlying = false;
      } else {
        isFlying = true;
      }
      requestRender();
    }

    controls.addEventListener('start', () => {
      isFlying = false;
    });
    controls.addEventListener('change', () => {
      syncDynamicClipPlanes();
      requestRender();
    });

    const raycaster = new THREE.Raycaster();
    raycaster.layers.set(1);
    const pointerNdc = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };
    let lastMoveRaycast = 0;

    // Active custom navigation states (infinite cursor-centered zoom + highlighted-point pivot orbit)
    let rightZoomActive = false;
    let rightZoomPointerId = -1;
    let rightZoomAnchor = new THREE.Vector3();
    let rightZoomRayDir = new THREE.Vector3();
    let pivotOrbitActive = false;
    let pivotOrbitPointerId = -1;
    let pivotOrbitMoved = false;
    let activePivot = new THREE.Vector3();
    let prevDragPos = { x: 0, y: 0 };
    let lastCursorHit: PickHit | null = null;

    const getCursorRay = (
      clientX: number,
      clientY: number
    ): { origin: THREE.Vector3; dir: THREE.Vector3; lx: number; ly: number; w: number; h: number } => {
      const rect = renderer.domElement.getBoundingClientRect();
      const lx = clientX - rect.left;
      const ly = clientY - rect.top;
      const w = Math.max(1, rect.width);
      const h = Math.max(1, rect.height);
      pointerNdc.x = (lx / w) * 2 - 1;
      pointerNdc.y = -(ly / h) * 2 + 1;
      camera.updateMatrixWorld();
      raycaster.setFromCamera(pointerNdc, camera);
      return {
        origin: raycaster.ray.origin.clone(),
        dir: raycaster.ray.direction.clone(),
        lx,
        ly,
        w,
        h,
      };
    };

    const pickHighlightedUnderCursor = (clientX: number, clientY: number): PickHit | null => {
      const anyPointCloudVisible =
        pointCloudObj.visible || disabledCloudObj.visible || tiePointsObj.visible;
      const meshVisible = terrainMesh.visible;
      if (!anyPointCloudVisible && !meshVisible) return null;

      const { origin, dir, lx, ly, w, h } = getCursorRay(clientX, clientY);

      let bestPointHit: PickHit | null = null;
      if (pointCloudObj.visible && activeCloudGridRef.current) {
        bestPointHit = pickPointInSpatialGrid(
          activeCloudGridRef.current,
          origin,
          dir,
          camera,
          lx,
          ly,
          w,
          h,
          'point_cloud',
          16
        );
      }
      if (disabledCloudObj.visible && disabledCloudGridRef.current) {
        const disHit = pickPointInSpatialGrid(
          disabledCloudGridRef.current,
          origin,
          dir,
          camera,
          lx,
          ly,
          w,
          h,
          'point_cloud',
          16
        );
        if (disHit && (!bestPointHit || disHit.camDist < bestPointHit.camDist)) {
          bestPointHit = disHit;
        }
      }
      if (tiePointsObj.visible && tiePointsGridRef.current && !bestPointHit) {
        bestPointHit = pickPointInSpatialGrid(
          tiePointsGridRef.current,
          origin,
          dir,
          camera,
          lx,
          ly,
          w,
          h,
          'tie_points',
          18
        );
      }

      let meshHit: PickHit | null = null;
      if (meshVisible) {
        meshHit = pickMeshVertexFast(origin, dir, terrainRef.current);
      }

      if (bestPointHit && meshHit) {
        return bestPointHit.camDist <= meshHit.camDist * 1.03 ? bestPointHit : meshHit;
      }
      return bestPointHit ?? meshHit;
    };

    const getFallbackZoomAnchor = (origin: THREE.Vector3, dir: THREE.Vector3): THREE.Vector3 => {
      const targetDist = Math.max(0.5, camera.position.distanceTo(controls.target));
      if (Math.abs(dir.y) > 1e-4) {
        const tPlane = (controls.target.y - origin.y) / dir.y;
        if (tPlane > 0.05 && tPlane < targetDist * 4.5) {
          return origin.clone().addScaledVector(dir, tPlane);
        }
      }
      return origin.clone().addScaledVector(dir, targetDist);
    };

    const getTerrainHit = (ev: PointerEvent | MouseEvent): SurveyPoint3D | null => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointerNdc.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObject(terrainMesh, false);
      if (hits.length > 0) {
        const pt = hits[0].point;
        return { x: pt.x, y: pt.y, z: pt.z };
      }
      return null;
    };

    const onPointerMove = (ev: PointerEvent) => {
      const editTool = cloudEditToolRef.current;

      // Active Right-Button Infinite Zoom Drag
      if (rightZoomActive) {
        const dy = ev.clientY - prevDragPos.y;
        prevDragPos = { x: ev.clientX, y: ev.clientY };
        if (dy !== 0) {
          isFlying = false;
          const zoomFactor = Math.exp(dy * 0.0085);
          applyInfiniteCursorZoom(
            camera.position,
            controls.target,
            rightZoomAnchor,
            rightZoomRayDir,
            zoomFactor
          );
          camera.lookAt(controls.target);
          syncDynamicClipPlanes(camera.position.distanceTo(rightZoomAnchor));
          requestRender();
        }
        return;
      }

      // Active Left-Button Pivot Orbit around Highlighted Point / Model Vertex
      if (pivotOrbitActive) {
        const dx = ev.clientX - prevDragPos.x;
        const dy = ev.clientY - prevDragPos.y;
        const totalDrag = Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y);
        const minThreshold =
          measureModeRef.current !== 'orbit' || editTool === 'polygon' ? 3 : 0;
        if (totalDrag > minThreshold) {
          pivotOrbitMoved = true;
          isFlying = false;
          const rotateSpeed = (2 * Math.PI) / Math.max(420, renderer.domElement.clientHeight);
          applyPivotOrbit(
            camera.position,
            controls.target,
            activePivot,
            -dx * rotateSpeed,
            -dy * rotateSpeed
          );
          camera.lookAt(controls.target);
          syncDynamicClipPlanes(camera.position.distanceTo(activePivot));
          setHighlightVisual(activePivot, true);
          requestRender();
        }
        prevDragPos = { x: ev.clientX, y: ev.clientY };
        return;
      }

      if (editTool === 'polygon' || editTool === 'box') {
        const rect = renderer.domElement.getBoundingClientRect();
        const lx = ev.clientX - rect.left;
        const ly = ev.clientY - rect.top;
        if (editTool === 'polygon' && lassoPolyRef.current.length > 0) {
          setLassoCursorPx({ x: lx, y: ly });
        } else if (editTool === 'box' && boxDragRef.current) {
          setBoxDragPx({ ...boxDragRef.current, x1: lx, y1: ly });
        }
        return;
      }

      // Don't re-pick while middle-mouse panning or OrbitControls dragging
      if (ev.buttons !== 0) return;

      const now = performance.now();
      if (now - lastMoveRaycast < 32) return;
      lastMoveRaycast = now;

      const hit = pickHighlightedUnderCursor(ev.clientX, ev.clientY);
      lastCursorHit = hit;

      if (hit) {
        setHoverPoint({ x: hit.point.x, y: hit.point.y, z: hit.point.z });
        if (measureModeRef.current !== 'orbit' && terrainMesh.visible) {
          hoverMarker.position.set(hit.point.x, hit.point.y + 0.35, hit.point.z);
          hoverMarker.visible = true;
          setHighlightVisual(null);
        } else {
          hoverMarker.visible = false;
          setHighlightVisual(hit.point, false);
        }
        requestRender();
      } else {
        let changed = false;
        if (hoverMarker.visible) {
          hoverMarker.visible = false;
          changed = true;
        }
        if (pickHighlightGroup.visible) {
          setHighlightVisual(null);
          changed = true;
        }
        if (changed) requestRender();
      }
    };

    const onPointerDown = (ev: PointerEvent) => {
      pointerDownPos = { x: ev.clientX, y: ev.clientY };
      prevDragPos = { x: ev.clientX, y: ev.clientY };
      isFlying = false;

      if (cloudEditToolRef.current === 'box' && ev.button === 0) {
        const rect = renderer.domElement.getBoundingClientRect();
        const lx = ev.clientX - rect.left;
        const ly = ev.clientY - rect.top;
        setBoxDragPx({ x0: lx, y0: ly, x1: lx, y1: ly });
        return;
      }

      // Right Mouse Button -> Infinite Cursor-Centered Zoom Drag
      if (ev.button === 2) {
        ev.stopImmediatePropagation();
        const { origin, dir } = getCursorRay(ev.clientX, ev.clientY);
        const hit = pickHighlightedUnderCursor(ev.clientX, ev.clientY);
        lastCursorHit = hit;
        rightZoomAnchor.copy(hit ? hit.point : getFallbackZoomAnchor(origin, dir));
        rightZoomRayDir.copy(dir);
        rightZoomActive = true;
        rightZoomPointerId = ev.pointerId;
        controls.enabled = false;
        try {
          renderer.domElement.setPointerCapture(ev.pointerId);
        } catch {
          // Ignore capture errors
        }
        if (hit) {
          setHighlightVisual(hit.point, true);
          requestRender();
        }
        return;
      }

      // Left Mouse Button -> Orbit using highlighted point/model vertex as 3D pivot
      if (ev.button === 0 && cloudEditToolRef.current !== 'box') {
        const hit = pickHighlightedUnderCursor(ev.clientX, ev.clientY);
        lastCursorHit = hit;
        if (hit) {
          ev.stopImmediatePropagation();
          activePivot.copy(hit.point);
          pivotOrbitActive = true;
          pivotOrbitPointerId = ev.pointerId;
          pivotOrbitMoved = false;
          controls.enabled = false;
          try {
            renderer.domElement.setPointerCapture(ev.pointerId);
          } catch {
            // Ignore capture errors
          }
          setHighlightVisual(hit.point, true);
          requestRender();
        }
      }
    };

    const finishCustomDrag = (pointerId: number) => {
      let ended = false;
      if (rightZoomActive && (pointerId < 0 || pointerId === rightZoomPointerId)) {
        rightZoomActive = false;
        rightZoomPointerId = -1;
        ended = true;
      }
      if (pivotOrbitActive && (pointerId < 0 || pointerId === pivotOrbitPointerId)) {
        pivotOrbitActive = false;
        pivotOrbitPointerId = -1;
        ended = true;
      }
      if (ended) {
        if (pointerId >= 0) {
          try {
            if (renderer.domElement.hasPointerCapture(pointerId)) {
              renderer.domElement.releasePointerCapture(pointerId);
            }
          } catch {
            // Ignore release errors
          }
        }
        controls.enabled = true;
        controls.update();
        if (lastCursorHit) {
          setHighlightVisual(lastCursorHit.point, false);
        } else {
          setHighlightVisual(null);
        }
        requestRender();
      }
    };

    const onPointerUp = (ev: PointerEvent) => {
      const wasRightZoom = rightZoomActive && ev.pointerId === rightZoomPointerId;
      const wasPivotMoved = pivotOrbitActive && pivotOrbitMoved;
      finishCustomDrag(ev.pointerId);
      if (wasRightZoom || wasPivotMoved) return;

      const editTool = cloudEditToolRef.current;
      if (editTool === 'box' && ev.button === 0 && boxDragRef.current) {
        const b = boxDragRef.current;
        setBoxDragPx(null);
        const w = Math.abs(b.x1 - b.x0);
        const h = Math.abs(b.y1 - b.y0);
        if (w >= 4 && h >= 4) {
          const rect = renderer.domElement.getBoundingClientRect();
          const minX = (Math.min(b.x0, b.x1) / rect.width) * 2 - 1;
          const maxX = (Math.max(b.x0, b.x1) / rect.width) * 2 - 1;
          const minY = -((Math.max(b.y0, b.y1) / rect.height) * 2 - 1);
          const maxY = -((Math.min(b.y0, b.y1) / rect.height) * 2 - 1);
          applyScreenBoxSelectionRef.current(minX, maxX, minY, maxY);
        }
        return;
      }

      if (editTool === 'polygon') {
        if (ev.button === 0) {
          const dragDist = Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y);
          if (dragDist <= 5) {
            const rect = renderer.domElement.getBoundingClientRect();
            const pt = { x: ev.clientX - rect.left, y: ev.clientY - rect.top };
            setLassoPolyPx((prev) => [...prev, pt]);
            setLassoCursorPx(pt);
          }
        }
        return;
      }

      if (editTool === 'orbit') return;
      if (ev.button !== 0 || measureModeRef.current === 'orbit' || !terrainMesh.visible) return;
      const dragDist = Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y);
      if (dragDist > 5) return;
      const hit = getTerrainHit(ev);
      if (hit) {
        setDraftPoints((prev) => [...prev, hit]);
      }
    };

    const onPointerCancel = (ev: PointerEvent) => {
      finishCustomDrag(ev.pointerId);
    };

    const onWheel = (ev: WheelEvent) => {
      ev.preventDefault();
      isFlying = false;
      const { origin, dir } = getCursorRay(ev.clientX, ev.clientY);
      const hit = pickHighlightedUnderCursor(ev.clientX, ev.clientY);
      lastCursorHit = hit;
      const anchor = hit ? hit.point : getFallbackZoomAnchor(origin, dir);
      const clampedDy = Math.max(-160, Math.min(160, ev.deltaY));
      const zoomFactor = Math.exp(clampedDy * 0.002);

      applyInfiniteCursorZoom(camera.position, controls.target, anchor, dir, zoomFactor);
      camera.lookAt(controls.target);
      syncDynamicClipPlanes(camera.position.distanceTo(anchor));
      if (hit) {
        setHighlightVisual(hit.point, false);
        setHoverPoint({ x: hit.point.x, y: hit.point.y, z: hit.point.z });
      }
      requestRender();
    };

    const onDoubleClick = () => {
      if (cloudEditToolRef.current === 'polygon' && lassoPolyRef.current.length >= 3) {
        commitPolygonSelectionRef.current();
      }
    };

    const onContextMenu = (ev: MouseEvent) => {
      ev.preventDefault();
      const dragDist = Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y);
      if (
        dragDist <= 5 &&
        cloudEditToolRef.current === 'polygon' &&
        lassoPolyRef.current.length >= 3
      ) {
        commitPolygonSelectionRef.current();
      }
    };

    // Prevent browser/Windows middle-click autoscroll icon while dragging Middle Mouse to Pan
    const onMouseDown = (ev: MouseEvent) => {
      if (ev.button === 1) {
        ev.preventDefault();
      }
    };

    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerdown', onPointerDown, true);
    renderer.domElement.addEventListener('pointerup', onPointerUp);
    renderer.domElement.addEventListener('pointercancel', onPointerCancel);
    renderer.domElement.addEventListener('wheel', onWheel, { passive: false });
    renderer.domElement.addEventListener('dblclick', onDoubleClick);
    renderer.domElement.addEventListener('contextmenu', onContextMenu);
    renderer.domElement.addEventListener('mousedown', onMouseDown);

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const rw = Math.max(200, Math.floor(entry.contentRect.width));
        const rh = Math.max(200, Math.floor(entry.contentRect.height));
        camera.aspect = rw / rh;
        camera.updateProjectionMatrix();
        renderer.setSize(rw, rh);
        requestRender();
      }
    });
    resizeObserver.observe(container);

    if (!isSoftwareGl) {
      renderer.compile(scene, camera);
    }

    sceneRefs.current = {
      scene,
      camera,
      renderer,
      controls,
      keyLight,
      gridHelper,
      terrainMesh,
      tiePointsObj,
      pointCloudObj,
      disabledCloudObj,
      camerasGroup,
      gcpsGroup,
      contoursGroup,
      measurementsGroup,
      draftGroup,
      hoverMarker,
      orthoTexture,
      lastFramedSpan: initSpan,
      requestRender,
      flyTo,
    };

    requestRender();

    return () => {
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('pointermove', onPointerMove);
      renderer.domElement.removeEventListener('pointerdown', onPointerDown, true);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('pointercancel', onPointerCancel);
      renderer.domElement.removeEventListener('wheel', onWheel);
      renderer.domElement.removeEventListener('dblclick', onDoubleClick);
      renderer.domElement.removeEventListener('contextmenu', onContextMenu);
      renderer.domElement.removeEventListener('mousedown', onMouseDown);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      disposeGroupDeep(gcpsGroup);
      pickDotGeom.dispose();
      pickDotMat.dispose();
      pickRingGeom.dispose();
      pickRingMat.dispose();
      terrainGeom.dispose();
      terrainMat.dispose();
      orthoTexture.dispose();
      tieGeom.dispose();
      tieMat.dispose();
      pcGeom.dispose();
      pcMat.dispose();
      disGeom.dispose();
      disMat.dispose();
      envTex.dispose();
      renderer.dispose();
      sceneRefs.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Update terrain geometry, shading, real Step 1 tie points, real Step 2 dense point cloud, and scene framing
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;

    const span = Math.max(60, terrain.widthM, terrain.depthM);

    // Update grid & shadow bounds to match real survey footprint
    const gridScale = Math.max(0.5, (span * 1.45) / 160);
    refs.gridHelper.scale.set(gridScale, 1, gridScale);
    refs.gridHelper.position.y = Math.min(-0.5, terrain.minElevM - 2.0);
    refs.controls.maxDistance = Infinity;
    refs.camera.far = Math.max(8000, span * 25);
    refs.camera.updateProjectionMatrix();
    if (refs.keyLight.castShadow) {
      const halfBound = Math.max(120, span * 0.72);
      refs.keyLight.shadow.camera.left = -halfBound;
      refs.keyLight.shadow.camera.right = halfBound;
      refs.keyLight.shadow.camera.top = halfBound;
      refs.keyLight.shadow.camera.bottom = -halfBound;
      refs.keyLight.shadow.camera.far = Math.max(500, span * 3.5);
      refs.keyLight.shadow.camera.updateProjectionMatrix();
    }

    // Re-frame camera cleanly if survey footprint size changed substantially (e.g. after Step 1 computes real extent)
    if (Math.abs(span - refs.lastFramedSpan) / Math.max(1, refs.lastFramedSpan) > 0.35) {
      refs.lastFramedSpan = span;
      refs.flyTo([span * 0.65, span * 0.58, span * 0.68], [0, (terrain.minElevM + terrain.maxElevM) * 0.5, 0]);
    }

    // Update 3D Textured Mesh
    const newGeom = buildTerrainGeometry(terrain, shadingMode);
    refs.terrainMesh.geometry.dispose();
    refs.terrainMesh.geometry = newGeom;

    const mat = refs.terrainMesh.material as THREE.MeshStandardMaterial;
    if (shadingMode === 'rgb') {
      const maxGpuTex = Math.min(4096, refs.renderer.capabilities.maxTextureSize || 4096);
      const rawW = terrain.orthoWidth ?? 2048;
      const rawH =
        terrain.orthoHeight ?? Math.round((rawW * terrain.depthM) / Math.max(1, terrain.widthM));
      const scale = Math.min(1, maxGpuTex / Math.max(1, rawW, rawH));
      const texW = Math.max(512, Math.round(rawW * scale));
      const texH = Math.max(512, Math.round(rawH * scale));
      const orthoCanvas = renderOrthomosaicCanvas(terrain, 'rgb', texW, texH);
      const nextTex = new THREE.CanvasTexture(orthoCanvas);
      nextTex.colorSpace = THREE.SRGBColorSpace;
      nextTex.anisotropy = refs.renderer.capabilities.getMaxAnisotropy();
      refs.orthoTexture.dispose();
      refs.orthoTexture = nextTex;
      mat.map = nextTex;
      mat.vertexColors = false;
      mat.alphaTest = 0.1;
    } else {
      mat.map = null;
      mat.vertexColors = true;
      mat.alphaTest = 0;
    }
    mat.needsUpdate = true;

    // Update Step 1: Real SfM 3D Automatic Tie Points
    const tieGeom = refs.tiePointsObj.geometry;
    tieGeom.setAttribute('position', new THREE.BufferAttribute(terrain.tiePointPositions, 3));
    const tieNormCols = new Float32Array(terrain.tiePointCount * 3);
    for (let i = 0; i < terrain.tiePointCount; i++) {
      tieNormCols[i * 3] = Math.min(1, terrain.tiePointColors[i * 3] / 255 * 0.72 + 0.28);
      tieNormCols[i * 3 + 1] = Math.min(1, terrain.tiePointColors[i * 3 + 1] / 255 * 0.72 + 0.25);
      tieNormCols[i * 3 + 2] = Math.min(1, terrain.tiePointColors[i * 3 + 2] / 255 * 0.72 + 0.16);
    }
    tieGeom.setAttribute('color', new THREE.BufferAttribute(tieNormCols, 3));
    tieGeom.computeBoundingSphere();
    tiePointsGridRef.current =
      terrain.tiePointCount > 0 ? buildPointSpatialGrid(terrain.tiePointPositions, 120_000, 48) : null;
    (refs.tiePointsObj.material as THREE.PointsMaterial).size =
      Math.max(0.8, Math.min(3.5, span * 0.01)) * pointSizeScaleRef.current;

    // Update Step 2: Real Dense MVS Point Cloud split into Active & Disabled layers (Uint8Array normalized colors).
    // For massive 20M–100M+ point clouds, automatically render a uniform 3.5M-point GPU LOD subset so
    // WebGL orbits at 60 FPS with ~52 MB VRAM while 100% of ALL points stay active for DSM, edits & LAS!
    const MAX_GPU_DISPLAY_POINTS = 3_500_000;
    const totalPts = terrain.pointCloudCount;
    const disabledMask = terrain.pointDisabledMask;
    let activeCnt = 0;
    let disabledCnt = 0;
    for (let i = 0; i < totalPts; i++) {
      if (disabledMask && disabledMask[i] === 1) disabledCnt++;
      else activeCnt++;
    }

    if (selectedMaskRef.current.length !== totalPts) {
      selectedMaskRef.current = new Uint8Array(totalPts);
      undoStackRef.current = [];
      setUndoDepth(0);
      setSelectedCount(0);
      setSelectedDisabledCount(0);
    }

    const lodRatio = totalPts > MAX_GPU_DISPLAY_POINTS ? MAX_GPU_DISPLAY_POINTS / totalPts : 1;
    const targetActiveGpu =
      lodRatio < 1 ? Math.min(activeCnt, Math.ceil(activeCnt * lodRatio)) : activeCnt;
    const targetDisabledGpu =
      lodRatio < 1 ? Math.min(disabledCnt, Math.ceil(disabledCnt * lodRatio)) : disabledCnt;

    const activePos = new Float32Array(targetActiveGpu * 3);
    const activeBaseCol = new Uint8Array(targetActiveGpu * 3);
    const activeCol = new Uint8Array(targetActiveGpu * 3);
    const activeIdx = new Int32Array(targetActiveGpu);

    const disabledPos = new Float32Array(targetDisabledGpu * 3);
    const disabledBaseCol = new Uint8Array(targetDisabledGpu * 3);
    const disabledCol = new Uint8Array(targetDisabledGpu * 3);
    const disabledIdx = new Int32Array(targetDisabledGpu);

    const elevSpan = Math.max(0.01, terrain.maxElevM - terrain.minElevM);
    const selMask = selectedMaskRef.current;
    const posSrc = terrain.pointPositions;
    const colSrc = terrain.pointColors;
    let ai = 0;
    let di = 0;
    let activeAcc = 0;
    let disabledAcc = 0;

    for (let i = 0; i < totalPts; i++) {
      const isDis = disabledMask ? disabledMask[i] === 1 : false;

      if (isDis) {
        if (lodRatio < 1) {
          disabledAcc += lodRatio;
          if (disabledAcc < 1 || di >= targetDisabledGpu) continue;
          disabledAcc -= 1;
        }
        const i3 = i * 3;
        const d3 = di * 3;
        const isSel = selMask[i] === 1;
        disabledIdx[di] = i;
        disabledPos[d3] = posSrc[i3];
        disabledPos[d3 + 1] = posSrc[i3 + 1];
        disabledPos[d3 + 2] = posSrc[i3 + 2];
        disabledBaseCol[d3] = 244;
        disabledBaseCol[d3 + 1] = 63;
        disabledBaseCol[d3 + 2] = 94;
        disabledCol[d3] = isSel ? 255 : 244;
        disabledCol[d3 + 1] = isSel ? 210 : 63;
        disabledCol[d3 + 2] = isSel ? 60 : 94;
        di++;
      } else {
        if (lodRatio < 1) {
          activeAcc += lodRatio;
          if (activeAcc < 1 || ai >= targetActiveGpu) continue;
          activeAcc -= 1;
        }
        const i3 = i * 3;
        const a3 = ai * 3;
        const py = posSrc[i3 + 1];
        const isSel = selMask[i] === 1;
        activeIdx[ai] = i;
        activePos[a3] = posSrc[i3];
        activePos[a3 + 1] = py;
        activePos[a3 + 2] = posSrc[i3 + 2];
        let cr: number, cg: number, cb: number;
        if (shadingMode === 'elevation') {
          const [r, g, b] = hypsometricColor(
            Math.max(0, Math.min(1, (py - terrain.minElevM) / elevSpan))
          );
          cr = r;
          cg = g;
          cb = b;
        } else {
          cr = colSrc[i3];
          cg = colSrc[i3 + 1];
          cb = colSrc[i3 + 2];
        }
        activeBaseCol[a3] = cr;
        activeBaseCol[a3 + 1] = cg;
        activeBaseCol[a3 + 2] = cb;
        activeCol[a3] = isSel ? 255 : cr;
        activeCol[a3 + 1] = isSel ? 45 : cg;
        activeCol[a3 + 2] = isSel ? 117 : cb;
        ai++;
      }
    }

    const finalActiveIdx = ai === targetActiveGpu ? activeIdx : activeIdx.subarray(0, ai);
    const finalActivePos = ai === targetActiveGpu ? activePos : activePos.subarray(0, ai * 3);
    const finalActiveBaseCol =
      ai === targetActiveGpu ? activeBaseCol : activeBaseCol.subarray(0, ai * 3);
    const finalActiveCol = ai === targetActiveGpu ? activeCol : activeCol.subarray(0, ai * 3);

    const finalDisabledIdx = di === targetDisabledGpu ? disabledIdx : disabledIdx.subarray(0, di);
    const finalDisabledPos =
      di === targetDisabledGpu ? disabledPos : disabledPos.subarray(0, di * 3);
    const finalDisabledBaseCol =
      di === targetDisabledGpu ? disabledBaseCol : disabledBaseCol.subarray(0, di * 3);
    const finalDisabledCol =
      di === targetDisabledGpu ? disabledCol : disabledCol.subarray(0, di * 3);

    activeIndicesRef.current = finalActiveIdx;
    disabledIndicesRef.current = finalDisabledIdx;
    activeBaseColorsRef.current = finalActiveBaseCol;
    disabledBaseColorsRef.current = finalDisabledBaseCol;
    setGpuDisplayedCount(ai + di);

    const ptSize = Math.max(0.35, Math.min(2.0, span * 0.0045)) * pointSizeScaleRef.current;
    const pcGeom = refs.pointCloudObj.geometry;
    pcGeom.setAttribute('position', new THREE.BufferAttribute(finalActivePos, 3));
    pcGeom.setAttribute('color', new THREE.BufferAttribute(finalActiveCol, 3, true));
    pcGeom.computeBoundingSphere();
    (refs.pointCloudObj.material as THREE.PointsMaterial).size = ptSize;

    const disGeom = refs.disabledCloudObj.geometry;
    disGeom.setAttribute('position', new THREE.BufferAttribute(finalDisabledPos, 3));
    disGeom.setAttribute('color', new THREE.BufferAttribute(finalDisabledCol, 3, true));
    disGeom.computeBoundingSphere();
    (refs.disabledCloudObj.material as THREE.PointsMaterial).size = ptSize * 1.1;

    // Build fast 64x64 XZ spatial pick indices for cursor highlight, zoom-to-point, and pivot orbit
    activeCloudGridRef.current =
      ai > 0 ? buildPointSpatialGrid(finalActivePos, 400_000, 64) : null;
    disabledCloudGridRef.current =
      di > 0 ? buildPointSpatialGrid(finalDisabledPos, 150_000, 64) : null;

    refs.requestRender();
  }, [terrain, shadingMode]);

  // Live point size update (instant GPU uniform update without rebuilding buffers)
  useEffect(() => {
    try {
      localStorage.setItem('terramesh_raycloud_point_size_v1', String(pointSizeScale));
    } catch {
      // Ignore storage errors
    }
    const refs = sceneRefs.current;
    if (!refs) return;
    const span = Math.max(terrain.widthM, terrain.depthM, 80);
    const baseTieSize = Math.max(0.8, Math.min(3.5, span * 0.01));
    const baseDenseSize = Math.max(0.35, Math.min(2.0, span * 0.0045));

    (refs.tiePointsObj.material as THREE.PointsMaterial).size = baseTieSize * pointSizeScale;
    (refs.pointCloudObj.material as THREE.PointsMaterial).size = baseDenseSize * pointSizeScale;
    (refs.disabledCloudObj.material as THREE.PointsMaterial).size =
      baseDenseSize * 1.1 * pointSizeScale;
    refs.requestRender();
  }, [pointSizeScale, terrain.widthM, terrain.depthM]);

  // Apply Pix4D step-gated layer visibility
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    refs.camerasGroup.visible = layers.cameras;
    refs.tiePointsObj.visible = completedSteps.step1 && layers.tiePoints && terrain.tiePointCount > 0;
    refs.gcpsGroup.visible = layers.gcps;
    refs.pointCloudObj.visible = completedSteps.step2 && layers.denseCloud && terrain.pointCloudCount > 0;
    refs.disabledCloudObj.visible =
      completedSteps.step2 && layers.disabledPoints && disabledIndicesRef.current.length > 0;
    refs.terrainMesh.visible = completedSteps.step2 && layers.mesh && Boolean(terrain.hasReconstructedSurface);
    refs.contoursGroup.visible = completedSteps.step3 && layers.contours;
    refs.measurementsGroup.visible = completedSteps.step2;
    refs.requestRender();
  }, [
    layers,
    completedSteps,
    terrain.tiePointCount,
    terrain.pointCloudCount,
    terrain.hasReconstructedSurface,
    terrain.pointDisabledMask,
  ]);

  // Disable left-drag orbit while dragging a Box selection so marquee selection feels effortless
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    refs.controls.mouseButtons.LEFT =
      cloudEditTool === 'box' ? (null as unknown as THREE.MOUSE) : THREE.MOUSE.ROTATE;
  }, [cloudEditTool]);

  // Repaint magenta/gold selection highlight directly into the Uint8Array GPU color attributes (< 4ms for 1M pts)
  const syncSelectionHighlights = () => {
    const refs = sceneRefs.current;
    const t = terrainRef.current;
    const selMask = selectedMaskRef.current;
    const disMask = t.pointDisabledMask;

    let totalSel = 0;
    let disSel = 0;
    for (let i = 0; i < selMask.length; i++) {
      if (selMask[i] === 1) {
        totalSel++;
        if (disMask && disMask[i] === 1) disSel++;
      }
    }
    setSelectedCount(totalSel);
    setSelectedDisabledCount(disSel);

    if (!refs) return;

    const aIdx = activeIndicesRef.current;
    const aBase = activeBaseColorsRef.current;
    const aAttr = refs.pointCloudObj.geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (aAttr && aAttr.array instanceof Uint8Array && aAttr.array.length === aBase.length) {
      const dst = aAttr.array;
      for (let k = 0; k < aIdx.length; k++) {
        const o = k * 3;
        if (selMask[aIdx[k]] === 1) {
          dst[o] = 255;
          dst[o + 1] = 45;
          dst[o + 2] = 117;
        } else {
          dst[o] = aBase[o];
          dst[o + 1] = aBase[o + 1];
          dst[o + 2] = aBase[o + 2];
        }
      }
      aAttr.needsUpdate = true;
    }

    const dIdx = disabledIndicesRef.current;
    const dBase = disabledBaseColorsRef.current;
    const dAttr = refs.disabledCloudObj.geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (dAttr && dAttr.array instanceof Uint8Array && dAttr.array.length === dBase.length) {
      const dst = dAttr.array;
      for (let k = 0; k < dIdx.length; k++) {
        const o = k * 3;
        if (selMask[dIdx[k]] === 1) {
          dst[o] = 255;
          dst[o + 1] = 210;
          dst[o + 2] = 60;
        } else {
          dst[o] = dBase[o];
          dst[o + 1] = dBase[o + 1];
          dst[o + 2] = dBase[o + 2];
        }
      }
      dAttr.needsUpdate = true;
    }

    refs.requestRender();
  };

  // Zero-GC scalar ViewProjection selection kernel (~15ms per 1,000,000 points!)
  const runScreenSpacePointSelection = (
    minX: number,
    maxX: number,
    minY: number,
    maxY: number,
    polyNdc?: Array<{ x: number; y: number }>
  ) => {
    const refs = sceneRefs.current;
    const t = terrainRef.current;
    const nPts = t.pointCloudCount;
    if (!refs || nPts === 0) return;

    refs.camera.updateMatrixWorld();
    const vp = new THREE.Matrix4().multiplyMatrices(
      refs.camera.projectionMatrix,
      refs.camera.matrixWorldInverse
    );
    const e = vp.elements;
    const m0 = e[0], m1 = e[1], m2 = e[2], m3 = e[3];
    const m4 = e[4], m5 = e[5], m6 = e[6], m7 = e[7];
    const m8 = e[8], m9 = e[9], m10 = e[10], m11 = e[11];
    const m12 = e[12], m13 = e[13], m14 = e[14], m15 = e[15];

    if (selectedMaskRef.current.length !== nPts) {
      selectedMaskRef.current = new Uint8Array(nPts);
    }
    const selMask = selectedMaskRef.current;
    const op = selectionOpRef.current;
    if (op === 'new') selMask.fill(0);

    const pos = t.pointPositions;
    const disMask = t.pointDisabledMask;
    const showActive = layersRef.current.denseCloud;
    const showDisabled = layersRef.current.disabledPoints;
    const polyLen = polyNdc ? polyNdc.length : 0;
    const polyXs = polyNdc ? new Float32Array(polyLen) : null;
    const polyYs = polyNdc ? new Float32Array(polyLen) : null;
    if (polyNdc && polyXs && polyYs) {
      for (let j = 0; j < polyLen; j++) {
        polyXs[j] = polyNdc[j].x;
        polyYs[j] = polyNdc[j].y;
      }
    }

    for (let i = 0; i < nPts; i++) {
      const isDis = disMask ? disMask[i] === 1 : false;
      if (isDis ? !showDisabled : !showActive) continue;

      const o = i * 3;
      const px = pos[o];
      const py = pos[o + 1];
      const pz = pos[o + 2];

      const w = m3 * px + m7 * py + m11 * pz + m15;
      if (w <= 1e-5) continue;
      const invW = 1 / w;
      const nx = (m0 * px + m4 * py + m8 * pz + m12) * invW;
      if (nx < minX || nx > maxX) continue;
      const ny = (m1 * px + m5 * py + m9 * pz + m13) * invW;
      if (ny < minY || ny > maxY) continue;
      const nz = (m2 * px + m6 * py + m10 * pz + m14) * invW;
      if (nz < -1 || nz > 1) continue;

      if (polyXs && polyYs && polyLen >= 3) {
        let inside = false;
        for (let a = 0, b = polyLen - 1; a < polyLen; b = a++) {
          const ya = polyYs[a];
          const yb = polyYs[b];
          if (ya > ny !== yb > ny) {
            const xInt = ((polyXs[b] - polyXs[a]) * (ny - ya)) / (yb - ya) + polyXs[a];
            if (nx < xInt) inside = !inside;
          }
        }
        if (!inside) continue;
      }

      selMask[i] = op === 'subtract' ? 0 : 1;
    }

    syncSelectionHighlights();
  };

  const applyScreenBoxSelectionRef = useRef(
    (minX: number, maxX: number, minY: number, maxY: number) => {
      runScreenSpacePointSelection(minX, maxX, minY, maxY);
    }
  );
  applyScreenBoxSelectionRef.current = (minX, maxX, minY, maxY) => {
    runScreenSpacePointSelection(minX, maxX, minY, maxY);
  };

  const commitPolygonSelection = () => {
    const refs = sceneRefs.current;
    const pts = lassoPolyRef.current;
    if (!refs || pts.length < 3) return;
    const rect = refs.renderer.domElement.getBoundingClientRect();
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    const polyNdc = pts.map((p) => {
      const nx = (p.x / rect.width) * 2 - 1;
      const ny = -((p.y / rect.height) * 2 - 1);
      if (nx < minX) minX = nx;
      if (nx > maxX) maxX = nx;
      if (ny < minY) minY = ny;
      if (ny > maxY) maxY = ny;
      return { x: nx, y: ny };
    });
    setLassoPolyPx([]);
    setLassoCursorPx(null);
    runScreenSpacePointSelection(minX, maxX, minY, maxY, polyNdc);
  };

  const commitPolygonSelectionRef = useRef(commitPolygonSelection);
  commitPolygonSelectionRef.current = commitPolygonSelection;

  const assignSelectionToLayer = (disable: boolean) => {
    const t = terrainRef.current;
    const nPts = t.pointCloudCount;
    const selMask = selectedMaskRef.current;
    if (nPts === 0 || selectedCount === 0) return;

    const curMask = t.pointDisabledMask;
    const nextMask = curMask ? new Uint8Array(curMask) : new Uint8Array(nPts);
    const targetVal = disable ? 1 : 0;

    // Count actual changed indices for lightweight sparse-diff Undo (uses KB instead of 50MB on huge clouds!)
    let diffCount = 0;
    for (let i = 0; i < nPts; i++) {
      if (selMask[i] === 1 && nextMask[i] !== targetVal) {
        diffCount++;
      }
    }

    const changedIndices = new Int32Array(diffCount);
    const prevVals = new Uint8Array(diffCount);
    let dk = 0;
    for (let i = 0; i < nPts; i++) {
      if (selMask[i] === 1) {
        const prev = nextMask[i];
        if (prev !== targetVal) {
          changedIndices[dk] = i;
          prevVals[dk] = prev;
          dk++;
          nextMask[i] = targetVal;
        }
        selMask[i] = 0;
      }
    }

    if (diffCount > 0) {
      undoStackRef.current = [
        ...undoStackRef.current.slice(-14),
        { indices: changedIndices, prevVals },
      ];
      setUndoDepth(undoStackRef.current.length);
    }

    setSelectedCount(0);
    setSelectedDisabledCount(0);
    onUpdatePointDisabledMask(nextMask, true);
  };

  const handleUndoCloudEdit = () => {
    const t = terrainRef.current;
    if (undoStackRef.current.length === 0 || t.pointCloudCount === 0) return;
    const diff = undoStackRef.current[undoStackRef.current.length - 1];
    undoStackRef.current = undoStackRef.current.slice(0, -1);
    setUndoDepth(undoStackRef.current.length);

    const nextMask = t.pointDisabledMask
      ? new Uint8Array(t.pointDisabledMask)
      : new Uint8Array(t.pointCloudCount);
    const { indices, prevVals } = diff;
    for (let k = 0; k < indices.length; k++) {
      const idx = indices[k];
      if (idx < nextMask.length) nextMask[idx] = prevVals[k];
    }

    selectedMaskRef.current.fill(0);
    setSelectedCount(0);
    setSelectedDisabledCount(0);
    onUpdatePointDisabledMask(nextMask, true);
  };

  const clearPointSelection = () => {
    selectedMaskRef.current.fill(0);
    setLassoPolyPx([]);
    setLassoCursorPx(null);
    setBoxDragPx(null);
    syncSelectionHighlights();
  };

  // Keyboard shortcuts while editing the point cloud (Enter closes polygon, Delete assigns Disabled, Esc exits)
  useEffect(() => {
    if (cloudEditTool === 'none') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      if (e.key === 'Escape') {
        if (lassoPolyRef.current.length > 0) {
          setLassoPolyPx([]);
          setLassoCursorPx(null);
        } else {
          clearPointSelection();
          setCloudEditTool('none');
        }
      } else if (e.key === 'Enter' && cloudEditToolRef.current === 'polygon' && lassoPolyRef.current.length >= 3) {
        commitPolygonSelectionRef.current();
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedCount > 0) {
        e.preventDefault();
        assignSelectionToLayer(true);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        handleUndoCloudEdit();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cloudEditTool, selectedCount]);

  // Cameras & Flight Path
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    const grp = refs.camerasGroup;
    while (grp.children.length > 0) grp.remove(grp.children[0]);

    const enabledImages = images.filter((img) => img.enabled !== false);
    if (enabledImages.length === 0) {
      refs.requestRender();
      return;
    }

    const span = Math.max(60, terrain.widthM, terrain.depthM);
    const camScale = Math.max(0.6, Math.min(3.2, span / 160));

    const pathPts = enabledImages.map((img) => new THREE.Vector3(img.localX, img.localY, img.localZ));
    const pathGeom = new THREE.BufferGeometry().setFromPoints(pathPts);
    grp.add(
      new THREE.Line(
        pathGeom,
        new THREE.LineBasicMaterial({
          color: completedSteps.step1 ? '#38bdf8' : '#94a3b8',
          transparent: true,
          opacity: 0.48,
        })
      )
    );

    const bodyGeom = new THREE.BoxGeometry(2.4 * camScale, 0.9 * camScale, 1.8 * camScale);
    const bodyMat = new THREE.MeshStandardMaterial({
      color: completedSteps.step1 ? '#38bdf8' : '#cbd5e1',
      roughness: 0.35,
      metalness: 0.65,
    });
    const lensGeom = new THREE.CylinderGeometry(0.45 * camScale, 0.55 * camScale, 0.7 * camScale, 12);
    const lensMat = new THREE.MeshStandardMaterial({
      color: '#1e293b',
      roughness: 0.2,
      metalness: 0.85,
    });
    const frustumEdges = new THREE.EdgesGeometry(new THREE.ConeGeometry(4.2 * camScale, 5.5 * camScale, 4));
    const frustumMat = new THREE.LineBasicMaterial({
      color: completedSteps.step1 ? '#38bdf8' : '#f59e0b',
      transparent: true,
      opacity: 0.6,
    });

    const rotMat4 = new THREE.Matrix4();
    for (const img of enabledImages) {
      const rig = new THREE.Group();
      rig.position.set(img.localX, img.localY, img.localZ);
      // Full 6-DoF orientation: R_rig = R_w2c^T * R_nadir maps local (Right, -Optical, Down) into world frame
      const R = buildWorldToCamMatrix(img.omegaDeg, img.phiDeg, img.kappaDeg);
      rotMat4.set(
        R[0], -R[6], R[3], 0,
        R[1], -R[7], R[4], 0,
        R[2], -R[8], R[5], 0,
        0, 0, 0, 1
      );
      rig.quaternion.setFromRotationMatrix(rotMat4);

      const body = new THREE.Mesh(bodyGeom, bodyMat);
      const lens = new THREE.Mesh(lensGeom, lensMat);
      lens.position.y = -0.7 * camScale;

      rig.add(body, lens);
      if (completedSteps.step1 && img.calibrated) {
        const pyramid = new THREE.LineSegments(frustumEdges, frustumMat);
        pyramid.rotation.y = Math.PI / 4;
        pyramid.position.y = -3.4 * camScale;
        rig.add(pyramid);
      }
      grp.add(rig);
    }

    refs.requestRender();
  }, [images, completedSteps.step1, terrain.widthM, terrain.depthM]);

  // GCPs (True Survey + Clicked/Triangulated Target Positions) & RayCloud Observation Rays
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    const grp = refs.gcpsGroup;
    disposeGroupDeep(grp);

    if (gcps.length === 0) {
      refs.requestRender();
      return;
    }

    const sceneSpan = Math.max(60, terrain.widthM, terrain.depthM);
    const mScale = Math.max(0.65, Math.min(2.6, sceneSpan / 145));

    // Median tie-point Y as fallback ground elevation for live triangulation if needed
    let sceneGroundY = 0;
    if (terrain.tiePointCount > 0) {
      const ys: number[] = [];
      const step = Math.max(1, Math.floor(terrain.tiePointCount / 400));
      for (let i = 0; i < terrain.tiePointCount; i += step) {
        const y = terrain.tiePointPositions[i * 3 + 1];
        if (Number.isFinite(y)) ys.push(y);
      }
      if (ys.length > 0) {
        ys.sort((a, b) => a - b);
        sceneGroundY = ys[Math.floor(ys.length * 0.5)];
      }
    }

    const poleGeom = new THREE.CylinderGeometry(0.18 * mScale, 0.18 * mScale, 4.4 * mScale, 10);
    const ringGeom = new THREE.RingGeometry(1.25 * mScale, 2.05 * mScale, 24);
    const selectedRingGeom = new THREE.RingGeometry(2.3 * mScale, 2.85 * mScale, 24);
    const prismGeom = new THREE.OctahedronGeometry(1.05 * mScale, 0);
    const clickedSphereGeom = new THREE.SphereGeometry(0.75 * mScale, 14, 14);
    const clickedRingGeom = new THREE.RingGeometry(1.15 * mScale, 1.85 * mScale, 24);

    const poleMat = new THREE.MeshStandardMaterial({
      color: '#e2e8f0',
      metalness: 0.7,
      roughness: 0.25,
    });
    const clickedSphereMat = new THREE.MeshStandardMaterial({
      color: '#f59e0b',
      emissive: '#f59e0b',
      emissiveIntensity: 0.45,
      metalness: 0.2,
      roughness: 0.3,
    });
    const clickedRingMat = new THREE.MeshBasicMaterial({
      color: '#f59e0b',
      side: THREE.DoubleSide,
    });

    const offsetLineCoords: number[] = [];
    const crossHairCoords: number[] = [];
    const selectedRayCoords: number[] = [];
    const otherRayCoords: number[] = [];

    let maxAbsExtent = sceneSpan;

    for (const gcp of gcps) {
      const isSelected = gcp.id === selectedGcpId;
      const isCheck = gcp.type === 'checkpoint';
      const surveyHex = isCheck ? '#a78bfa' : gcp.type === '2d_gcp' ? '#38bdf8' : '#14b8a6';

      maxAbsExtent = Math.max(
        maxAbsExtent,
        Math.abs(gcp.localX) * 2.2,
        Math.abs(gcp.localY) * 2.4,
        Math.abs(gcp.localZ) * 2.2
      );

      // 1. TRUE SURVEY GCP MARKER at (gcp.localX, gcp.localY, gcp.localZ)
      const surveyMarker = new THREE.Group();
      surveyMarker.position.set(gcp.localX, gcp.localY, gcp.localZ);

      const pole = new THREE.Mesh(poleGeom, poleMat);
      pole.position.y = 2.2 * mScale;

      const prism = new THREE.Mesh(
        prismGeom,
        new THREE.MeshStandardMaterial({
          color: surveyHex,
          emissive: surveyHex,
          emissiveIntensity: isSelected ? 0.45 : 0.25,
          metalness: 0.3,
          roughness: 0.35,
        })
      );
      prism.position.y = 4.8 * mScale;

      const ring = new THREE.Mesh(
        ringGeom,
        new THREE.MeshBasicMaterial({ color: surveyHex, side: THREE.DoubleSide })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.14 * mScale;

      surveyMarker.add(pole, prism, ring);

      if (isSelected) {
        const selRing = new THREE.Mesh(
          selectedRingGeom,
          new THREE.MeshBasicMaterial({ color: '#fbbf24', side: THREE.DoubleSide })
        );
        selRing.rotation.x = -Math.PI / 2;
        selRing.position.y = 0.18 * mScale;
        surveyMarker.add(selRing);
      }

      const surveyLabel = createGcpLabelSprite(
        gcp.label,
        'rgba(13, 17, 23, 0.88)',
        surveyHex,
        '#e2e8f0',
        11.5 * mScale
      );
      surveyLabel.position.set(0, 7.2 * mScale, 0);
      surveyMarker.add(surveyLabel);
      grp.add(surveyMarker);

      // 2. CLICKED / TRIANGULATED TARGET MARKER (from >= 2 image target clicks)
      let compX = gcp.computedLocalX;
      let compY = gcp.computedLocalY;
      let compZ = gcp.computedLocalZ;
      if (
        (compX === undefined || compY === undefined || compZ === undefined) &&
        gcp.marks.length >= 2
      ) {
        const est = triangulateGcpFromMarks(
          gcp.marks,
          images.filter((i) => i.enabled !== false),
          sceneGroundY,
          droneCamera
        );
        if (est) {
          compX = est.localX;
          compY = est.localY;
          compZ = est.localZ;
        }
      }

      if (
        compX !== undefined &&
        compY !== undefined &&
        compZ !== undefined &&
        Number.isFinite(compX) &&
        Number.isFinite(compY) &&
        Number.isFinite(compZ)
      ) {
        const offsetDistM = Math.hypot(
          compX - gcp.localX,
          compY - gcp.localY,
          compZ - gcp.localZ
        );

        const clickedMarker = new THREE.Group();
        clickedMarker.position.set(compX, compY, compZ);

        const sphere = new THREE.Mesh(clickedSphereGeom, clickedSphereMat);
        const cRing = new THREE.Mesh(clickedRingGeom, clickedRingMat);
        cRing.rotation.x = -Math.PI / 2;
        cRing.position.y = 0.1 * mScale;
        clickedMarker.add(sphere, cRing);

        if (offsetDistM > 0.12) {
          const clickLabel = createGcpLabelSprite(
            `${gcp.label} (clicks)`,
            'rgba(24, 18, 8, 0.90)',
            '#f59e0b',
            '#fde68a',
            13.5 * mScale
          );
          clickLabel.position.set(0, -3.2 * mScale, 0);
          clickedMarker.add(clickLabel);
        }

        grp.add(clickedMarker);

        // 3D Orthogonal Crosshair on Clicked Position
        const arm = 2.4 * mScale;
        crossHairCoords.push(
          compX - arm, compY, compZ, compX + arm, compY, compZ,
          compX, compY - arm, compZ, compX, compY + arm, compZ,
          compX, compY, compZ - arm, compX, compY, compZ + arm
        );

        // 3. 3D OFFSET CONNECTOR LINE (Clicked Target <-> True Survey Location)
        if (offsetDistM > 0.03) {
          offsetLineCoords.push(
            compX, compY, compZ,
            gcp.localX, gcp.localY, gcp.localZ
          );
        }

        // 4. CAMERA OBSERVATION RAYS converging onto the Clicked Target Location
        for (const mark of gcp.marks) {
          const cam = images.find((i) => i.id === mark.imageId && i.enabled !== false);
          if (!cam) continue;
          if (isSelected) {
            selectedRayCoords.push(compX, compY, compZ, cam.localX, cam.localY, cam.localZ);
          } else if (offsetDistM > 0.15 || !selectedGcpId) {
            otherRayCoords.push(compX, compY, compZ, cam.localX, cam.localY, cam.localZ);
          }
        }
      } else if (isSelected && completedSteps.step1 && gcp.marks.length > 0) {
        // Single-mark ray preview before a 2nd click triangulates the target
        for (const mark of gcp.marks) {
          const cam = images.find((i) => i.id === mark.imageId && i.enabled !== false);
          if (!cam) continue;
          selectedRayCoords.push(
            gcp.localX,
            gcp.localY,
            gcp.localZ,
            cam.localX,
            cam.localY,
            cam.localZ
          );
        }
      }
    }

    if (crossHairCoords.length > 0) {
      const chGeom = new THREE.BufferGeometry();
      chGeom.setAttribute('position', new THREE.Float32BufferAttribute(crossHairCoords, 3));
      grp.add(
        new THREE.LineSegments(
          chGeom,
          new THREE.LineBasicMaterial({ color: '#fbbf24', transparent: true, opacity: 0.95 })
        )
      );
    }

    if (offsetLineCoords.length > 0) {
      const offGeom = new THREE.BufferGeometry();
      offGeom.setAttribute('position', new THREE.Float32BufferAttribute(offsetLineCoords, 3));
      grp.add(
        new THREE.LineSegments(
          offGeom,
          new THREE.LineBasicMaterial({ color: '#f43f5e', transparent: true, opacity: 0.95 })
        )
      );
    }

    if (otherRayCoords.length > 0) {
      const otherRayGeom = new THREE.BufferGeometry();
      otherRayGeom.setAttribute('position', new THREE.Float32BufferAttribute(otherRayCoords, 3));
      grp.add(
        new THREE.LineSegments(
          otherRayGeom,
          new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.32 })
        )
      );
    }

    if (selectedRayCoords.length > 0) {
      const selRayGeom = new THREE.BufferGeometry();
      selRayGeom.setAttribute('position', new THREE.Float32BufferAttribute(selectedRayCoords, 3));
      grp.add(
        new THREE.LineSegments(
          selRayGeom,
          new THREE.LineBasicMaterial({ color: '#fbbf24', transparent: true, opacity: 0.78 })
        )
      );
    }

    // Ensure camera clip plane & orbit range comfortably include high-offset true survey GCPs
    const neededMaxDist = Math.max(600, maxAbsExtent * 4.5);
    const neededFar = Math.max(2500, maxAbsExtent * 12);
    if (refs.controls.maxDistance < neededMaxDist || refs.camera.far < neededFar) {
      refs.controls.maxDistance = Math.max(refs.controls.maxDistance, neededMaxDist);
      refs.camera.far = Math.max(refs.camera.far, neededFar);
      refs.camera.updateProjectionMatrix();
    }

    refs.requestRender();
  }, [
    gcps,
    images,
    selectedGcpId,
    completedSteps.step1,
    terrain.widthM,
    terrain.depthM,
    terrain.tiePointCount,
    terrain.tiePointPositions,
    droneCamera,
  ]);

  // 3D Contours
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    const grp = refs.contoursGroup;
    while (grp.children.length > 0) {
      const obj = grp.children[0] as THREE.LineSegments;
      if (obj.geometry) obj.geometry.dispose();
      grp.remove(obj);
    }

    const majorCoords: number[] = [];
    const minorCoords: number[] = [];

    for (const c of contours) {
      const localY = c.elevationM - terrain.baseElevationM + 0.16;
      const target = c.isMajor ? majorCoords : minorCoords;
      for (let i = 1; i < c.points.length; i++) {
        const p0 = c.points[i - 1];
        const p1 = c.points[i];
        target.push(p0.x, localY, p0.z, p1.x, localY, p1.z);
      }
    }

    if (minorCoords.length > 0) {
      const gMinor = new THREE.BufferGeometry();
      gMinor.setAttribute('position', new THREE.Float32BufferAttribute(minorCoords, 3));
      grp.add(
        new THREE.LineSegments(
          gMinor,
          new THREE.LineBasicMaterial({ color: '#e2e8f0', transparent: true, opacity: 0.42 })
        )
      );
    }
    if (majorCoords.length > 0) {
      const gMajor = new THREE.BufferGeometry();
      gMajor.setAttribute('position', new THREE.Float32BufferAttribute(majorCoords, 3));
      grp.add(
        new THREE.LineSegments(
          gMajor,
          new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.92 })
        )
      );
    }

    refs.requestRender();
  }, [contours, terrain.baseElevationM]);

  // Committed Measurements & Volume Base Planes
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    const grp = refs.measurementsGroup;
    while (grp.children.length > 0) grp.remove(grp.children[0]);

    const nodeGeom = new THREE.SphereGeometry(0.8, 12, 12);

    for (const m of measurements) {
      if (m.points.length === 0) continue;
      const isSelected = m.id === selectedMeasurementId;
      const col = new THREE.Color(m.color);

      const nodeMat = new THREE.MeshBasicMaterial({ color: isSelected ? '#ffffff' : col });
      for (const p of m.points) {
        const s = new THREE.Mesh(nodeGeom, nodeMat);
        s.position.set(p.x, p.y + 0.35, p.z);
        grp.add(s);
      }

      const linePts = m.points.map((p) => new THREE.Vector3(p.x, p.y + 0.4, p.z));
      if ((m.type === 'area' || m.type === 'volume') && linePts.length >= 3) {
        linePts.push(linePts[0].clone());
      }
      grp.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(linePts),
          new THREE.LineBasicMaterial({ color: col })
        )
      );

      if ((m.type === 'area' || m.type === 'volume') && m.points.length >= 3) {
        const baseLocalY = m.baseElevationUsedM - terrain.baseElevationM + 0.25;
        const shape = new THREE.Shape();
        shape.moveTo(m.points[0].x, -m.points[0].z);
        for (let i = 1; i < m.points.length; i++) {
          shape.lineTo(m.points[i].x, -m.points[i].z);
        }
        shape.closePath();
        const fillGeom = new THREE.ShapeGeometry(shape);
        fillGeom.rotateX(-Math.PI / 2);
        fillGeom.translate(0, baseLocalY, 0);

        grp.add(
          new THREE.Mesh(
            fillGeom,
            new THREE.MeshBasicMaterial({
              color: m.type === 'volume' ? '#14b8a6' : '#f59e0b',
              transparent: true,
              opacity: isSelected ? 0.36 : 0.2,
              side: THREE.DoubleSide,
              depthWrite: false,
            })
          )
        );
      }
    }

    refs.requestRender();
  }, [measurements, selectedMeasurementId, terrain.baseElevationM]);

  // Draft Measurement Geometry
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    const grp = refs.draftGroup;
    while (grp.children.length > 0) grp.remove(grp.children[0]);

    if (draftPoints.length > 0) {
      const sphereG = new THREE.SphereGeometry(0.95, 12, 12);
      const mat = new THREE.MeshBasicMaterial({ color: '#f59e0b' });
      for (const p of draftPoints) {
        const m = new THREE.Mesh(sphereG, mat);
        m.position.set(p.x, p.y + 0.4, p.z);
        grp.add(m);
      }
      if (draftPoints.length >= 2) {
        const pts = draftPoints.map((p) => new THREE.Vector3(p.x, p.y + 0.45, p.z));
        if ((measureMode === 'area' || measureMode === 'volume') && pts.length >= 3) {
          pts.push(pts[0].clone());
        }
        grp.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(pts),
            new THREE.LineBasicMaterial({ color: '#fbbf24' })
          )
        );
      }
    }

    refs.requestRender();
  }, [draftPoints, measureMode]);

  const finishDraftMeasurement = () => {
    const minPts = measureMode === 'distance' ? 2 : 3;
    if (draftPoints.length < minPts || measureMode === 'orbit') return;

    const meanLocalY = draftPoints.reduce((s, p) => s + p.y, 0) / draftPoints.length;
    const baseSpec = {
      type: measureMode,
      points: draftPoints,
      basePlane: 'triangulated' as VolumeBasePlane,
      customBaseElevationM: Number((terrain.baseElevationM + meanLocalY).toFixed(2)),
    };
    const metrics = computeMeasurementMetrics(baseSpec, terrain);
    const id = `meas-${Date.now()}`;
    const countOfType = measurements.filter((m) => m.type === measureMode).length + 1;
    const labelMap = {
      distance: `Polyline ${countOfType}`,
      area: `Polygon Area ${countOfType}`,
      volume: `Stockpile Volume ${countOfType}`,
    };
    const colorMap = {
      distance: '#f59e0b',
      area: '#38bdf8',
      volume: '#14b8a6',
    };

    onAddMeasurement({
      id,
      name: labelMap[measureMode],
      color: colorMap[measureMode],
      ...baseSpec,
      ...metrics,
    });
    setSelectedMeasurementId(id);
    setDraftPoints([]);
    setMeasureMode('orbit');
    setInspectorOpen(true);
  };

  const hoverCrsReadout = useMemo(() => {
    const pt = hoverPoint ?? {
      x: 0,
      y: sampleTerrainElevation(terrain, 0, 0),
      z: 0,
    };
    const wgs = localToWGS84(
      pt.x,
      pt.y,
      pt.z,
      terrain.originLat,
      terrain.originLon,
      terrain.baseElevationM
    );
    return projectWGS84ToCRS(wgs.lat, wgs.lon, wgs.elevationM, activeCRS, siteCalibration);
  }, [hoverPoint, terrain, activeCRS, siteCalibration]);

  const selectedMeasurement = useMemo(
    () => measurements.find((m) => m.id === selectedMeasurementId) ?? measurements[0] ?? null,
    [measurements, selectedMeasurementId]
  );

  const fmtLen = (m: number) =>
    unitSystem === 'us_ft' ? `${(m * METERS_TO_US_FT).toFixed(2)} ft` : `${m.toFixed(2)} m`;
  const fmtArea = (m2: number) =>
    unitSystem === 'us_ft' ? `${(m2 * M2_TO_FT2).toFixed(1)} ft²` : `${m2.toFixed(1)} m²`;
  const fmtVol = (m3: number) =>
    unitSystem === 'us_ft' ? `${(m3 * M3_TO_YD3).toFixed(1)} yd³` : `${m3.toFixed(1)} m³`;

  const exportMeasurementsCSV = () => {
    const headers = [
      'Name',
      'Type',
      'Distance_2D_m',
      'Distance_3D_m',
      'Area_2D_m2',
      'Area_3D_m2',
      'Cut_Volume_m3',
      'Fill_Volume_m3',
      'Net_Volume_m3',
      'Base_Plane',
      'CRS',
    ];
    const rows = measurements.map((m) =>
      [
        `"${m.name}"`,
        m.type,
        m.distance2DM.toFixed(3),
        m.distance3DM.toFixed(3),
        m.area2DM2.toFixed(2),
        m.area3DM2.toFixed(2),
        m.cutVolumeM3.toFixed(2),
        m.fillVolumeM3.toFixed(2),
        m.netVolumeM3.toFixed(2),
        m.basePlane,
        `"${activeCRS.epsg}"`,
      ].join(',')
    );
    triggerFileDownload(new Blob([[headers.join(','), ...rows].join('\n')], { type: 'text/csv' }), 'terramesh_measurements.csv');
  };

  return (
    <div className="relative w-full h-full overflow-hidden bg-[#0d1117]">
      {/* Dedicated WebGL Mount Container */}
      <div
        ref={canvasMountRef}
        className={`w-full h-full ${
          cloudEditTool === 'polygon' || cloudEditTool === 'box' || measureMode !== 'orbit'
            ? 'cursor-crosshair'
            : 'cursor-grab active:cursor-grabbing'
        }`}
      />

      {/* 2D Screen-Space Polygon / Box Point Cloud Selection Overlay */}
      {(lassoPolyPx.length > 0 || boxDragPx !== null) && (
        <svg className="pointer-events-none absolute inset-0 z-10 w-full h-full">
          {lassoPolyPx.length > 0 && (
            <>
              <polygon
                points={[
                  ...lassoPolyPx.map((p) => `${p.x},${p.y}`),
                  ...(lassoCursorPx ? [`${lassoCursorPx.x},${lassoCursorPx.y}`] : []),
                ].join(' ')}
                fill="rgba(255, 45, 117, 0.16)"
                stroke="#ff2d75"
                strokeWidth="1.75"
                strokeDasharray="6 4"
              />
              {lassoPolyPx.map((p, i) => (
                <circle
                  key={i}
                  cx={p.x}
                  cy={p.y}
                  r={3.5}
                  fill="#fbbf24"
                  stroke="#0d1117"
                  strokeWidth="1"
                />
              ))}
            </>
          )}
          {boxDragPx && (
            <rect
              x={Math.min(boxDragPx.x0, boxDragPx.x1)}
              y={Math.min(boxDragPx.y0, boxDragPx.y1)}
              width={Math.abs(boxDragPx.x1 - boxDragPx.x0)}
              height={Math.abs(boxDragPx.y1 - boxDragPx.y0)}
              fill="rgba(255, 45, 117, 0.16)"
              stroke="#ff2d75"
              strokeWidth="1.75"
              strokeDasharray="6 4"
            />
          )}
        </svg>
      )}

      {webglLost && (
        <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#0d1117] text-slate-200">
          <div className="text-center max-w-sm p-6 border border-white/10 rounded-lg bg-[#141a23]">
            <p className="text-sm font-semibold mb-1">WebGL Context Suspended</p>
            <p className="text-xs text-slate-400">
              Hardware graphics context was interrupted. Switch views or reload to restore rayCloud.
            </p>
          </div>
        </div>
      )}

      {/* Top-Left Compact CRS & Live Coordinate Readout + GCP Orientation Legend */}
      <div className="absolute top-3 left-3 z-10 flex flex-col gap-1.5 items-start">
        <div className="pointer-events-none inline-flex items-center gap-4 px-3 py-1.5 rounded-md bg-[#141a23]/95 border border-white/10 font-mono text-[11px] text-slate-300 tabular-nums">
          <span className="text-amber-400">{activeCRS.epsg}</span>
          <span>
            E <strong className="text-slate-100">{hoverCrsReadout.easting.toFixed(2)}</strong>
          </span>
          <span>
            N <strong className="text-slate-100">{hoverCrsReadout.northing.toFixed(2)}</strong>
          </span>
          <span>
            Z <strong className="text-teal-400">{hoverCrsReadout.elevation.toFixed(2)}</strong>{' '}
            {hoverCrsReadout.unitLabel}
          </span>
        </div>

        {layers.gcps && gcps.length > 0 && (
          <div className="inline-flex flex-wrap items-center gap-3 px-3 py-1.5 rounded-md bg-[#141a23]/95 border border-white/10 text-[11px] text-slate-300">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-sm bg-teal-400 shrink-0" />
              True Survey GCP
            </span>
            {gcps.some((g) => g.marks.length >= 2) && (
              <>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-amber-400 shrink-0" />
                  Clicked Target
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-0.5 bg-rose-500 shrink-0" />
                  3D Offset
                </span>
              </>
            )}
            {completedSteps.step1 &&
              onReoptimizeBundle &&
              gcps.some((g) => g.type !== 'checkpoint' && g.marks.length >= 2) && (
                <button
                  type="button"
                  onClick={() => {
                    const summary = onReoptimizeBundle();
                    setReoptBanner(
                      typeof summary === 'string' && summary.length > 0
                        ? summary
                        : 'Sparse point cloud and cameras reoptimized to true survey GCPs.'
                    );
                    window.setTimeout(() => setReoptBanner(null), 6000);
                  }}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-teal-600 hover:bg-teal-500 text-white font-semibold transition-colors"
                  title="Orient Step 1 sparse point cloud and cameras onto true survey GCP locations"
                >
                  <RefreshCw className="w-3 h-3" />
                  Reoptimize
                </button>
              )}
          </div>
        )}

        {reoptBanner && (
          <div className="px-3 py-1.5 rounded-md bg-teal-950/95 border border-teal-500/45 text-[11px] text-teal-200 max-w-md">
            {reoptBanner}
          </div>
        )}
      </div>

      {/* Step Readiness Notice (when Step 1 or Step 2 hasn't been executed yet on a new project) */}
      {!completedSteps.step2 && (
        <div className="absolute top-3 right-3 z-10 max-w-xs px-3.5 py-2.5 rounded-md bg-[#141a23]/95 border border-amber-500/35 text-xs text-slate-200">
          <div className="font-semibold text-amber-300 mb-0.5">
            {!completedSteps.step1
              ? 'Ready for Step 1 — Initial Processing'
              : terrain.reoptimizedWithGcps
                ? 'Step 1 Reoptimized to True Survey GCPs'
                : 'Step 1 Complete — Sparse Tie Points Ready'}
          </div>
          <p className="text-[11px] text-slate-400 leading-relaxed">
            {!completedSteps.step1
              ? 'Showing uncalibrated drone GPS camera positions. Select steps in the bottom Processing Bar and click Start.'
              : terrain.reoptimizedWithGcps
                ? 'Sparse point cloud and cameras are now oriented to your GCPs. Run Step 2 to generate the dense point cloud & mesh at survey elevation.'
                : 'Mark GCP targets in the GCP / MTP tab and click Reoptimize to orient the sparse cloud to survey elevations, or run Step 2.'}
          </p>
        </div>
      )}

      {/* Interactive Point Cloud Editor Action Bar (Pix4Dmapper Edit Point Cloud) */}
      {cloudEditTool !== 'none' && (
        <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex flex-wrap items-center justify-center gap-2 px-3 py-2 rounded-lg bg-[#141a23] border border-rose-500/45 shadow-2xl text-xs max-w-[94%]">
          <div className="flex items-center gap-1 p-0.5 rounded bg-[#0d1117]">
            <button
              type="button"
              onClick={() => {
                setBoxDragPx(null);
                setCloudEditTool('polygon');
              }}
              title="Click to place polygon vertices; right-click, double-click, or Enter to select points"
              className={`inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium transition-colors ${
                cloudEditTool === 'polygon'
                  ? 'bg-rose-500 text-white'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <Lasso className="w-3.5 h-3.5" />
              Polygon
            </button>
            <button
              type="button"
              onClick={() => {
                setLassoPolyPx([]);
                setLassoCursorPx(null);
                setCloudEditTool('box');
              }}
              title="Left-drag a rectangle to select points"
              className={`inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium transition-colors ${
                cloudEditTool === 'box'
                  ? 'bg-rose-500 text-white'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <SquareDashedMousePointer className="w-3.5 h-3.5" />
              Box
            </button>
            <button
              type="button"
              onClick={() => setCloudEditTool('orbit')}
              title="Orbit camera while preserving selection"
              className={`inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] font-medium transition-colors ${
                cloudEditTool === 'orbit'
                  ? 'bg-amber-500 text-slate-950'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <MousePointer2 className="w-3.5 h-3.5" />
              Orbit
            </button>
          </div>

          <div className="flex items-center gap-0.5 p-0.5 rounded bg-[#0d1117] text-[11px]">
            {(
              [
                { id: 'new', label: 'New' },
                { id: 'add', label: '+ Add' },
                { id: 'subtract', label: '- Sub' },
              ] as const
            ).map((op) => (
              <button
                key={op.id}
                type="button"
                onClick={() => setSelectionOp(op.id)}
                className={`px-2 py-1 rounded font-medium transition-colors ${
                  selectionOp === op.id
                    ? 'bg-[#243041] text-amber-300'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {op.label}
              </button>
            ))}
          </div>

          {cloudEditTool === 'polygon' && lassoPolyPx.length >= 3 && (
            <button
              type="button"
              onClick={commitPolygonSelection}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 text-[11px] font-semibold"
            >
              <Check className="w-3.5 h-3.5" />
              Select Inside ({lassoPolyPx.length}v)
            </button>
          )}

          <span className="font-mono text-[11px] text-rose-300 tabular-nums px-1.5">
            {selectedCount.toLocaleString()} pts
          </span>

          <button
            type="button"
            disabled={selectedCount === 0}
            onClick={() => assignSelectionToLayer(true)}
            title="Move selected points to Disabled layer (excluded from DSM & Contours) [Del]"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-600 hover:bg-rose-500 disabled:opacity-35 text-white text-[11px] font-semibold whitespace-nowrap"
          >
            <EyeOff className="w-3.5 h-3.5" />
            Assign to Disabled
          </button>

          {(selectedDisabledCount > 0 || layers.disabledPoints) && (
            <button
              type="button"
              disabled={selectedCount === 0}
              onClick={() => assignSelectionToLayer(false)}
              title="Restore selected Disabled points back to Active layer"
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-teal-600 hover:bg-teal-500 disabled:opacity-35 text-white text-[11px] font-semibold whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Restore Active
            </button>
          )}

          <button
            type="button"
            disabled={undoDepth === 0}
            onClick={handleUndoCloudEdit}
            title="Undo last point cloud edit (Ctrl+Z)"
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#1b2432] hover:bg-[#263347] disabled:opacity-35 text-slate-200 text-[11px]"
          >
            <Undo2 className="w-3.5 h-3.5" />
            Undo
          </button>

          {selectedCount > 0 && (
            <button
              type="button"
              onClick={clearPointSelection}
              className="px-2 py-1 rounded bg-[#1b2432] hover:bg-[#263347] text-slate-300 text-[11px]"
            >
              Clear
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              clearPointSelection();
              setCloudEditTool('none');
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-100 text-[11px] font-medium"
          >
            <X className="w-3.5 h-3.5" />
            Done
          </button>
        </div>
      )}

      {/* Active Drawing Prompt Banner */}
      {cloudEditTool === 'none' && measureMode !== 'orbit' && (
        <div className="absolute top-3 left-1/2 -translate-x-1/2 z-20 flex items-center gap-3 px-4 py-2 rounded-md bg-[#141a23] border border-amber-500/40 shadow-lg text-xs">
          <Crosshair className="w-4 h-4 text-amber-400 shrink-0" />
          <span className="text-slate-100 whitespace-nowrap">
            Click on the 3D surface to place{' '}
            {measureMode === 'distance'
              ? 'polyline'
              : measureMode === 'area'
                ? 'area polygon'
                : 'stockpile volume'}{' '}
            vertices ({draftPoints.length} placed)
          </span>
          <button
            onClick={finishDraftMeasurement}
            disabled={draftPoints.length < (measureMode === 'distance' ? 2 : 3)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-teal-600 hover:bg-teal-500 disabled:opacity-40 text-white font-medium whitespace-nowrap"
          >
            <Check className="w-3.5 h-3.5" />
            Finish
          </button>
          <button
            onClick={() => {
              setDraftPoints([]);
              setMeasureMode('orbit');
            }}
            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 whitespace-nowrap"
          >
            <X className="w-3.5 h-3.5" />
            Cancel
          </button>
        </div>
      )}

      {/* Compact Measurements & Stockpile Volume Inspector */}
      {inspectorOpen && completedSteps.step2 && (
        <div className="absolute bottom-20 right-3 z-10 w-[320px] max-h-[54vh] flex flex-col rounded-lg bg-[#141a23]/96 border border-white/10 shadow-xl overflow-hidden">
          <div className="flex items-center justify-between px-3.5 py-2.5 border-b border-white/8">
            <div className="flex items-center gap-2">
              <Ruler className="w-3.5 h-3.5 text-amber-400" />
              <span className="text-xs font-semibold text-slate-100">Volumes &amp; Measurements</span>
            </div>
            <div className="flex items-center gap-1">
              <button
                onClick={exportMeasurementsCSV}
                title="Export measurements CSV"
                className="p-1 text-slate-400 hover:text-slate-100 rounded"
              >
                <Download className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => setInspectorOpen(false)}
                title="Hide inspector"
                className="p-1 text-slate-400 hover:text-slate-100 rounded"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          <div className="overflow-y-auto p-3 space-y-3 text-xs">
            <div className="space-y-1">
              {measurements.map((m) => {
                const active = selectedMeasurement?.id === m.id;
                return (
                  <div
                    key={m.id}
                    onClick={() => setSelectedMeasurementId(m.id)}
                    className={`flex items-center justify-between gap-2 px-2.5 py-2 rounded cursor-pointer transition-colors ${
                      active
                        ? 'bg-[#1f2937] text-slate-100'
                        : 'bg-[#0f141c] text-slate-300 hover:bg-[#192230]'
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="font-medium truncate">{m.name}</div>
                      <div className="text-[11px] font-mono text-slate-400 tabular-nums">
                        {m.type === 'volume'
                          ? `Net ${fmtVol(m.netVolumeM3)}`
                          : m.type === 'area'
                            ? `Area ${fmtArea(m.area2DM2)}`
                            : `3D ${fmtLen(m.distance3DM)}`}
                      </div>
                    </div>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        onDeleteMeasurement(m.id);
                      }}
                      className="p-1 text-slate-500 hover:text-rose-400 rounded shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                );
              })}
            </div>

            {selectedMeasurement && (
              <div className="pt-2.5 border-t border-white/8 space-y-2.5">
                {selectedMeasurement.type === 'distance' && (
                  <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
                    <div className="p-2 rounded bg-[#0d1117]">
                      <div className="text-[10px] text-slate-400 font-sans">2D Horizontal</div>
                      <div className="text-sm text-slate-100 font-medium">
                        {fmtLen(selectedMeasurement.distance2DM)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#0d1117]">
                      <div className="text-[10px] text-slate-400 font-sans">3D Slope</div>
                      <div className="text-sm text-amber-400 font-medium">
                        {fmtLen(selectedMeasurement.distance3DM)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#0d1117]">
                      <div className="text-[10px] text-slate-400 font-sans">Elev Delta</div>
                      <div className="text-sm text-slate-100">
                        {selectedMeasurement.elevationDeltaM >= 0 ? '+' : ''}
                        {fmtLen(selectedMeasurement.elevationDeltaM)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#0d1117]">
                      <div className="text-[10px] text-slate-400 font-sans">Grade</div>
                      <div className="text-sm text-teal-400">
                        {selectedMeasurement.gradePct.toFixed(2)}%
                      </div>
                    </div>
                  </div>
                )}

                {selectedMeasurement.type === 'area' && (
                  <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
                    <div className="p-2 rounded bg-[#0d1117]">
                      <div className="text-[10px] text-slate-400 font-sans">2D Area</div>
                      <div className="text-sm text-slate-100 font-medium">
                        {fmtArea(selectedMeasurement.area2DM2)}
                      </div>
                    </div>
                    <div className="p-2 rounded bg-[#0d1117]">
                      <div className="text-[10px] text-slate-400 font-sans">3D Area</div>
                      <div className="text-sm text-sky-400 font-medium">
                        {fmtArea(selectedMeasurement.area3DM2)}
                      </div>
                    </div>
                  </div>
                )}

                {selectedMeasurement.type === 'volume' && (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between gap-2">
                      <label className="text-[11px] text-slate-400">Base Surface</label>
                      <select
                        value={selectedMeasurement.basePlane}
                        onChange={(e) => {
                          const nextPlane = e.target.value as VolumeBasePlane;
                          const metrics = computeMeasurementMetrics(
                            { ...selectedMeasurement, basePlane: nextPlane },
                            terrain
                          );
                          onUpdateMeasurement(selectedMeasurement.id, {
                            basePlane: nextPlane,
                            ...metrics,
                          });
                        }}
                        className="bg-[#0d1117] border border-white/10 rounded px-2 py-1 text-xs text-slate-100"
                      >
                        <option value="triangulated">Triangulated Fit</option>
                        <option value="lowest">Lowest Vertex</option>
                        <option value="highest">Highest Vertex</option>
                        <option value="mean">Mean Elevation</option>
                        <option value="custom">Custom Altitude</option>
                      </select>
                    </div>

                    {selectedMeasurement.basePlane === 'custom' && (
                      <div className="flex items-center justify-between gap-2">
                        <label className="text-[11px] text-slate-400">Base Z (m)</label>
                        <input
                          type="number"
                          step="0.5"
                          value={selectedMeasurement.customBaseElevationM}
                          onChange={(e) => {
                            const val = parseFloat(e.target.value) || terrain.baseElevationM;
                            const metrics = computeMeasurementMetrics(
                              { ...selectedMeasurement, customBaseElevationM: val },
                              terrain
                            );
                            onUpdateMeasurement(selectedMeasurement.id, {
                              customBaseElevationM: val,
                              ...metrics,
                            });
                          }}
                          className="w-28 bg-[#0d1117] border border-white/10 rounded px-2 py-1 text-xs font-mono text-slate-100"
                        />
                      </div>
                    )}

                    <div className="grid grid-cols-3 gap-1.5 font-mono tabular-nums">
                      <div className="p-2 rounded bg-[#0d1117]">
                        <div className="text-[10px] text-slate-400 font-sans">Cut</div>
                        <div className="text-xs text-teal-400 font-semibold">
                          +{fmtVol(selectedMeasurement.cutVolumeM3)}
                        </div>
                      </div>
                      <div className="p-2 rounded bg-[#0d1117]">
                        <div className="text-[10px] text-slate-400 font-sans">Fill</div>
                        <div className="text-xs text-amber-400 font-semibold">
                          -{fmtVol(selectedMeasurement.fillVolumeM3)}
                        </div>
                      </div>
                      <div className="p-2 rounded bg-[#0d1117]">
                        <div className="text-[10px] text-slate-400 font-sans">Net</div>
                        <div className="text-xs text-slate-100 font-semibold">
                          {fmtVol(selectedMeasurement.netVolumeM3)}
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Collapsible Bottom Viewport Dock */}
      <div className="absolute bottom-3 left-1/2 -translate-x-1/2 z-20 flex flex-col items-center max-w-[95%]">
        <button
          onClick={() => setDockCollapsed((c) => !c)}
          className="inline-flex items-center gap-1 px-2.5 py-0.5 mb-1 rounded-t bg-[#141a23] border border-white/10 text-[10px] font-medium text-slate-400 hover:text-white whitespace-nowrap"
        >
          {dockCollapsed ? <ChevronUp className="w-3 h-3" /> : <ChevronDown className="w-3 h-3" />}
          {dockCollapsed ? 'Tools' : 'Hide Tools'}
        </button>

        {!dockCollapsed && (
          <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-[#141a23]/96 border border-white/10 shadow-xl overflow-x-auto max-w-full">
            <div className="flex items-center gap-1 p-0.5 rounded bg-[#0d1117]">
              {(
                [
                  { id: 'orbit', label: 'Orbit', icon: MousePointer2, disabled: false },
                  { id: 'distance', label: 'Polyline', icon: Ruler, disabled: !completedSteps.step2 },
                  { id: 'area', label: 'Area', icon: Pentagon, disabled: !completedSteps.step2 },
                  { id: 'volume', label: 'Volume', icon: Box, disabled: !completedSteps.step2 },
                ] as const
              ).map(({ id, label, icon: Icon, disabled }) => (
                <button
                  key={id}
                  disabled={disabled}
                  onClick={() => {
                    if (cloudEditTool !== 'none') {
                      clearPointSelection();
                      setCloudEditTool('none');
                    }
                    setDraftPoints([]);
                    setMeasureMode(id);
                  }}
                  title={disabled ? 'Complete Step 2 (Dense Cloud & Mesh) to measure' : label}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap shrink-0 transition-colors disabled:opacity-35 disabled:cursor-not-allowed ${
                    cloudEditTool === 'none' && measureMode === id
                      ? 'bg-amber-500 text-slate-950'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {label}
                </button>
              ))}

              <button
                type="button"
                disabled={!completedSteps.step2 || terrain.pointCloudCount === 0}
                onClick={() => {
                  if (cloudEditTool !== 'none') {
                    clearPointSelection();
                    setCloudEditTool('none');
                  } else {
                    setDraftPoints([]);
                    setMeasureMode('orbit');
                    onEnsureDenseCloudVisible?.();
                    setCloudEditTool('polygon');
                  }
                }}
                title={
                  !completedSteps.step2
                    ? 'Complete Step 2 (Dense Point Cloud) to edit points'
                    : 'Select points in 3D and assign them to the Disabled layer (excluded from DSM & Contours)'
                }
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap shrink-0 transition-colors disabled:opacity-35 disabled:cursor-not-allowed ${
                  cloudEditTool !== 'none'
                    ? 'bg-rose-500 text-white'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                <Lasso className="w-3.5 h-3.5" />
                Edit Cloud
              </button>
            </div>

            <div className="h-4 w-px bg-white/10 shrink-0" />

            <div className="flex items-center gap-1 p-0.5 rounded bg-[#0d1117]">
              {(['rgb', 'elevation', 'slope'] as const).map((m) => (
                <button
                  key={m}
                  onClick={() => setShadingMode(m)}
                  className={`px-2 py-1 rounded text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                    shadingMode === m
                      ? 'bg-[#243041] text-teal-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {m === 'rgb' ? 'RGB' : m === 'elevation' ? 'Elev' : 'Slope'}
                </button>
              ))}
            </div>

            <div className="h-4 w-px bg-white/10 shrink-0" />

            {/* Point Cloud Display Size Slider */}
            <div
              className="flex items-center gap-1.5 px-2 py-1 rounded bg-[#0d1117] shrink-0"
              title="Adjust point cloud display size in the RayCloud viewer"
            >
              <span className="text-[11px] font-medium text-slate-400 whitespace-nowrap">
                Pt Size
              </span>
              <input
                type="range"
                min={0.2}
                max={5.0}
                step={0.1}
                value={pointSizeScale}
                onChange={(e) => setPointSizeScale(Number(e.target.value))}
                aria-label="Point cloud display size"
                className="w-20 h-1 accent-amber-500 cursor-pointer"
              />
              <button
                type="button"
                onClick={() => setPointSizeScale(1.0)}
                title="Reset point size to default (1.0x)"
                className="font-mono text-[11px] text-amber-300 hover:text-amber-200 tabular-nums w-8 text-right shrink-0"
              >
                {pointSizeScale.toFixed(1)}×
              </button>
            </div>

            <div className="h-4 w-px bg-white/10 shrink-0" />

            <div className="flex items-center gap-1">
              <button
                onClick={() => {
                  const s = Math.max(80, terrain.widthM, terrain.depthM);
                  const cy = (terrain.minElevM + terrain.maxElevM) * 0.5;
                  sceneRefs.current?.flyTo([s * 0.65, cy + s * 0.58, s * 0.68], [0, cy, 0]);
                }}
                className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs text-slate-300 hover:text-white whitespace-nowrap shrink-0"
              >
                <Compass className="w-3.5 h-3.5" />
                3D
              </button>
              <button
                onClick={() => {
                  const s = Math.max(80, terrain.widthM, terrain.depthM);
                  const cy = (terrain.minElevM + terrain.maxElevM) * 0.5;
                  sceneRefs.current?.flyTo([0, cy + s * 1.15, 0.5], [0, cy, 0]);
                }}
                className="px-2 py-1 rounded text-xs text-slate-300 hover:text-white whitespace-nowrap shrink-0"
              >
                Top
              </button>
              {gcps.length > 0 && (
                <button
                  onClick={() => {
                    let minX = -terrain.widthM * 0.5;
                    let maxX = terrain.widthM * 0.5;
                    let minY = Math.min(0, terrain.minElevM);
                    let maxY = Math.max(0, terrain.maxElevM);
                    let minZ = -terrain.depthM * 0.5;
                    let maxZ = terrain.depthM * 0.5;
                    for (const im of images) {
                      if (im.localY > maxY) maxY = im.localY;
                      if (im.localY < minY) minY = im.localY;
                    }
                    for (const g of gcps) {
                      minX = Math.min(minX, g.localX);
                      maxX = Math.max(maxX, g.localX);
                      minY = Math.min(minY, g.localY);
                      maxY = Math.max(maxY, g.localY);
                      minZ = Math.min(minZ, g.localZ);
                      maxZ = Math.max(maxZ, g.localZ);
                      if (g.computedLocalY !== undefined) {
                        minY = Math.min(minY, g.computedLocalY);
                        maxY = Math.max(maxY, g.computedLocalY);
                      }
                    }
                    const cx = (minX + maxX) * 0.5;
                    const cy = (minY + maxY) * 0.5;
                    const cz = (minZ + maxZ) * 0.5;
                    const span3D = Math.max(90, maxX - minX, maxY - minY, maxZ - minZ);
                    sceneRefs.current?.flyTo(
                      [cx + span3D * 0.85, cy + span3D * 0.55, cz + span3D * 0.88],
                      [cx, cy, cz]
                    );
                  }}
                  title="Frame both sparse cloud and true survey GCP elevations"
                  className="inline-flex items-center gap-1 px-2 py-1 rounded text-xs text-teal-300 hover:text-white whitespace-nowrap shrink-0"
                >
                  <LocateFixed className="w-3.5 h-3.5" />
                  Fit GCPs
                </button>
              )}
              <button
                onClick={() => onUnitSystemChange(unitSystem === 'metric' ? 'us_ft' : 'metric')}
                className="px-2 py-1 rounded text-xs font-mono text-slate-300 hover:text-white bg-[#0d1117] whitespace-nowrap shrink-0"
              >
                {unitSystem === 'metric' ? 'm / m³' : 'ft / yd³'}
              </button>
              {completedSteps.step2 && (
                <button
                  onClick={() => setInspectorOpen((v) => !v)}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap shrink-0 transition-colors ${
                    inspectorOpen
                      ? 'bg-teal-600/20 text-teal-300'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <SlidersHorizontal className="w-3.5 h-3.5" />
                  Volumes ({measurements.length})
                </button>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Subtle GPU LOD indicator — only shown on huge clouds (>3.5M pts) */}
      {completedSteps.step2 &&
        gpuDisplayedCount > 0 &&
        gpuDisplayedCount < terrain.pointCloudCount && (
          <div className="pointer-events-none absolute left-3 bottom-3 z-10 rounded bg-[#141923]/90 border border-white/10 px-2.5 py-1 text-[11px] font-mono text-slate-300">
            GPU LOD: {(gpuDisplayedCount / 1_000_000).toFixed(2)}M /{' '}
            {(terrain.pointCloudCount / 1_000_000).toFixed(2)}M pts · Full cloud active for DSM, edits &amp; LAS
          </div>
        )}
    </div>
  );
};
