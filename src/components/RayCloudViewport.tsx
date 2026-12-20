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
  MousePointer2,
  Pentagon,
  Ruler,
  SlidersHorizontal,
  Trash2,
  Check,
  X,
} from 'lucide-react';
import type {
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
import { hypsometricColor, renderOrthomosaicCanvas, sampleTerrainElevation } from '../lib/geospatial/terrainEngine';
import { triggerFileDownload } from '../lib/exporters/orthoExporter';
import { buildWorldToCamMatrix } from '../lib/photogrammetry/sfmMath';

export interface RayCloudLayersState {
  cameras: boolean;
  tiePoints: boolean;
  gcps: boolean;
  denseCloud: boolean;
  mesh: boolean;
  contours: boolean;
}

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
  activeCRS: CRSDefinition;
  siteCalibration: LocalSiteCalibration;
  unitSystem: UnitSystem;
  onUnitSystemChange: (u: UnitSystem) => void;
  selectedGcpId: string | null;
}

const M3_TO_YD3 = 1.30795062;
const M2_TO_FT2 = METERS_TO_US_FT * METERS_TO_US_FT;

const _targetPos = new THREE.Vector3();
const _targetLook = new THREE.Vector3();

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
  activeCRS,
  siteCalibration,
  unitSystem,
  onUnitSystemChange,
  selectedGcpId,
}) => {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const [webglLost, setWebglLost] = useState(false);

  const [shadingMode, setShadingMode] = useState<ShadingMode>('rgb');
  const [measureMode, setMeasureMode] = useState<MeasurementMode>('orbit');
  const [dockCollapsed, setDockCollapsed] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [selectedMeasurementId, setSelectedMeasurementId] = useState<string | null>(
    measurements[0]?.id ?? null
  );

  const [draftPoints, setDraftPoints] = useState<SurveyPoint3D[]>([]);
  const [hoverPoint, setHoverPoint] = useState<SurveyPoint3D | null>(null);

  const measureModeRef = useRef<MeasurementMode>(measureMode);
  measureModeRef.current = measureMode;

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

    // Step 2: Real Dense MVS Point Cloud
    const pcGeom = new THREE.BufferGeometry();
    pcGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(0), 3));
    pcGeom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(0), 3));
    const pcMat = new THREE.PointsMaterial({
      size: 1.05,
      sizeAttenuation: true,
      vertexColors: true,
    });
    const pointCloudObj = new THREE.Points(pcGeom, pcMat);
    pointCloudObj.frustumCulled = false;
    scene.add(pointCloudObj);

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

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = !isSoftwareGl;
    controls.dampingFactor = 0.07;
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 4;
    controls.maxDistance = Math.max(600, initSpan * 4.5);
    controls.target.set(0, 2, 0);
    controls.update();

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

        const damped = controls.update();
        if (damped && controls.enableDamping) {
          needsMore = true;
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
      requestRender();
    });

    const raycaster = new THREE.Raycaster();
    raycaster.layers.set(1);
    const pointerNdc = new THREE.Vector2();
    let pointerDownPos = { x: 0, y: 0 };
    let lastMoveRaycast = 0;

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
      const now = performance.now();
      if (now - lastMoveRaycast < 45) return;
      lastMoveRaycast = now;
      if (!terrainMesh.visible) return;
      const hit = getTerrainHit(ev);
      if (hit) {
        setHoverPoint(hit);
        hoverMarker.position.set(hit.x, hit.y + 0.35, hit.z);
        hoverMarker.visible = measureModeRef.current !== 'orbit';
        requestRender();
      } else if (hoverMarker.visible) {
        hoverMarker.visible = false;
        requestRender();
      }
    };

    const onPointerDown = (ev: PointerEvent) => {
      pointerDownPos = { x: ev.clientX, y: ev.clientY };
    };

    const onPointerUp = (ev: PointerEvent) => {
      if (ev.button !== 0 || measureModeRef.current === 'orbit' || !terrainMesh.visible) return;
      const dragDist = Math.hypot(ev.clientX - pointerDownPos.x, ev.clientY - pointerDownPos.y);
      if (dragDist > 5) return;
      const hit = getTerrainHit(ev);
      if (hit) {
        setDraftPoints((prev) => [...prev, hit]);
      }
    };

    renderer.domElement.addEventListener('pointermove', onPointerMove);
    renderer.domElement.addEventListener('pointerdown', onPointerDown);
    renderer.domElement.addEventListener('pointerup', onPointerUp);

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
      renderer.domElement.removeEventListener('pointerdown', onPointerDown);
      renderer.domElement.removeEventListener('pointerup', onPointerUp);
      renderer.domElement.removeEventListener('webglcontextlost', onContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', onContextRestored);
      controls.dispose();
      terrainGeom.dispose();
      terrainMat.dispose();
      orthoTexture.dispose();
      tieGeom.dispose();
      tieMat.dispose();
      pcGeom.dispose();
      pcMat.dispose();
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
    refs.controls.maxDistance = Math.max(600, span * 4.5);
    refs.camera.far = Math.max(2500, span * 12);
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
      const texW = Math.min(1440, Math.max(512, terrain.orthoWidth ?? 1024));
      const texH = Math.min(1440, Math.max(512, terrain.orthoHeight ?? Math.round((texW * terrain.depthM) / Math.max(1, terrain.widthM))));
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
    (refs.tiePointsObj.material as THREE.PointsMaterial).size = Math.max(0.8, Math.min(3.5, span * 0.01));

    // Update Step 2: Real Dense MVS Point Cloud
    const pcGeom = refs.pointCloudObj.geometry;
    pcGeom.setAttribute('position', new THREE.BufferAttribute(terrain.pointPositions, 3));
    const pcColors = new Float32Array(terrain.pointColors.length);
    const elevSpan = Math.max(0.01, terrain.maxElevM - terrain.minElevM);
    for (let i = 0; i < terrain.pointCloudCount; i++) {
      if (shadingMode === 'elevation') {
        const y = terrain.pointPositions[i * 3 + 1];
        const [r, g, b] = hypsometricColor(Math.max(0, Math.min(1, (y - terrain.minElevM) / elevSpan)));
        pcColors[i * 3] = r / 255;
        pcColors[i * 3 + 1] = g / 255;
        pcColors[i * 3 + 2] = b / 255;
      } else {
        pcColors[i * 3] = terrain.pointColors[i * 3] / 255;
        pcColors[i * 3 + 1] = terrain.pointColors[i * 3 + 1] / 255;
        pcColors[i * 3 + 2] = terrain.pointColors[i * 3 + 2] / 255;
      }
    }
    pcGeom.setAttribute('color', new THREE.BufferAttribute(pcColors, 3));
    pcGeom.computeBoundingSphere();
    (refs.pointCloudObj.material as THREE.PointsMaterial).size = Math.max(0.45, Math.min(2.2, span * 0.0055));

    refs.requestRender();
  }, [terrain, shadingMode]);

  // Apply Pix4D step-gated layer visibility
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    refs.camerasGroup.visible = layers.cameras;
    refs.tiePointsObj.visible = completedSteps.step1 && layers.tiePoints && terrain.tiePointCount > 0;
    refs.gcpsGroup.visible = layers.gcps;
    refs.pointCloudObj.visible = completedSteps.step2 && layers.denseCloud && terrain.pointCloudCount > 0;
    refs.terrainMesh.visible = completedSteps.step2 && layers.mesh && Boolean(terrain.hasReconstructedSurface);
    refs.contoursGroup.visible = completedSteps.step3 && layers.contours;
    refs.measurementsGroup.visible = completedSteps.step2;
    refs.requestRender();
  }, [layers, completedSteps, terrain.tiePointCount, terrain.pointCloudCount, terrain.hasReconstructedSurface]);

  // Cameras & Flight Path
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    const grp = refs.camerasGroup;
    while (grp.children.length > 0) grp.remove(grp.children[0]);

    if (images.length === 0) {
      refs.requestRender();
      return;
    }

    const span = Math.max(60, terrain.widthM, terrain.depthM);
    const camScale = Math.max(0.6, Math.min(3.2, span / 160));

    const pathPts = images.map((img) => new THREE.Vector3(img.localX, img.localY, img.localZ));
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
    for (const img of images) {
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

  // GCPs & RayCloud Observation Rays
  useEffect(() => {
    const refs = sceneRefs.current;
    if (!refs) return;
    const grp = refs.gcpsGroup;
    while (grp.children.length > 0) grp.remove(grp.children[0]);

    const poleGeom = new THREE.CylinderGeometry(0.22, 0.22, 5.2, 10);
    const ringGeom = new THREE.RingGeometry(1.4, 2.3, 24);
    const prismGeom = new THREE.OctahedronGeometry(1.15, 0);

    for (const gcp of gcps) {
      const isSelected = gcp.id === selectedGcpId;
      const isCheck = gcp.type === 'checkpoint';
      const accentHex = isSelected ? '#f59e0b' : isCheck ? '#a78bfa' : '#14b8a6';

      const marker = new THREE.Group();
      marker.position.set(gcp.localX, gcp.localY, gcp.localZ);

      const pole = new THREE.Mesh(
        poleGeom,
        new THREE.MeshStandardMaterial({ color: '#e2e8f0', metalness: 0.7, roughness: 0.25 })
      );
      pole.position.y = 2.6;

      const prism = new THREE.Mesh(
        prismGeom,
        new THREE.MeshStandardMaterial({
          color: accentHex,
          emissive: accentHex,
          emissiveIntensity: 0.25,
          metalness: 0.3,
          roughness: 0.35,
        })
      );
      prism.position.y = 5.6;

      const ring = new THREE.Mesh(
        ringGeom,
        new THREE.MeshBasicMaterial({ color: accentHex, side: THREE.DoubleSide })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.18;

      marker.add(pole, prism, ring);
      grp.add(marker);

      if (isSelected && completedSteps.step1) {
        const rayCoords: number[] = [];
        for (const mark of gcp.marks) {
          const cam = images.find((i) => i.id === mark.imageId);
          if (!cam) continue;
          rayCoords.push(gcp.localX, gcp.localY + 0.3, gcp.localZ, cam.localX, cam.localY, cam.localZ);
        }
        if (rayCoords.length > 0) {
          const rayGeom = new THREE.BufferGeometry();
          rayGeom.setAttribute('position', new THREE.Float32BufferAttribute(rayCoords, 3));
          grp.add(
            new THREE.LineSegments(
              rayGeom,
              new THREE.LineBasicMaterial({ color: '#f59e0b', transparent: true, opacity: 0.75 })
            )
          );
        }
      }
    }

    refs.requestRender();
  }, [gcps, images, selectedGcpId, completedSteps.step1]);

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
        className={`w-full h-full ${measureMode !== 'orbit' ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}`}
      />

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

      {/* Top-Left Compact CRS & Live Coordinate Readout */}
      <div className="pointer-events-none absolute top-3 left-3 z-10 flex flex-col gap-1">
        <div className="inline-flex items-center gap-4 px-3 py-1.5 rounded-md bg-[#141a23]/95 border border-white/10 font-mono text-[11px] text-slate-300 tabular-nums">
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
      </div>

      {/* Step Readiness Notice (when Step 1 or Step 2 hasn't been executed yet on a new project) */}
      {!completedSteps.step2 && (
        <div className="absolute top-3 right-3 z-10 max-w-xs px-3.5 py-2.5 rounded-md bg-[#141a23]/95 border border-amber-500/35 text-xs text-slate-200">
          <div className="font-semibold text-amber-300 mb-0.5">
            {!completedSteps.step1
              ? 'Ready for Step 1 — Initial Processing'
              : 'Step 1 Complete — Sparse Tie Points Ready'}
          </div>
          <p className="text-[11px] text-slate-400 leading-relaxed">
            {!completedSteps.step1
              ? 'Showing uncalibrated drone GPS camera positions. Select steps in the bottom Processing Bar and click Start.'
              : 'Run Step 2 (Dense Point Cloud & 3D Mesh) in the bottom Processing Bar to reconstruct the full 3D surface and unlock volume measurements.'}
          </p>
        </div>
      )}

      {/* Active Drawing Prompt Banner */}
      {measureMode !== 'orbit' && (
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
                    setDraftPoints([]);
                    setMeasureMode(id);
                  }}
                  title={disabled ? 'Complete Step 2 (Dense Cloud & Mesh) to measure' : label}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium whitespace-nowrap shrink-0 transition-colors disabled:opacity-35 disabled:cursor-not-allowed ${
                    measureMode === id
                      ? 'bg-amber-500 text-slate-950'
                      : 'text-slate-300 hover:text-white'
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  {label}
                </button>
              ))}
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
    </div>
  );
};
