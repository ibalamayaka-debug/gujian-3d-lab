import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { Box, Cpu, Eye, Footprints, Layers, Sparkles, Zap } from "lucide-react";
import type { GsSceneEntry, LivePerfStats } from "../types";

interface GsplatViewerProps {
  scenes: GsSceneEntry[];
  onSceneCreated: (entry: GsSceneEntry, splatB64: string) => void;
  onPerf: (stats: LivePerfStats) => void;
}

type SplatRenderMode = "sharp" | "soft" | "mesh" | "points";

const TEX_W = 1024;

interface ParsedSplatData {
  count: number;
  texHeight: number;
  positions: Float32Array;
  centerRGBA: Float32Array;
  covARGBA: Float32Array;
  covBRGBA: Float32Array;
  colorRGBA: Float32Array;
}

function b64ToArrayBuffer(b64: string): ArrayBuffer {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function parseStandardSplat(buffer: ArrayBuffer): ParsedSplatData {
  const count = Math.floor(buffer.byteLength / 32);
  const texHeight = Math.max(1, Math.ceil(count / TEX_W));
  const totalTexels = TEX_W * texHeight;

  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);

  const positions = new Float32Array(count * 3);
  const centerRGBA = new Float32Array(totalTexels * 4);
  const covARGBA = new Float32Array(totalTexels * 4);
  const covBRGBA = new Float32Array(totalTexels * 4);
  const colorRGBA = new Float32Array(totalTexels * 4);

  for (let i = 0; i < count; i++) {
    const fBase = i * 8;
    const uBase = i * 32;
    const i3 = i * 3;
    const i4 = i * 4;

    const px = f32[fBase];
    const py = f32[fBase + 1];
    const pz = f32[fBase + 2];
    positions[i3] = px;
    positions[i3 + 1] = py;
    positions[i3 + 2] = pz;

    centerRGBA[i4] = px;
    centerRGBA[i4 + 1] = py;
    centerRGBA[i4 + 2] = pz;
    centerRGBA[i4 + 3] = 1.0;

    const sx = Math.max(0.004, f32[fBase + 3]);
    const sy = Math.max(0.004, f32[fBase + 4]);
    const sz = Math.max(0.004, f32[fBase + 5]);

    colorRGBA[i4] = u8[uBase + 24] / 255;
    colorRGBA[i4 + 1] = u8[uBase + 25] / 255;
    colorRGBA[i4 + 2] = u8[uBase + 26] / 255;
    colorRGBA[i4 + 3] = u8[uBase + 27] / 255;

    let qw = (u8[uBase + 28] - 128) / 128;
    let qx = (u8[uBase + 29] - 128) / 128;
    let qy = (u8[uBase + 30] - 128) / 128;
    let qz = (u8[uBase + 31] - 128) / 128;
    const qlen = Math.hypot(qw, qx, qy, qz) || 1;
    qw /= qlen;
    qx /= qlen;
    qy /= qlen;
    qz /= qlen;

    const r00 = (1 - 2 * (qy * qy + qz * qz)) * sx;
    const r01 = 2 * (qx * qy - qz * qw) * sy;
    const r02 = 2 * (qx * qz + qy * qw) * sz;

    const r10 = 2 * (qx * qy + qz * qw) * sx;
    const r11 = (1 - 2 * (qx * qx + qz * qz)) * sy;
    const r12 = 2 * (qy * qz - qx * qw) * sz;

    const r20 = 2 * (qx * qz - qy * qw) * sx;
    const r21 = 2 * (qy * qz + qx * qw) * sy;
    const r22 = (1 - 2 * (qx * qx + qy * qy)) * sz;

    covARGBA[i4] = r00 * r00 + r01 * r01 + r02 * r02;
    covARGBA[i4 + 1] = r00 * r10 + r01 * r11 + r02 * r12;
    covARGBA[i4 + 2] = r00 * r20 + r01 * r21 + r02 * r22;

    covBRGBA[i4] = r10 * r10 + r11 * r11 + r12 * r12;
    covBRGBA[i4 + 1] = r10 * r20 + r11 * r21 + r12 * r22;
    covBRGBA[i4 + 2] = r20 * r20 + r21 * r21 + r22 * r22;
  }

  return { count, texHeight, positions, centerRGBA, covARGBA, covBRGBA, colorRGBA };
}

// Dual-Kernel GPU-Texture EWA 3DGS Shader:
// - uSharpMode = 0.0 -> Classic Soft Gaussian exp(-0.5 * r^2) + 0.30px low-pass filter
// - uSharpMode = 1.0 -> Super-Gaussian Hard-Edge Surfel exp(-0.18 * r^4) + 0.05px crisp filter
const SPLAT_VERTEX_SHADER = `
  precision highp float;
  attribute float aSplatIndex;

  uniform sampler2D uCenterTex;
  uniform sampler2D uCovATex;
  uniform sampler2D uCovBTex;
  uniform sampler2D uColorTex;
  uniform float uTexHeight;
  uniform vec2 uViewport;
  uniform vec2 uFocal;
  uniform float uSplatScale;
  uniform float uPointMode;
  uniform float uSharpMode;

  varying vec4 vColor;
  varying vec2 vQuadPos;

  void main() {
    float row = floor(aSplatIndex / 1024.0);
    float col = aSplatIndex - row * 1024.0;
    vec2 uv = vec2((col + 0.5) / 1024.0, (row + 0.5) / uTexHeight);

    vec3 aCenter = texture2D(uCenterTex, uv).xyz;
    vec3 aCovA = texture2D(uCovATex, uv).xyz;
    vec3 aCovB = texture2D(uCovBTex, uv).xyz;
    vec4 aColor = texture2D(uColorTex, uv);

    vec4 cam = modelViewMatrix * vec4(aCenter, 1.0);
    if (cam.z > -0.15) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      vColor = vec4(0.0);
      vQuadPos = vec2(0.0);
      return;
    }

    vec4 clip = projectionMatrix * cam;
    vec3 ndc = clip.xyz / clip.w;
    if (abs(ndc.x) > 1.35 || abs(ndc.y) > 1.35) {
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
      vColor = vec4(0.0);
      vQuadPos = vec2(0.0);
      return;
    }

    float effectiveScale = uSplatScale * (uSharpMode > 0.5 ? 0.88 : 1.0);
    float scaleSq = effectiveScale * effectiveScale;
    mat3 Vrk = mat3(
      aCovA.x, aCovA.y, aCovA.z,
      aCovA.y, aCovB.x, aCovB.y,
      aCovA.z, aCovB.y, aCovB.z
    ) * scaleSq;

    float invZ = 1.0 / (-cam.z);
    float limX = 1.3 * (uViewport.x * 0.5) / uFocal.x;
    float limY = 1.3 * (uViewport.y * 0.5) / uFocal.y;
    float tx = clamp(cam.x * invZ, -limX, limX) * (-cam.z);
    float ty = clamp(cam.y * invZ, -limY, limY) * (-cam.z);

    mat3 J = mat3(
      uFocal.x * invZ, 0.0, 0.0,
      0.0, uFocal.y * invZ, 0.0,
      uFocal.x * tx * invZ * invZ, uFocal.y * ty * invZ * invZ, 0.0
    );

    mat3 W = mat3(modelViewMatrix);
    mat3 T = J * W;
    mat3 cov2d = T * Vrk * transpose(T);

    // Super-Gaussian sharp mode drops the blurry 0.30px low-pass blur down to a crisp 0.05px
    float blurBias = uSharpMode > 0.5 ? 0.05 : 0.32;
    float a = cov2d[0][0] + blurBias;
    float b = cov2d[0][1];
    float d = cov2d[1][1] + blurBias;

    float mid = 0.5 * (a + d);
    float det = max(0.0, a * d - b * b);
    float disc = sqrt(max(0.0001, mid * mid - det));
    float lambda1 = max(0.16, mid + disc);
    float lambda2 = max(0.16, mid - disc);

    vec2 eig1 = normalize(vec2(b, lambda1 - a) + vec2(1e-5, 0.0));
    vec2 eig2 = vec2(-eig1.y, eig1.x);

    float extent = uSharpMode > 0.5 ? 2.15 : 2.8;
    float r1 = min(sqrt(lambda1) * extent, 150.0);
    float r2 = min(sqrt(lambda2) * extent, 150.0);

    if (uPointMode > 0.5) {
      r1 = 2.0;
      r2 = 2.0;
    }

    vec2 quad = position.xy;
    vec2 screenOffset = (quad.x * r1 * eig1 + quad.y * r2 * eig2) * (2.0 / uViewport);

    gl_Position = vec4(ndc.xy + screenOffset, ndc.z, 1.0);
    vQuadPos = quad * extent;
    vColor = aColor;
  }
`;

const SPLAT_FRAGMENT_SHADER = `
  precision highp float;
  varying vec4 vColor;
  varying vec2 vQuadPos;
  uniform float uOpacityBoost;
  uniform float uSharpMode;

  void main() {
    float r2 = dot(vQuadPos, vQuadPos);
    float kernel;
    if (uSharpMode > 0.5) {
      // Super-Gaussian hard-edge surfel kernel exp(-0.18 * r^4): flat opaque center + knife-sharp edge!
      if (r2 > 4.6) discard;
      kernel = exp(-0.18 * r2 * r2);
    } else {
      // Standard Kerbl 2023 soft Gaussian kernel exp(-0.5 * r^2)
      if (r2 > 7.84) discard;
      kernel = exp(-0.5 * r2);
    }
    float alpha = kernel * min(1.0, vColor.a * uOpacityBoost * (uSharpMode > 0.5 ? 1.25 : 1.0));
    if (alpha < (uSharpMode > 0.5 ? 0.14 : 0.018)) discard;
    vec3 rgb = vColor.rgb;
    if (uSharpMode > 0.5) {
      // Subtle contrast lift matching hard PBR shading
      rgb = clamp((rgb - 0.5) * 1.08 + 0.5, 0.0, 1.0);
    }
    gl_FragColor = vec4(rgb, alpha);
  }
`;

const GS_PRESET_OPTIONS = [
  { id: "taihe_palace_hd", label: "太和殿 · 高精 512² (72视角 · ~14万球)", quality: "high" as const },
  { id: "qinian_rotunda_hd", label: "天坛祈年殿 · 高精 512² (72视角 · ~14万球)", quality: "high" as const },
  { id: "taihe_palace_gs", label: "太和殿 · 标准 256² (40视角 · ~2.8万球)", quality: "standard" as const },
  { id: "qinian_rotunda_gs", label: "天坛祈年殿 · 标准 256² (40视角 · ~2.8万球)", quality: "standard" as const },
  { id: "pagoda_pavilion_gs", label: "飞檐八角木塔 · 标准 256² (40视角 · ~2.8万球)", quality: "standard" as const },
];

function makeFloatTex(data: Float32Array, width: number, height: number): THREE.DataTexture {
  const tex = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.FloatType);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.NearestFilter;
  tex.generateMipmaps = false;
  tex.flipY = false;
  tex.needsUpdate = true;
  return tex;
}

export const GsplatViewer: React.FC<GsplatViewerProps> = ({ scenes, onSceneCreated, onPerf }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [selectedKey, setSelectedKey] = useState<string>("");
  const [renderMode, setRenderMode] = useState<SplatRenderMode>("sharp");
  const [splatScale, setSplatScale] = useState(1.05);
  const [opacityBoost, setOpacityBoost] = useState(1.25);
  const [fpRoam, setFpRoam] = useState(false);
  const [meshWireframe, setMeshWireframe] = useState(false);

  const [reconSceneId, setReconSceneId] = useState("taihe_palace_hd");
  const [reconIters, setReconIters] = useState(4200);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [localSplatCache, setLocalSplatCache] = useState<Record<string, ParsedSplatData>>({});
  const [localMeshCache, setLocalMeshCache] = useState<Record<string, ArrayBuffer>>({});
  const [meshFacesLoaded, setMeshFacesLoaded] = useState<number>(0);

  const activeEntry = scenes.find((s) => s.key === selectedKey) || scenes[0] || null;
  const parsedRef = useRef<ParsedSplatData | null>(null);
  const splatMeshRef = useRef<THREE.Mesh | null>(null);
  const extractedMeshGroupRef = useRef<THREE.Group | null>(null);
  const texturesRef = useRef<THREE.DataTexture[]>([]);
  const uniformsRef = useRef<{
    uCenterTex: { value: THREE.DataTexture | null };
    uCovATex: { value: THREE.DataTexture | null };
    uCovBTex: { value: THREE.DataTexture | null };
    uColorTex: { value: THREE.DataTexture | null };
    uTexHeight: { value: number };
    uViewport: { value: THREE.Vector2 };
    uFocal: { value: THREE.Vector2 };
    uSplatScale: { value: number };
    uOpacityBoost: { value: number };
    uPointMode: { value: number };
    uSharpMode: { value: number };
  } | null>(null);
  const fpRoamRef = useRef(fpRoam);
  fpRoamRef.current = fpRoam;
  const renderModeRef = useRef(renderMode);
  renderModeRef.current = renderMode;

  useEffect(() => {
    if (!selectedKey && scenes.length > 0) setSelectedKey(scenes[0].key);
  }, [scenes, selectedKey]);

  // Sync shader uniforms & Splat vs Extracted Hard-Edge Mesh visibility immediately (0ms!)
  useEffect(() => {
    if (uniformsRef.current) {
      uniformsRef.current.uSplatScale.value = splatScale;
      uniformsRef.current.uOpacityBoost.value = opacityBoost;
      uniformsRef.current.uPointMode.value = renderMode === "points" ? 1.0 : 0.0;
      uniformsRef.current.uSharpMode.value = renderMode === "sharp" ? 1.0 : 0.0;
    }
    if (splatMeshRef.current) {
      splatMeshRef.current.visible = renderMode !== "mesh";
    }
    if (extractedMeshGroupRef.current) {
      extractedMeshGroupRef.current.visible = renderMode === "mesh";
      extractedMeshGroupRef.current.traverse((child) => {
        if ((child as THREE.Mesh).isMesh) {
          const mat = (child as THREE.Mesh).material as THREE.MeshStandardMaterial;
          if (mat && "wireframe" in mat) mat.wireframe = meshWireframe;
        }
      });
    }
  }, [splatScale, opacityBoost, renderMode, meshWireframe]);

  // Initialize shared WebGL2 Viewport (holds BOTH 3DGS Splat Layer & Extracted Hard-Edge Mesh in identical coordinates!)
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x090f1d);

    const camera = new THREE.PerspectiveCamera(48, el.clientWidth / el.clientHeight, 0.15, 200);
    camera.position.set(10.0, 5.2, 10.6);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 2.5, 0);
    controls.minDistance = 1.6;
    controls.maxDistance = 42;

    // Studio Lighting for the Hard-Edge Extracted Mesh (identical sun direction as 3DGS training!)
    scene.add(new THREE.HemisphereLight(0xfff5e4, 0x1e293b, 1.4));
    const sun = new THREE.DirectionalLight(0xfff1d6, 1.9);
    sun.position.set(10, 18, 9);
    scene.add(sun);
    const fill = new THREE.DirectionalLight(0x93c5fd, 0.75);
    fill.position.set(-12, 8, -10);
    scene.add(fill);

    const grid = new THREE.GridHelper(34, 34, 0x0d9488, 0x16243a);
    grid.position.y = -0.15;
    scene.add(grid);

    const meshGroup = new THREE.Group();
    meshGroup.visible = renderModeRef.current === "mesh";
    scene.add(meshGroup);
    extractedMeshGroupRef.current = meshGroup;

    const computeFocal = () => {
      const h = el.clientHeight || 600;
      const fy = h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
      return new THREE.Vector2(fy, fy);
    };

    const uniforms = {
      uCenterTex: { value: null as THREE.DataTexture | null },
      uCovATex: { value: null as THREE.DataTexture | null },
      uCovBTex: { value: null as THREE.DataTexture | null },
      uColorTex: { value: null as THREE.DataTexture | null },
      uTexHeight: { value: 1 },
      uViewport: { value: new THREE.Vector2(el.clientWidth, el.clientHeight) },
      uFocal: { value: computeFocal() },
      uSplatScale: { value: splatScale },
      uOpacityBoost: { value: opacityBoost },
      uPointMode: { value: renderMode === "points" ? 1.0 : 0.0 },
      uSharpMode: { value: renderMode === "sharp" ? 1.0 : 0.0 },
    };
    uniformsRef.current = uniforms;

    const BUCKETS = 8192;
    const counts = new Uint32Array(BUCKETS);
    let depths = new Float32Array(0);
    let lastViewDir = new THREE.Vector3(999, 999, 999);
    let lastCamPos = new THREE.Vector3(999, 999, 999);

    const sortIndices = (force = false) => {
      if (renderModeRef.current === "mesh") return;
      const parsed = parsedRef.current;
      const mesh = splatMeshRef.current;
      if (!parsed || !mesh) return;

      const viewDir = new THREE.Vector3();
      camera.getWorldDirection(viewDir);
      if (
        !force &&
        viewDir.distanceToSquared(lastViewDir) < 0.0005 &&
        camera.position.distanceToSquared(lastCamPos) < 0.015
      ) {
        return;
      }
      lastViewDir.copy(viewDir);
      lastCamPos.copy(camera.position);

      const n = parsed.count;
      if (depths.length < n) depths = new Float32Array(n);
      const m = camera.matrixWorldInverse.elements;
      const m2 = m[2], m6 = m[6], m10 = m[10], m14 = m[14];
      const pos = parsed.positions;

      let minD = Infinity, maxD = -Infinity;
      for (let i = 0; i < n; i++) {
        const i3 = i * 3;
        const z = m2 * pos[i3] + m6 * pos[i3 + 1] + m10 * pos[i3 + 2] + m14;
        depths[i] = z;
        if (z < minD) minD = z;
        if (z > maxD) maxD = z;
      }

      const invRange = (BUCKETS - 1) / Math.max(1e-4, maxD - minD);
      counts.fill(0);
      for (let i = 0; i < n; i++) {
        counts[Math.min(BUCKETS - 1, Math.max(0, ((depths[i] - minD) * invRange) | 0))]++;
      }
      let acc = 0;
      for (let b = 0; b < BUCKETS; b++) {
        const c = counts[b];
        counts[b] = acc;
        acc += c;
      }

      const geom = mesh.geometry as THREE.InstancedBufferGeometry;
      const idxAttr = geom.getAttribute("aSplatIndex") as THREE.InstancedBufferAttribute;
      const outIdx = idxAttr.array as Float32Array;
      for (let i = 0; i < n; i++) {
        const b = Math.min(BUCKETS - 1, Math.max(0, ((depths[i] - minD) * invRange) | 0));
        outIdx[counts[b]++] = i;
      }
      idxAttr.needsUpdate = true;
    };

    scene.userData.loadParsedSplat = (parsed: ParsedSplatData) => {
      if (splatMeshRef.current) {
        scene.remove(splatMeshRef.current);
        splatMeshRef.current.geometry.dispose();
        (splatMeshRef.current.material as THREE.Material).dispose();
      }
      for (const t of texturesRef.current) t.dispose();

      parsedRef.current = parsed;
      const cTex = makeFloatTex(parsed.centerRGBA, TEX_W, parsed.texHeight);
      const caTex = makeFloatTex(parsed.covARGBA, TEX_W, parsed.texHeight);
      const cbTex = makeFloatTex(parsed.covBRGBA, TEX_W, parsed.texHeight);
      const colTex = makeFloatTex(parsed.colorRGBA, TEX_W, parsed.texHeight);
      texturesRef.current = [cTex, caTex, cbTex, colTex];

      uniforms.uCenterTex.value = cTex;
      uniforms.uCovATex.value = caTex;
      uniforms.uCovBTex.value = cbTex;
      uniforms.uColorTex.value = colTex;
      uniforms.uTexHeight.value = parsed.texHeight;

      const baseQuad = new THREE.PlaneGeometry(2, 2);
      const instGeom = new THREE.InstancedBufferGeometry();
      instGeom.index = baseQuad.index;
      instGeom.attributes.position = baseQuad.attributes.position;
      instGeom.instanceCount = parsed.count;
      instGeom.setAttribute("aSplatIndex", new THREE.InstancedBufferAttribute(new Float32Array(parsed.count), 1));

      const mat = new THREE.ShaderMaterial({
        vertexShader: SPLAT_VERTEX_SHADER,
        fragmentShader: SPLAT_FRAGMENT_SHADER,
        uniforms,
        transparent: true,
        depthWrite: false,
        depthTest: true,
        blending: THREE.NormalBlending,
      });

      const mesh = new THREE.Mesh(instGeom, mat);
      mesh.frustumCulled = false;
      mesh.visible = renderModeRef.current !== "mesh";
      scene.add(mesh);
      splatMeshRef.current = mesh;
      sortIndices(true);
    };

    scene.userData.loadExtractedMesh = (buf: ArrayBuffer) => {
      while (meshGroup.children.length) meshGroup.remove(meshGroup.children[0]);
      const loader = new GLTFLoader();
      loader.parse(
        buf,
        "",
        (gltf) => {
          let totalTris = 0;
          gltf.scene.traverse((child) => {
            if ((child as THREE.Mesh).isMesh) {
              const m = child as THREE.Mesh;
              const geom = m.geometry;
              if (geom.index) totalTris += geom.index.count / 3;
              else if (geom.attributes.position) totalTris += geom.attributes.position.count / 3;
              geom.computeVertexNormals();
              m.material = new THREE.MeshStandardMaterial({
                vertexColors: true,
                roughness: 0.45,
                metalness: 0.12,
                side: THREE.DoubleSide,
                wireframe: meshWireframe,
              });
            }
          });
          meshGroup.add(gltf.scene);
          meshGroup.visible = renderModeRef.current === "mesh";
          setMeshFacesLoaded(Math.round(totalTris));
        },
        () => {}
      );
    };

    (el as any).__gsScene = scene;

    const keys = new Set<string>();
    const onKeyDown = (e: KeyboardEvent) => keys.add(e.code);
    const onKeyUp = (e: KeyboardEvent) => keys.delete(e.code);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);

    const onResize = () => {
      if (!el) return;
      camera.aspect = el.clientWidth / el.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(el.clientWidth, el.clientHeight);
      uniforms.uViewport.value.set(el.clientWidth, el.clientHeight);
      uniforms.uFocal.value.copy(computeFocal());
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    const FRAME_INTERVAL_MS = 1000 / 24;
    let prev = performance.now();
    let frames = 0;
    let clock = prev;

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      if (document.hidden) return;
      const elapsed = now - prev;
      if (elapsed < FRAME_INTERVAL_MS - 1) return;
      const dt = Math.min(0.08, elapsed / 1000);
      prev = now - (elapsed % FRAME_INTERVAL_MS);

      if (fpRoamRef.current) {
        const dir = new THREE.Vector3();
        camera.getWorldDirection(dir);
        dir.normalize();
        const right = new THREE.Vector3().crossVectors(dir, camera.up).normalize();
        const spd = 7.5 * dt;
        if (keys.has("KeyW") || keys.has("ArrowUp")) {
          camera.position.addScaledVector(dir, spd);
          controls.target.addScaledVector(dir, spd);
        }
        if (keys.has("KeyS") || keys.has("ArrowDown")) {
          camera.position.addScaledVector(dir, -spd);
          controls.target.addScaledVector(dir, -spd);
        }
        if (keys.has("KeyD") || keys.has("ArrowRight")) {
          camera.position.addScaledVector(right, spd);
          controls.target.addScaledVector(right, spd);
        }
        if (keys.has("KeyA") || keys.has("ArrowLeft")) {
          camera.position.addScaledVector(right, -spd);
          controls.target.addScaledVector(right, -spd);
        }
      }

      controls.update();
      sortIndices(false);
      renderer.render(scene, camera);

      frames++;
      if (now - clock >= 500) {
        const fps = Math.round((frames * 1000) / (now - clock));
        frames = 0;
        clock = now;
        const cnt = parsedRef.current?.count ?? 0;
        const isMesh = renderModeRef.current === "mesh";
        onPerf({
          fps,
          primitives: isMesh
            ? `${(renderer.info.render.triangles / 1000).toFixed(1)}K tris (硬边网格)`
            : `${(cnt / 1000).toFixed(1)}K splats`,
          drawCalls: renderer.info.render.calls,
          vramNote: isMesh ? "24 FPS 省电 · Poisson 硬边网格" : "24 FPS 省电 · GPU 纹理索引排序",
        });
      }
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("resize", onResize);
      for (const t of texturesRef.current) t.dispose();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, [onPerf]);

  // Fetch & load `.splat` for activeEntry
  useEffect(() => {
    const el = mountRef.current as any;
    const gsScene = el?.__gsScene as THREE.Scene | undefined;
    if (!gsScene || !activeEntry) return;

    let cancelled = false;
    setMeshFacesLoaded(0);
    if (extractedMeshGroupRef.current) {
      while (extractedMeshGroupRef.current.children.length) {
        extractedMeshGroupRef.current.remove(extractedMeshGroupRef.current.children[0]);
      }
    }

    const cached = localSplatCache[activeEntry.key];
    if (cached) {
      gsScene.userData.loadParsedSplat(cached);
      setStatusMsg("");
    } else {
      const mb = (activeEntry.splat_kb / 1024).toFixed(2);
      setStatusMsg(`正在流式加载 3DGS (${mb} MB · ${(activeEntry.num_gaussians / 1000).toFixed(1)}K 高斯球)...`);
      fetch(`/api/assets/gs/${activeEntry.key}/scene.splat`)
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.arrayBuffer();
        })
        .then((buf) => {
          if (cancelled) return;
          const parsed = parseStandardSplat(buf);
          setLocalSplatCache((prev) => ({ ...prev, [activeEntry.key]: parsed }));
          gsScene.userData.loadParsedSplat(parsed);
          setStatusMsg("");
        })
        .catch((err) => {
          if (!cancelled) setStatusMsg(`3DGS 加载失败: ${err.message}`);
        });
    }

    // If pre-extracted hard-edge mesh exists, pre-fetch it silently or load from cache!
    const cachedMesh = localMeshCache[activeEntry.key];
    if (cachedMesh) {
      gsScene.userData.loadExtractedMesh(cachedMesh);
    } else if (activeEntry.has_mesh) {
      fetch(`/api/assets/gs/${activeEntry.key}/mesh.glb`)
        .then((r) => (r.ok ? r.arrayBuffer() : null))
        .then((buf) => {
          if (!cancelled && buf) {
            setLocalMeshCache((prev) => ({ ...prev, [activeEntry.key]: buf }));
            gsScene.userData.loadExtractedMesh(buf);
          }
        })
        .catch(() => {});
    }

    return () => {
      cancelled = true;
    };
  }, [activeEntry, localSplatCache, localMeshCache]);

  // Trigger live Modal Screened Poisson Mesh Extraction when switching to Mesh mode for any unextracted scene
  const handleSwitchToMeshMode = async () => {
    setRenderMode("mesh");
    if (!activeEntry) return;
    const el = mountRef.current as any;
    const gsScene = el?.__gsScene as THREE.Scene | undefined;
    if (localMeshCache[activeEntry.key]) {
      gsScene?.userData.loadExtractedMesh(localMeshCache[activeEntry.key]);
      return;
    }
    setBusy(true);
    setStatusMsg("正在 Modal 云端将 3DGS 高斯场提取为 Screened Poisson 硬边 3D 网格 (.glb)...");
    try {
      const res = await fetch("/api/extract-3dgs-mesh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ key: activeEntry.key, poisson_depth: 9, target_faces: 55000 }),
      });
      const data = (await res.json()) as { error?: string; glb_b64?: string; mesh_url?: string };
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      let buf: ArrayBuffer;
      if (data.glb_b64) {
        buf = b64ToArrayBuffer(data.glb_b64);
      } else {
        const mr = await fetch(data.mesh_url!);
        if (!mr.ok) throw new Error("Mesh fetch failed");
        buf = await mr.arrayBuffer();
      }
      setLocalMeshCache((prev) => ({ ...prev, [activeEntry.key]: buf }));
      gsScene?.userData.loadExtractedMesh(buf);
      setStatusMsg("");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "硬边网格提取失败");
    } finally {
      setBusy(false);
    }
  };

  const handleSelectReconPreset = (id: string) => {
    setReconSceneId(id);
    const opt = GS_PRESET_OPTIONS.find((o) => o.id === id);
    setReconIters(opt?.quality === "high" ? 4200 : 1600);
  };

  const handleReconstructLive = async () => {
    const opt = GS_PRESET_OPTIONS.find((o) => o.id === reconSceneId);
    const isHd = opt?.quality === "high";
    setBusy(true);
    setStatusMsg(
      isHd
        ? `正在 Modal NVIDIA L4 GPU 训练高精 512² 3DGS (${reconIters} 步 · 72 视角 · L1+D-SSIM，约 35s)...`
        : `正在 Modal NVIDIA L4 GPU 训练标准 256² 3DGS (${reconIters} 步 · 40 视角，约 8s)...`
    );
    try {
      const res = await fetch("/api/reconstruct-3dgs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scene_id: reconSceneId,
          iterations: reconIters,
          n_views: isHd ? 72 : 40,
          quality: isHd ? "high" : "standard",
        }),
      });
      const data = (await res.json()) as {
        error?: string;
        key: string;
        meta: GsSceneEntry;
        splat_b64: string;
      };
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const parsed = parseStandardSplat(b64ToArrayBuffer(data.splat_b64));
      setLocalSplatCache((prev) => ({ ...prev, [data.key]: parsed }));
      onSceneCreated(data.meta, data.splat_b64);
      setSelectedKey(data.key);
      setRenderMode("sharp");
      setStatusMsg("");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "3DGS 重建失败");
    } finally {
      setBusy(false);
    }
  };

  const renderPsnrChart = (entry: GsSceneEntry) => {
    if (!entry.curve || entry.curve.length < 2) return null;
    const W = 266;
    const H = 80;
    const maxS = entry.curve[entry.curve.length - 1].step;
    const minP = Math.min(...entry.curve.map((c) => c.psnr_db)) - 1;
    const maxP = Math.max(...entry.curve.map((c) => c.psnr_db)) + 1;
    const pts = entry.curve.map((c) => {
      const x = 24 + (c.step / maxS) * (W - 32);
      const y = H - 18 - ((c.psnr_db - minP) / Math.max(1, maxP - minP)) * (H - 26);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    return (
      <div className="info-box">
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, marginBottom: 4 }}>
          <span style={{ color: "#99f6e4", fontWeight: 700 }}>CUDA gsplat 收敛曲线</span>
          <span className="mono" style={{ color: "#34d399" }}>
            {entry.final_psnr_db} dB PSNR
          </span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%" height={H}>
          <polyline points={pts.join(" ")} fill="none" stroke="#2dd4bf" strokeWidth="2.2" />
          <text x="24" y={H - 4} fontSize="8.5" fill="#94a3b8" className="mono">
            step 0
          </text>
          <text x={W - 8} y={H - 4} textAnchor="end" fontSize="8.5" fill="#94a3b8" className="mono">
            {maxS} iters
          </text>
        </svg>
      </div>
    );
  };

  const hdScenes = scenes.filter((s) => s.quality === "high" || s.key.endsWith("_hd"));
  const stdScenes = scenes.filter((s) => !(s.quality === "high" || s.key.endsWith("_hd")));

  return (
    <div className="viewport-full">
      <div ref={mountRef} className="viewport-full" />

      {/* Left Panel: Instant Anti-Blur Mode Switcher + HD/Standard Scene List */}
      <aside className="side-panel side-left glass-hud">
        <div className="panel-header">
          <span style={{ color: "#99f6e4", display: "flex", alignItems: "center", gap: 6 }}>
            <Sparkles size={15} /> 路线三 · 3DGS 去虚锐化实验室
          </span>
        </div>

        <div className="panel-body">
          {/* 4-Way Instant Sharpness Comparison (SAME camera!) */}
          <div className="info-box" style={{ display: "flex", flexDirection: "column", gap: 7, borderColor: "rgba(250,204,21,0.38)" }}>
            <div className="sec-title" style={{ marginBottom: 0 }}>
              <span style={{ color: "#fde047" }}>★ 同机位秒切 · 去发虚对比</span>
            </div>
            <div className="chip-grid">
              <button
                className={`chip-btn ${renderMode === "sharp" ? "on" : ""}`}
                onClick={() => setRenderMode("sharp")}
                title="Super-Gaussian exp(-0.18*r^4) 硬边核 + 0.05px 锐利滤波"
              >
                <Zap size={12} /> 超高斯锐化
              </button>
              <button
                className={`chip-btn ${renderMode === "mesh" ? "on" : ""}`}
                onClick={handleSwitchToMeshMode}
                title="PyMeshLab Screened Poisson 从 3DGS 提取的硬边 3D 游戏网格"
              >
                <Box size={12} /> 硬边网格 Mesh
              </button>
              <button
                className={`chip-btn ${renderMode === "soft" ? "on" : ""}`}
                onClick={() => setRenderMode("soft")}
                title="传统 Kerbl 2023 软高斯核 exp(-0.5*r^2)"
              >
                <Eye size={12} /> 传统软高斯
              </button>
              <button
                className={`chip-btn ${renderMode === "points" ? "on" : ""}`}
                onClick={() => setRenderMode("points")}
              >
                <Layers size={12} /> 中心点云
              </button>
            </div>

            {renderMode === "mesh" ? (
              <label style={{ display: "flex", justifyContent: "space-between", fontSize: 11, cursor: "pointer", paddingTop: 2 }}>
                <span>显示硬边网格三角线框 (Wireframe)</span>
                <input
                  type="checkbox"
                  checked={meshWireframe}
                  onChange={(e) => setMeshWireframe(e.target.checked)}
                />
              </label>
            ) : (
              <>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
                  <span>高斯椭球缩放</span>
                  <span className="mono" style={{ color: "#2dd4bf" }}>
                    {splatScale.toFixed(2)}×
                  </span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={1.6}
                  step={0.05}
                  value={splatScale}
                  onChange={(e) => setSplatScale(Number(e.target.value))}
                />
              </>
            )}

            <button className={`chip-btn ${fpRoam ? "on" : ""}`} onClick={() => setFpRoam((r) => !r)}>
              <Footprints size={12} /> {fpRoam ? "WASD 自由穿梭中" : "开启 WASD 自由漫游"}
            </button>
          </div>

          {/* High-Precision 512x512 142K-Splat Section */}
          {hdScenes.length > 0 && (
            <div>
              <div className="sec-title">
                <span style={{ color: "#fde047" }}>★ 高精版 · 512² · 14.2万球 (含硬边 Mesh)</span>
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                {hdScenes.map((s) => (
                  <button
                    key={s.key}
                    className={`card-btn ${activeEntry?.key === s.key ? "selected" : ""}`}
                    onClick={() => setSelectedKey(s.key)}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span style={{ fontSize: 12.5, fontWeight: 700, color: "#fef08a" }}>
                        {s.name.split("·")[0]} · 高精版
                      </span>
                      <span className="mono" style={{ fontSize: 10, color: "#34d399" }}>
                        {s.final_psnr_db} dB
                      </span>
                    </div>
                    <div style={{ fontSize: 10, color: "#cbd5e1", marginTop: 2 }}>
                      {(s.num_gaussians / 1000).toFixed(1)}K 球 · {(s.splat_kb / 1024).toFixed(2)} MB · ¥{s.est_cost_rmb}
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Standard 256x256 28K-Splat Section */}
          <div>
            <div className="sec-title">
              <span>标准对比档 · 256² · 2.8万球</span>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              {stdScenes.map((s) => (
                <button
                  key={s.key}
                  className={`card-btn ${activeEntry?.key === s.key ? "selected" : ""}`}
                  onClick={() => setSelectedKey(s.key)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontSize: 12, fontWeight: 600, color: "#99f6e4" }}>
                      {s.name.split("·")[0]} · 标准版
                    </span>
                    <span className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
                      {s.final_psnr_db} dB
                    </span>
                  </div>
                  <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
                    {(s.num_gaussians / 1000).toFixed(1)}K 球 · {s.splat_kb} KB · ¥{s.est_cost_rmb}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Live Modal GPU Trainer */}
          <div className="info-box" style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <div className="sec-title" style={{ marginBottom: 0 }}>
              <span>Modal GPU 实时重训 3DGS</span>
            </div>
            <select
              value={reconSceneId}
              onChange={(e) => handleSelectReconPreset(e.target.value)}
              style={{
                width: "100%",
                padding: "6px 8px",
                borderRadius: 8,
                background: "rgba(9,8,13,0.85)",
                border: "1px solid rgba(255,255,255,0.18)",
                color: "#f8fafc",
                fontSize: 11,
              }}
            >
              {GS_PRESET_OPTIONS.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.label}
                </option>
              ))}
            </select>
            <button className="cta-btn teal" onClick={handleReconstructLive} disabled={busy}>
              <Cpu size={14} />
              <span>{busy ? "Modal GPU 计算中..." : "Modal GPU 实时重建 3DGS"}</span>
            </button>
          </div>
        </div>
      </aside>

      {/* Right Telemetry Drawer */}
      {activeEntry && (
        <aside className="side-panel side-right glass-hud">
          <div className="panel-header">
            <span style={{ color: renderMode === "mesh" ? "#fde047" : "#99f6e4" }}>
              {renderMode === "mesh"
                ? "★ 3DGS 提取硬边 Mesh"
                : renderMode === "sharp"
                  ? "★ 超高斯锐化模式"
                  : "传统软高斯模式"}
            </span>
            <span className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
              {renderMode === "mesh" && activeEntry.mesh_meta
                ? `${activeEntry.mesh_meta.mesh_kb} KB`
                : `${(activeEntry.splat_kb / 1024).toFixed(2)} MB`}
            </span>
          </div>
          <div className="panel-body">
            {activeEntry.preview_b64 && (
              <div>
                <div className="sec-title">
                  <span>Modal CUDA 512² 新视角验证</span>
                </div>
                <img
                  src={`data:image/png;base64,${activeEntry.preview_b64}`}
                  alt={activeEntry.name}
                  style={{
                    width: "100%",
                    maxHeight: 148,
                    objectFit: "contain",
                    borderRadius: 10,
                    background: "#090f1d",
                    border: "1px solid rgba(45,212,191,0.28)",
                  }}
                />
              </div>
            )}

            <div className="kpi-row">
              <div className="kpi-box">
                <div className="kpi-lbl">3D 高斯球数</div>
                <div className="kpi-num mono" style={{ color: "#2dd4bf" }}>
                  {(activeEntry.num_gaussians / 1000).toFixed(1)}K
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">画质 PSNR</div>
                <div className="kpi-num mono" style={{ color: "#34d399" }}>
                  {activeEntry.final_psnr_db} dB
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">提取硬边网格</div>
                <div className="kpi-num mono" style={{ color: "#fde047" }}>
                  {activeEntry.mesh_meta
                    ? `${(activeEntry.mesh_meta.faces / 1000).toFixed(1)}K 面`
                    : meshFacesLoaded > 0
                      ? `${(meshFacesLoaded / 1000).toFixed(1)}K 面`
                      : "点击即抽"}
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">Modal 费用</div>
                <div className="kpi-num mono" style={{ color: "#38bdf8" }}>
                  ¥{activeEntry.est_cost_rmb}
                </div>
              </div>
            </div>

            {renderPsnrChart(activeEntry)}

            <div className="info-box">
              <div style={{ fontWeight: 700, color: "#fde047", marginBottom: 4 }}>去发虚三大对比</div>
              <div>• <strong>传统软高斯：</strong>exp(-0.5r²) + 0.32px 滤波，边缘自带柔焦水彩感。</div>
              <div>• <strong>超高斯锐化：</strong>exp(-0.18r⁴) 陡峭硬边贴片 + 0.05px 锐利滤波，零重训立降毛边。</div>
              <div>
                • <strong>硬边网格 Mesh：</strong>在 Modal 上用 <strong>Screened Poisson (depth=9)</strong> 把 14.2 万颗高斯球抽成真实硬边三角形 + 顶点烘焙色彩，具备 3D 游戏级硬边界与光照！
              </div>
            </div>
          </div>
        </aside>
      )}

      {(busy || statusMsg) && (
        <div className="loading-veil">
          <div className="glass-hud" style={{ padding: "22px 28px", borderRadius: 14, maxWidth: 420, textAlign: "center" }}>
            {busy && <div className="spinner" />}
            <div style={{ fontWeight: 700, color: "#99f6e4", marginBottom: 6 }}>3DGS 锐化 &amp; 网格提取引擎</div>
            <div style={{ fontSize: 12, color: "#cbd5e1", lineHeight: 1.5 }}>{statusMsg}</div>
          </div>
        </div>
      )}

      <div className="bottom-hint glass-hud">
        <span><span className="keycap">拉近镜头</span> 后在左上角秒切</span>
        <span><strong>传统软高斯</strong> ↔ <strong>超高斯锐化</strong> ↔ <strong>硬边网格 Mesh</strong></span>
      </div>
    </div>
  );
};
