import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Cpu, Eye, Footprints, Layers, Sparkles } from "lucide-react";
import type { GsSceneEntry, LivePerfStats } from "../types";

interface GsplatViewerProps {
  scenes: GsSceneEntry[];
  onSceneCreated: (entry: GsSceneEntry, splatB64: string) => void;
  onPerf: (stats: LivePerfStats) => void;
}

interface ParsedSplatData {
  count: number;
  positions: Float32Array; // 3 * count
  covA: Float32Array; // (s00, s01, s02) * count
  covB: Float32Array; // (s11, s12, s22) * count
  colors: Float32Array; // 4 * count (r,g,b,a in 0..1)
}

function b64ToArrayBuffer(b64: string): ArrayBuffer {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

// Parse standard 32-byte/Gaussian `.splat` binary file and precompute 3D covariance matrices Σ = R S S^T R^T
function parseStandardSplat(buffer: ArrayBuffer): ParsedSplatData {
  const count = Math.floor(buffer.byteLength / 32);
  const f32 = new Float32Array(buffer);
  const u8 = new Uint8Array(buffer);

  const positions = new Float32Array(count * 3);
  const covA = new Float32Array(count * 3);
  const covB = new Float32Array(count * 3);
  const colors = new Float32Array(count * 4);

  for (let i = 0; i < count; i++) {
    const fBase = i * 8;
    const uBase = i * 32;

    positions[i * 3] = f32[fBase];
    positions[i * 3 + 1] = f32[fBase + 1];
    positions[i * 3 + 2] = f32[fBase + 2];

    const sx = Math.max(0.008, f32[fBase + 3]);
    const sy = Math.max(0.008, f32[fBase + 4]);
    const sz = Math.max(0.008, f32[fBase + 5]);

    colors[i * 4] = u8[uBase + 24] / 255;
    colors[i * 4 + 1] = u8[uBase + 25] / 255;
    colors[i * 4 + 2] = u8[uBase + 26] / 255;
    colors[i * 4 + 3] = u8[uBase + 27] / 255;

    // Decode quaternion (w, x, y, z)
    let qw = (u8[uBase + 28] - 128) / 128;
    let qx = (u8[uBase + 29] - 128) / 128;
    let qy = (u8[uBase + 30] - 128) / 128;
    let qz = (u8[uBase + 31] - 128) / 128;
    const qlen = Math.hypot(qw, qx, qy, qz) || 1;
    qw /= qlen;
    qx /= qlen;
    qy /= qlen;
    qz /= qlen;

    // Rotation matrix R * S
    const r00 = (1 - 2 * (qy * qy + qz * qz)) * sx;
    const r01 = 2 * (qx * qy - qz * qw) * sy;
    const r02 = 2 * (qx * qz + qy * qw) * sz;

    const r10 = 2 * (qx * qy + qz * qw) * sx;
    const r11 = (1 - 2 * (qx * qx + qz * qz)) * sy;
    const r12 = 2 * (qy * qz - qx * qw) * sz;

    const r20 = 2 * (qx * qz - qy * qw) * sx;
    const r21 = 2 * (qy * qz + qx * qw) * sy;
    const r22 = (1 - 2 * (qx * qx + qy * qy)) * sz;

    // Symmetric 3x3 covariance Sigma = (R*S) * (R*S)^T
    covA[i * 3] = r00 * r00 + r01 * r01 + r02 * r02;
    covA[i * 3 + 1] = r00 * r10 + r01 * r11 + r02 * r12;
    covA[i * 3 + 2] = r00 * r20 + r01 * r21 + r02 * r22;

    covB[i * 3] = r10 * r10 + r11 * r11 + r12 * r12;
    covB[i * 3 + 1] = r10 * r20 + r11 * r21 + r12 * r22;
    covB[i * 3 + 2] = r20 * r20 + r21 * r21 + r22 * r22;
  }

  return { count, positions, covA, covB, colors };
}

// Genuine EWA 3D Gaussian Splatting WebGL2 Shaders (Zwicker / Kerbl 2023 projection)
const SPLAT_VERTEX_SHADER = `
  precision highp float;
  attribute vec3 aCenter;
  attribute vec3 aCovA;
  attribute vec3 aCovB;
  attribute vec4 aColor;

  uniform vec2 uViewport;
  uniform vec2 uFocal;
  uniform float uSplatScale;
  uniform float uPointMode;

  varying vec4 vColor;
  varying vec2 vQuadPos;

  void main() {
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

    float scaleSq = uSplatScale * uSplatScale;
    mat3 Vrk = mat3(
      aCovA.x, aCovA.y, aCovA.z,
      aCovA.y, aCovB.x, aCovB.y,
      aCovA.z, aCovB.y, aCovB.z
    ) * scaleSq;

    // Perspective projection Jacobian J in view space (Three.js camera looks down -Z)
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

    float a = cov2d[0][0] + 0.35;
    float b = cov2d[0][1];
    float d = cov2d[1][1] + 0.35;

    float mid = 0.5 * (a + d);
    float det = max(0.0, a * d - b * b);
    float disc = sqrt(max(0.0001, mid * mid - det));
    float lambda1 = max(0.25, mid + disc);
    float lambda2 = max(0.25, mid - disc);

    vec2 eig1 = normalize(vec2(b, lambda1 - a) + vec2(1e-5, 0.0));
    vec2 eig2 = vec2(-eig1.y, eig1.x);

    float r1 = min(sqrt(lambda1) * 2.8, 180.0);
    float r2 = min(sqrt(lambda2) * 2.8, 180.0);

    if (uPointMode > 0.5) {
      r1 = 2.6;
      r2 = 2.6;
    }

    vec2 quad = position.xy;
    vec2 screenOffset = (quad.x * r1 * eig1 + quad.y * r2 * eig2) * (2.0 / uViewport);

    gl_Position = vec4(ndc.xy + screenOffset, ndc.z, 1.0);
    vQuadPos = quad * 2.8;
    vColor = aColor;
  }
`;

const SPLAT_FRAGMENT_SHADER = `
  precision highp float;
  varying vec4 vColor;
  varying vec2 vQuadPos;
  uniform float uOpacityBoost;

  void main() {
    float r2 = dot(vQuadPos, vQuadPos);
    if (r2 > 7.84) discard;
    float alpha = exp(-0.5 * r2) * min(1.0, vColor.a * uOpacityBoost);
    if (alpha < 0.018) discard;
    gl_FragColor = vec4(vColor.rgb, alpha);
  }
`;

const GS_PRESET_OPTIONS = [
  { id: "taihe_palace_gs", label: "太和殿重檐庑殿 (48视角 3DGS)" },
  { id: "qinian_rotunda_gs", label: "天坛祈年殿 (48视角 3DGS)" },
  { id: "pagoda_pavilion_gs", label: "飞檐八角重楼木塔 (48视角 3DGS)" },
];

export const GsplatViewer: React.FC<GsplatViewerProps> = ({ scenes, onSceneCreated, onPerf }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [selectedKey, setSelectedKey] = useState<string>("");
  const [splatScale, setSplatScale] = useState(1.15);
  const [opacityBoost, setOpacityBoost] = useState(1.25);
  const [pointMode, setPointMode] = useState(false);
  const [fpRoam, setFpRoam] = useState(false);

  // Live Modal GPU CUDA gsplat reconstruction controls
  const [reconSceneId, setReconSceneId] = useState("taihe_palace_gs");
  const [reconIters, setReconIters] = useState(1600);
  const [reconstructing, setReconstructing] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [localCache, setLocalCache] = useState<Record<string, ParsedSplatData>>({});

  const activeEntry = scenes.find((s) => s.key === selectedKey) || scenes[0] || null;
  const parsedRef = useRef<ParsedSplatData | null>(null);
  const splatMeshRef = useRef<THREE.Mesh | null>(null);
  const uniformsRef = useRef<{
    uViewport: { value: THREE.Vector2 };
    uFocal: { value: THREE.Vector2 };
    uSplatScale: { value: number };
    uOpacityBoost: { value: number };
    uPointMode: { value: number };
  } | null>(null);
  const fpRoamRef = useRef(fpRoam);
  fpRoamRef.current = fpRoam;

  useEffect(() => {
    if (!selectedKey && scenes.length > 0) setSelectedKey(scenes[0].key);
  }, [scenes, selectedKey]);

  // Sync shader uniforms with sliders immediately
  useEffect(() => {
    if (!uniformsRef.current) return;
    uniformsRef.current.uSplatScale.value = splatScale;
    uniformsRef.current.uOpacityBoost.value = opacityBoost;
    uniformsRef.current.uPointMode.value = pointMode ? 1.0 : 0.0;
  }, [splatScale, opacityBoost, pointMode]);

  // Initialize WebGL2 3D Gaussian Splatting Viewport + Real-Time Counting Depth Sorter
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x090f1d);

    const camera = new THREE.PerspectiveCamera(50, el.clientWidth / el.clientHeight, 0.15, 200);
    camera.position.set(10.5, 5.6, 11.2);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 2.6, 0);
    controls.minDistance = 2.0;
    controls.maxDistance = 42;

    const grid = new THREE.GridHelper(34, 34, 0x0d9488, 0x16243a);
    grid.position.y = -0.15;
    scene.add(grid);

    const computeFocal = () => {
      const h = el.clientHeight || 600;
      const fy = h / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov * 0.5)));
      return new THREE.Vector2(fy, fy);
    };

    const uniforms = {
      uViewport: { value: new THREE.Vector2(el.clientWidth, el.clientHeight) },
      uFocal: { value: computeFocal() },
      uSplatScale: { value: splatScale },
      uOpacityBoost: { value: opacityBoost },
      uPointMode: { value: pointMode ? 1.0 : 0.0 },
    };
    uniformsRef.current = uniforms;

    // Reusable typed arrays for O(N) back-to-front depth sorting
    const BUCKETS = 4096;
    const counts = new Uint32Array(BUCKETS);
    let depths = new Float32Array(0);
    let order = new Uint32Array(0);
    let lastViewDir = new THREE.Vector3(999, 999, 999);
    let lastCamPos = new THREE.Vector3(999, 999, 999);

    const sortAndUpload = (force = false) => {
      const parsed = parsedRef.current;
      const mesh = splatMeshRef.current;
      if (!parsed || !mesh) return;

      const viewDir = new THREE.Vector3();
      camera.getWorldDirection(viewDir);
      if (
        !force &&
        viewDir.distanceToSquared(lastViewDir) < 0.0004 &&
        camera.position.distanceToSquared(lastCamPos) < 0.01
      ) {
        return;
      }
      lastViewDir.copy(viewDir);
      lastCamPos.copy(camera.position);

      const n = parsed.count;
      if (depths.length < n) {
        depths = new Float32Array(n);
        order = new Uint32Array(n);
      }
      const m = camera.matrixWorldInverse.elements;
      const m2 = m[2];
      const m6 = m[6];
      const m10 = m[10];
      const m14 = m[14];
      const pos = parsed.positions;

      let minD = Infinity;
      let maxD = -Infinity;
      for (let i = 0; i < n; i++) {
        const z = m2 * pos[i * 3] + m6 * pos[i * 3 + 1] + m10 * pos[i * 3 + 2] + m14;
        depths[i] = z;
        if (z < minD) minD = z;
        if (z > maxD) maxD = z;
      }

      const range = Math.max(1e-4, maxD - minD);
      const invRange = (BUCKETS - 1) / range;
      counts.fill(0);
      for (let i = 0; i < n; i++) {
        const b = Math.min(BUCKETS - 1, Math.max(0, ((depths[i] - minD) * invRange) | 0));
        counts[b]++;
      }
      // Prefix sum (back-to-front: most negative z first -> ascending z order!)
      let acc = 0;
      for (let b = 0; b < BUCKETS; b++) {
        const c = counts[b];
        counts[b] = acc;
        acc += c;
      }
      for (let i = 0; i < n; i++) {
        const b = Math.min(BUCKETS - 1, Math.max(0, ((depths[i] - minD) * invRange) | 0));
        order[counts[b]++] = i;
      }

      const geom = mesh.geometry as THREE.InstancedBufferGeometry;
      const aCenter = geom.getAttribute("aCenter") as THREE.InstancedBufferAttribute;
      const aCovA = geom.getAttribute("aCovA") as THREE.InstancedBufferAttribute;
      const aCovB = geom.getAttribute("aCovB") as THREE.InstancedBufferAttribute;
      const aColor = geom.getAttribute("aColor") as THREE.InstancedBufferAttribute;

      const cArr = aCenter.array as Float32Array;
      const caArr = aCovA.array as Float32Array;
      const cbArr = aCovB.array as Float32Array;
      const colArr = aColor.array as Float32Array;

      for (let i = 0; i < n; i++) {
        const idx = order[i];
        const i3 = i * 3;
        const s3 = idx * 3;
        cArr[i3] = pos[s3];
        cArr[i3 + 1] = pos[s3 + 1];
        cArr[i3 + 2] = pos[s3 + 2];

        caArr[i3] = parsed.covA[s3];
        caArr[i3 + 1] = parsed.covA[s3 + 1];
        caArr[i3 + 2] = parsed.covA[s3 + 2];

        cbArr[i3] = parsed.covB[s3];
        cbArr[i3 + 1] = parsed.covB[s3 + 1];
        cbArr[i3 + 2] = parsed.covB[s3 + 2];

        const i4 = i * 4;
        const s4 = idx * 4;
        colArr[i4] = parsed.colors[s4];
        colArr[i4 + 1] = parsed.colors[s4 + 1];
        colArr[i4 + 2] = parsed.colors[s4 + 2];
        colArr[i4 + 3] = parsed.colors[s4 + 3];
      }
      aCenter.needsUpdate = true;
      aCovA.needsUpdate = true;
      aCovB.needsUpdate = true;
      aColor.needsUpdate = true;
    };

    // Expose mesh builder on scene userData so activeEntry loader can swap splats cleanly
    scene.userData.loadParsedSplat = (parsed: ParsedSplatData) => {
      if (splatMeshRef.current) {
        scene.remove(splatMeshRef.current);
        splatMeshRef.current.geometry.dispose();
        (splatMeshRef.current.material as THREE.Material).dispose();
      }
      parsedRef.current = parsed;

      const baseQuad = new THREE.PlaneGeometry(2, 2);
      const instGeom = new THREE.InstancedBufferGeometry();
      instGeom.index = baseQuad.index;
      instGeom.attributes.position = baseQuad.attributes.position;
      instGeom.instanceCount = parsed.count;

      instGeom.setAttribute("aCenter", new THREE.InstancedBufferAttribute(new Float32Array(parsed.count * 3), 3));
      instGeom.setAttribute("aCovA", new THREE.InstancedBufferAttribute(new Float32Array(parsed.count * 3), 3));
      instGeom.setAttribute("aCovB", new THREE.InstancedBufferAttribute(new Float32Array(parsed.count * 3), 3));
      instGeom.setAttribute("aColor", new THREE.InstancedBufferAttribute(new Float32Array(parsed.count * 4), 4));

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
      scene.add(mesh);
      splatMeshRef.current = mesh;
      sortAndUpload(true);
    };

    (el as any).__gsScene = scene;

    // WASD Roaming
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
    let prev = performance.now();
    let frames = 0;
    let clock = prev;

    const animate = (now: number) => {
      const dt = Math.min(0.06, (now - prev) / 1000);
      prev = now;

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
      sortAndUpload(false);
      renderer.render(scene, camera);

      frames++;
      if (now - clock >= 500) {
        const fps = Math.round((frames * 1000) / (now - clock));
        frames = 0;
        clock = now;
        const cnt = parsedRef.current?.count ?? 0;
        onPerf({
          fps,
          primitives: `${(cnt / 1000).toFixed(1)}K splats`,
          drawCalls: renderer.info.render.calls,
          vramNote: "Modal L4 训练 3DGS → 前端 60 FPS EWA",
        });
      }
      rafId = requestAnimationFrame(animate);
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("resize", onResize);
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, [onPerf]);

  // Fetch & load selected `.splat` binary file
  useEffect(() => {
    const el = mountRef.current as any;
    const gsScene = el?.__gsScene as THREE.Scene | undefined;
    if (!gsScene || !activeEntry) return;

    let cancelled = false;
    const cached = localCache[activeEntry.key];
    if (cached) {
      gsScene.userData.loadParsedSplat(cached);
      setStatusMsg("");
      return;
    }

    setStatusMsg(`正在流式加载 3DGS 高斯溅射文件 (${activeEntry.splat_kb} KB)...`);
    fetch(`/api/assets/gs/${activeEntry.key}/scene.splat`)
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.arrayBuffer();
      })
      .then((buf) => {
        if (cancelled) return;
        const parsed = parseStandardSplat(buf);
        setLocalCache((prev) => ({ ...prev, [activeEntry.key]: parsed }));
        gsScene.userData.loadParsedSplat(parsed);
        setStatusMsg("");
      })
      .catch((err) => {
        if (!cancelled) setStatusMsg(`3DGS 加载失败: ${err.message}`);
      });

    return () => {
      cancelled = true;
    };
  }, [activeEntry, localCache]);

  const handleReconstructLive = async () => {
    setReconstructing(true);
    setStatusMsg(`正在 Modal NVIDIA L4 GPU 上运行 Nerfstudio CUDA gsplat (${reconIters} 次迭代优化)...`);
    try {
      const res = await fetch("/api/reconstruct-3dgs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scene_id: reconSceneId,
          iterations: reconIters,
          n_views: 40,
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
      setLocalCache((prev) => ({ ...prev, [data.key]: parsed }));
      onSceneCreated(data.meta, data.splat_b64);
      setSelectedKey(data.key);
      setStatusMsg("");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "3DGS 重建失败");
    } finally {
      setReconstructing(false);
    }
  };

  // Render PSNR convergence SVG chart
  const renderPsnrChart = (entry: GsSceneEntry) => {
    if (!entry.curve || entry.curve.length < 2) return null;
    const W = 266;
    const H = 84;
    const maxS = entry.curve[entry.curve.length - 1].step;
    const minP = Math.min(...entry.curve.map((c) => c.psnr_db)) - 1;
    const maxP = Math.max(...entry.curve.map((c) => c.psnr_db)) + 1;
    const pts = entry.curve.map((c) => {
      const x = 24 + (c.step / maxS) * (W - 32);
      const y = H - 18 - ((c.psnr_db - minP) / Math.max(1, maxP - minP)) * (H - 28);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    return (
      <div className="info-box">
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5, marginBottom: 4 }}>
          <span style={{ color: "#99f6e4", fontWeight: 700 }}>CUDA gsplat 训练收敛曲线</span>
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

  return (
    <div className="viewport-full">
      <div ref={mountRef} className="viewport-full" />

      {/* Left 3DGS Scene Library & Live Modal CUDA Trainer */}
      <aside className="side-panel side-left glass-hud">
        <div className="panel-header">
          <span style={{ color: "#99f6e4", display: "flex", alignItems: "center", gap: 6 }}>
            <Sparkles size={15} /> 路线三 · CUDA 3DGS 溅射
          </span>
          <span className="mono" style={{ fontSize: 10, color: "#2dd4bf" }}>
            .splat EWA
          </span>
        </div>

        <div className="panel-body">
          <div>
            <div className="sec-title">
              <span>已重建的 3DGS 古建场景 (.splat)</span>
              <span className="mono">{scenes.length} 个</span>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {scenes.map((s) => (
                <button
                  key={s.key}
                  className={`card-btn ${activeEntry?.key === s.key ? "selected" : ""}`}
                  onClick={() => setSelectedKey(s.key)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontSize: 12.5, fontWeight: 700, color: "#99f6e4" }}>
                      {s.name.split("·")[0]}
                    </span>
                    <span className="mono" style={{ fontSize: 10, color: "#34d399" }}>
                      {s.final_psnr_db} dB
                    </span>
                  </div>
                  <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
                    {(s.num_gaussians / 1000).toFixed(1)}K 高斯球 · {s.splat_kb} KB · {s.timing_sec}s GPU
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Interactive 3DGS Shader Inspection Controls */}
          <div className="info-box" style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            <div className="sec-title" style={{ marginBottom: 0 }}>
              <span>3D 高斯椭球实时检视</span>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
              <span>高斯椭球缩放 (拉小看原始椭球)</span>
              <span className="mono" style={{ color: "#2dd4bf" }}>
                {splatScale.toFixed(2)}×
              </span>
            </div>
            <input
              type="range"
              min={0.2}
              max={1.8}
              step={0.05}
              value={splatScale}
              onChange={(e) => setSplatScale(Number(e.target.value))}
            />
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
              <span>不透明度增益</span>
              <span className="mono" style={{ color: "#2dd4bf" }}>
                {opacityBoost.toFixed(2)}×
              </span>
            </div>
            <input
              type="range"
              min={0.5}
              max={2.0}
              step={0.05}
              value={opacityBoost}
              onChange={(e) => setOpacityBoost(Number(e.target.value))}
            />
            <div className="chip-grid" style={{ marginTop: 2 }}>
              <button className={`chip-btn ${!pointMode ? "on" : ""}`} onClick={() => setPointMode(false)}>
                <Eye size={12} /> EWA 高斯溅射
              </button>
              <button className={`chip-btn ${pointMode ? "on" : ""}`} onClick={() => setPointMode(true)}>
                <Layers size={12} /> 稀疏中心点云
              </button>
              <button
                className={`chip-btn ${fpRoam ? "on" : ""}`}
                style={{ gridColumn: "span 2" }}
                onClick={() => setFpRoam((r) => !r)}
              >
                <Footprints size={12} /> {fpRoam ? "WASD 自由穿梭中" : "开启 WASD 自由漫游"}
              </button>
            </div>
          </div>

          {/* Live Modal GPU CUDA gsplat Trainer */}
          <div className="info-box" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="sec-title" style={{ marginBottom: 0 }}>
              <span>实时 Modal GPU 训练 3DGS</span>
            </div>
            <select
              value={reconSceneId}
              onChange={(e) => setReconSceneId(e.target.value)}
              style={{
                width: "100%",
                padding: "6px 8px",
                borderRadius: 8,
                background: "rgba(9,8,13,0.85)",
                border: "1px solid rgba(255,255,255,0.18)",
                color: "#f8fafc",
                fontSize: 11.5,
              }}
            >
              {GS_PRESET_OPTIONS.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.label}
                </option>
              ))}
            </select>

            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
              <span>CUDA gsplat 优化步数</span>
              <span className="mono" style={{ color: "#2dd4bf" }}>
                {reconIters} steps
              </span>
            </div>
            <input
              type="range"
              min={800}
              max={2600}
              step={200}
              value={reconIters}
              onChange={(e) => setReconIters(Number(e.target.value))}
            />

            <button className="cta-btn teal" onClick={handleReconstructLive} disabled={reconstructing}>
              <Cpu size={14} />
              <span>{reconstructing ? "Modal L4 GPU 训练中..." : "Modal GPU 实时重建 3DGS"}</span>
            </button>
          </div>
        </div>
      </aside>

      {/* Right 3DGS Training Telemetry Drawer */}
      {activeEntry && (
        <aside className="side-panel side-right glass-hud">
          <div className="panel-header">
            <span style={{ color: "#99f6e4" }}>3DGS 实测重建指标</span>
            <span className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
              {activeEntry.splat_kb} KB
            </span>
          </div>
          <div className="panel-body">
            {activeEntry.preview_b64 && (
              <div>
                <div className="sec-title">
                  <span>Modal CUDA 渲染新视角验证图</span>
                </div>
                <img
                  src={`data:image/png;base64,${activeEntry.preview_b64}`}
                  alt={activeEntry.name}
                  style={{
                    width: "100%",
                    maxHeight: 150,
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
                <div className="kpi-lbl">重建画质 PSNR</div>
                <div className="kpi-num mono" style={{ color: "#34d399" }}>
                  {activeEntry.final_psnr_db} dB
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">训练耗时</div>
                <div className="kpi-num mono" style={{ color: "#fbbf24" }}>
                  {activeEntry.timing_sec}s
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">单次训练费</div>
                <div className="kpi-num mono" style={{ color: "#38bdf8" }}>
                  ¥{activeEntry.est_cost_rmb}
                </div>
              </div>
            </div>

            {renderPsnrChart(activeEntry)}

            <div className="info-box">
              <div style={{ fontWeight: 700, color: "#99f6e4", marginBottom: 4 }}>3DGS 技术特点（路线三）</div>
              <div>• <strong>引擎：</strong>Nerfstudio CUDA `gsplat`（{activeEntry.training_views} 视角自适应致密化）</div>
              <div>• <strong>渲染：</strong>前端 WebGL2 实时 EWA 协方差投影 + 每帧 O(N) 桶排序</div>
              <div>• <strong>算力：</strong>仅训练需一次性 GPU（约几分钱），发布为 `.splat` 后万人漫游 0 云端算力！</div>
            </div>
          </div>
        </aside>
      )}

      {(reconstructing || statusMsg) && (
        <div className="loading-veil">
          <div className="glass-hud" style={{ padding: "22px 28px", borderRadius: 14, maxWidth: 420, textAlign: "center" }}>
            {reconstructing && <div className="spinner" />}
            <div style={{ fontWeight: 700, color: "#99f6e4", marginBottom: 6 }}>CUDA gsplat 3DGS 引擎</div>
            <div style={{ fontSize: 12, color: "#cbd5e1", lineHeight: 1.5 }}>{statusMsg}</div>
          </div>
        </div>
      )}

      <div className="bottom-hint glass-hud">
        <span><span className="keycap">左键拖拽</span> 360° 环视高斯溅射</span>
        <span>拖动左侧「高斯椭球缩放」至 0.25× 可透视 4 万颗各向异性 3D 高斯球</span>
      </div>
    </div>
  );
};
