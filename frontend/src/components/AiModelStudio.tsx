import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { Cpu, Eye, Footprints, Layers, Sparkles, Upload } from "lucide-react";
import type { AiModelEntry, LivePerfStats } from "../types";

interface AiModelStudioProps {
  models: AiModelEntry[];
  onModelCreated: (entry: AiModelEntry, glbB64: string) => void;
  onPerf: (stats: LivePerfStats) => void;
}

const PRESET_OPTIONS = [
  { id: "corner_tower", label: "故宫角楼 (Corner Tower)" },
  { id: "qinian_hall", label: "天坛祈年殿 (Hall of Prayer)" },
  { id: "yingxian_pagoda", label: "应县木塔 (Wooden Pagoda)" },
  { id: "bronze_lion", label: "太和门铜狮 (Bronze Lion)" },
];

function b64ToArrayBuffer(b64: string): ArrayBuffer {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

export const AiModelStudio: React.FC<AiModelStudioProps> = ({ models, onModelCreated, onPerf }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [selectedKey, setSelectedKey] = useState<string>("");
  const [renderStyle, setRenderStyle] = useState<"pbr" | "wireframe" | "clay">("pbr");
  const [autoSpin, setAutoSpin] = useState(true);
  const [fpWalk, setFpWalk] = useState(false);

  // Live Modal GPU generation form state
  const [presetId, setPresetId] = useState("corner_tower");
  const [uploadB64, setUploadB64] = useState<string | null>(null);
  const [uploadName, setUploadName] = useState<string>("");
  const [steps, setSteps] = useState(22);
  const [paintTexture, setPaintTexture] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string>("");
  const [localGlbCache, setLocalGlbCache] = useState<Record<string, ArrayBuffer>>({});

  const activeEntry = models.find((m) => m.key === selectedKey) || models[0] || null;
  const modelGroupRef = useRef<THREE.Group | null>(null);
  const autoSpinRef = useRef(autoSpin);
  autoSpinRef.current = autoSpin;
  const fpWalkRef = useRef(fpWalk);
  fpWalkRef.current = fpWalk;

  useEffect(() => {
    if (!selectedKey && models.length > 0) {
      setSelectedKey(models[0].key);
    }
  }, [models, selectedKey]);

  // Setup Three.js PBR Courtyard Studio Viewport
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x100e18);
    scene.fog = new THREE.FogExp2(0x100e18, 0.012);

    const camera = new THREE.PerspectiveCamera(48, el.clientWidth / el.clientHeight, 0.1, 200);
    camera.position.set(11, 7.5, 13);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 4.2, 0);
    controls.minDistance = 2.5;
    controls.maxDistance = 42;

    // Studio & Courtyard Lighting
    scene.add(new THREE.HemisphereLight(0xfff1dc, 0x262238, 1.35));
    const keyLight = new THREE.DirectionalLight(0xfff4df, 2.3);
    keyLight.position.set(14, 22, 16);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    scene.add(keyLight);
    const rimLight = new THREE.DirectionalLight(0xa855f7, 0.95);
    rimLight.position.set(-14, 10, -14);
    scene.add(rimLight);

    // Circular Marble Exhibition Pedestal + Grid Plaza
    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(36, 48),
      new THREE.MeshStandardMaterial({ color: 0x1e1b29, roughness: 0.9, metalness: 0.05 })
    );
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    scene.add(floor);

    const pedestal = new THREE.Mesh(
      new THREE.CylinderGeometry(6.8, 7.3, 0.45, 48),
      new THREE.MeshStandardMaterial({ color: 0xddd8ce, roughness: 0.52 })
    );
    pedestal.position.y = -0.22;
    pedestal.receiveShadow = true;
    scene.add(pedestal);

    const grid = new THREE.GridHelper(60, 40, 0x6d28d9, 0x2a243d);
    grid.position.y = 0.01;
    scene.add(grid);

    const modelGroup = new THREE.Group();
    scene.add(modelGroup);
    modelGroupRef.current = modelGroup;

    // Optional WASD walking around the AI-generated monument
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
    };
    window.addEventListener("resize", onResize);

    let rafId = 0;
    let prev = performance.now();
    let frames = 0;
    let clock = prev;

    const FRAME_INTERVAL_MS = 1000 / 24;
    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      if (document.hidden) return;
      const elapsed = now - prev;
      if (elapsed < FRAME_INTERVAL_MS - 1) return;
      const dt = Math.min(0.08, elapsed / 1000);
      prev = now - (elapsed % FRAME_INTERVAL_MS);

      if (autoSpinRef.current && !fpWalkRef.current) {
        modelGroup.rotation.y += dt * 0.28;
      }

      if (fpWalkRef.current) {
        const dir = new THREE.Vector3();
        camera.getWorldDirection(dir);
        dir.y = 0;
        dir.normalize();
        const right = new THREE.Vector3(-dir.z, 0, dir.x);
        const spd = 8.5 * dt;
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
      renderer.render(scene, camera);

      frames++;
      if (now - clock >= 500) {
        const fps = Math.round((frames * 1000) / (now - clock));
        frames = 0;
        clock = now;
        onPerf({
          fps,
          primitives: `${(renderer.info.render.triangles / 1000).toFixed(1)}K tris`,
          drawCalls: renderer.info.render.calls,
          vramNote: "24 FPS 省电模式 · Modal L4 一次生成",
        });
      }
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

  // Load selected `.glb` into modelGroup
  useEffect(() => {
    const group = modelGroupRef.current;
    if (!group || !activeEntry) return;

    let cancelled = false;
    setStatusMsg(`正在加载 AI 生成模型：${activeEntry.name}...`);

    const applyStyle = (obj: THREE.Object3D) => {
      obj.traverse((child) => {
        if ((child as THREE.Mesh).isMesh) {
          const mesh = child as THREE.Mesh;
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          if (!mesh.userData.origMat) {
            mesh.userData.origMat = mesh.material;
          }
          if (renderStyle === "wireframe") {
            mesh.material = new THREE.MeshStandardMaterial({
              color: 0xc084fc,
              wireframe: true,
            });
          } else if (renderStyle === "clay") {
            mesh.material = new THREE.MeshStandardMaterial({
              color: 0xe5dfd5,
              roughness: 0.72,
              metalness: 0.05,
            });
          } else {
            mesh.material = mesh.userData.origMat;
          }
        }
      });
    };

    const loadBuffer = (buf: ArrayBuffer) => {
      const loader = new GLTFLoader();
      loader.parse(
        buf,
        "",
        (gltf) => {
          if (cancelled) return;
          while (group.children.length) group.remove(group.children[0]);
          const root = gltf.scene;
          // Normalize onto pedestal y=0
          const box = new THREE.Box3().setFromObject(root);
          const size = new THREE.Vector3();
          const center = new THREE.Vector3();
          box.getSize(size);
          box.getCenter(center);
          const maxDim = Math.max(size.x, size.y, size.z, 0.01);
          const sc = 9.2 / maxDim;
          root.scale.setScalar(sc);
          root.position.set(-center.x * sc, -box.min.y * sc, -center.z * sc);
          applyStyle(root);
          group.add(root);
          setStatusMsg("");
        },
        (err) => {
          if (!cancelled) setStatusMsg(`GLB 解析失败: ${String(err)}`);
        }
      );
    };

    const cached = localGlbCache[activeEntry.key];
    if (cached) {
      loadBuffer(cached);
    } else {
      fetch(`/api/assets/ai/${activeEntry.key}/model.glb`)
        .then((r) => {
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          return r.arrayBuffer();
        })
        .then((buf) => {
          if (cancelled) return;
          setLocalGlbCache((prev) => ({ ...prev, [activeEntry.key]: buf }));
          loadBuffer(buf);
        })
        .catch((err) => {
          if (!cancelled) setStatusMsg(`加载失败: ${err.message}`);
        });
    }

    return () => {
      cancelled = true;
    };
  }, [activeEntry, localGlbCache]);

  // Re-apply PBR / Wireframe / Clay style without reloading
  useEffect(() => {
    const group = modelGroupRef.current;
    if (!group) return;
    group.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        if (!mesh.userData.origMat) mesh.userData.origMat = mesh.material;
        if (renderStyle === "wireframe") {
          mesh.material = new THREE.MeshStandardMaterial({ color: 0xc084fc, wireframe: true });
        } else if (renderStyle === "clay") {
          mesh.material = new THREE.MeshStandardMaterial({ color: 0xe5dfd5, roughness: 0.72 });
        } else {
          mesh.material = mesh.userData.origMat;
        }
      }
    });
  }, [renderStyle]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadName(file.name);
    const reader = new FileReader();
    reader.onload = () => setUploadB64(String(reader.result || ""));
    reader.readAsDataURL(file);
  };

  const handleGenerateLive = async () => {
    setGenerating(true);
    setStatusMsg("正在调用 Modal NVIDIA L4 GPU 运行开源 Tencent Hunyuan3D-2 生成 3D 网格与 PBR 贴图（约 25–60s）...");
    try {
      const res = await fetch("/api/generate-ai", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          preset_id: presetId,
          image_b64: uploadB64,
          steps,
          paint_texture: paintTexture,
          max_faces: 22000,
        }),
      });
      const data = (await res.json()) as {
        error?: string;
        key: string;
        meta: AiModelEntry;
        glb_b64: string;
      };
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      const buf = b64ToArrayBuffer(data.glb_b64);
      setLocalGlbCache((prev) => ({ ...prev, [data.key]: buf }));
      onModelCreated(data.meta, data.glb_b64);
      setSelectedKey(data.key);
      setStatusMsg("");
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "AI 3D 生成失败");
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="viewport-full">
      <div ref={mountRef} className="viewport-full" />

      {/* Left AI Model Library & Live Modal GPU Generator */}
      <aside className="side-panel side-left glass-hud">
        <div className="panel-header">
          <span style={{ color: "#e9d5ff", display: "flex", alignItems: "center", gap: 6 }}>
            <Sparkles size={15} /> 路线二 · Hunyuan3D-2 AI 生成
          </span>
          <span className="mono" style={{ fontSize: 10, color: "#c084fc" }}>
            Modal L4 GPU
          </span>
        </div>

        <div className="panel-body">
          <div>
            <div className="sec-title">
              <span>已生成的开源 AI 古建 (.glb)</span>
              <span className="mono">{models.length} 个</span>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {models.map((m) => (
                <button
                  key={m.key}
                  className={`card-btn ${activeEntry?.key === m.key ? "selected" : ""}`}
                  onClick={() => setSelectedKey(m.key)}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontSize: 12.5, fontWeight: 700, color: "#f5d0fe" }}>
                      {m.name.split("·")[0]}
                    </span>
                    <span className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
                      {(m.faces / 1000).toFixed(1)}K 面
                    </span>
                  </div>
                  <div style={{ fontSize: 10, color: "#94a3b8", marginTop: 2 }}>
                    {m.glb_kb} KB · {m.timing_sec.total}s GPU · ≈ ¥{m.est_cost_rmb}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Live Modal GPU Generation Form */}
          <div className="info-box" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="sec-title" style={{ marginBottom: 0 }}>
              <span>实时上传古建照片 · Modal GPU 现算</span>
            </div>
            <select
              value={presetId}
              onChange={(e) => {
                setPresetId(e.target.value);
                setUploadB64(null);
                setUploadName("");
              }}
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
              {PRESET_OPTIONS.map((o) => (
                <option key={o.id} value={o.id}>
                  {o.label}
                </option>
              ))}
            </select>

            <label
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                gap: 6,
                padding: "7px 10px",
                borderRadius: 8,
                border: "1px dashed rgba(216,180,254,0.45)",
                cursor: "pointer",
                fontSize: 11,
                color: "#e9d5ff",
              }}
            >
              <Upload size={13} />
              <span>{uploadName ? `已选: ${uploadName.slice(0, 20)}` : "或上传任意中国古建照片 (PNG/JPG)"}</span>
              <input type="file" accept="image/*" onChange={handleFileChange} style={{ display: "none" }} />
            </label>

            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10.5 }}>
              <span>Flow Matching 步数</span>
              <span className="mono" style={{ color: "#e9d5ff" }}>
                {steps} steps
              </span>
            </div>
            <input type="range" min={14} max={34} step={2} value={steps} onChange={(e) => setSteps(Number(e.target.value))} />

            <label style={{ display: "flex", justifyContent: "space-between", fontSize: 11, cursor: "pointer" }}>
              <span>开启 Hunyuan3D-2 PBR 彩绘贴图</span>
              <input
                type="checkbox"
                checked={paintTexture}
                onChange={(e) => setPaintTexture(e.target.checked)}
              />
            </label>

            <button className="cta-btn purple" onClick={handleGenerateLive} disabled={generating}>
              <Cpu size={14} />
              <span>{generating ? "Modal L4 GPU 生成中..." : "Modal GPU 实时生成 3D (.glb)"}</span>
            </button>
          </div>

          {/* Render Mode Toggles */}
          <div>
            <div className="sec-title">
              <span>材质检视与游览模式</span>
            </div>
            <div className="chip-grid">
              <button className={`chip-btn ${renderStyle === "pbr" ? "on" : ""}`} onClick={() => setRenderStyle("pbr")}>
                <Eye size={12} /> PBR 彩绘
              </button>
              <button
                className={`chip-btn ${renderStyle === "wireframe" ? "on" : ""}`}
                onClick={() => setRenderStyle("wireframe")}
              >
                <Layers size={12} /> 线框拓扑
              </button>
              <button className={`chip-btn ${renderStyle === "clay" ? "on" : ""}`} onClick={() => setRenderStyle("clay")}>
                <Sparkles size={12} /> 白模素体
              </button>
              <button className={`chip-btn ${fpWalk ? "on" : ""}`} onClick={() => setFpWalk((w) => !w)}>
                <Footprints size={12} /> {fpWalk ? "WASD 漫步中" : "开启 WASD"}
              </button>
            </div>
          </div>
        </div>
      </aside>

      {/* Right GPU Telemetry Drawer */}
      {activeEntry && (
        <aside className="side-panel side-right glass-hud">
          <div className="panel-header">
            <span style={{ color: "#f5d0fe" }}>AI 3D 实测指标</span>
            <span className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
              {activeEntry.glb_kb} KB
            </span>
          </div>
          <div className="panel-body">
            {activeEntry.input_thumb_b64 && (
              <div style={{ textAlign: "center" }}>
                <div className="sec-title">
                  <span>输入参考图 (单视角照片)</span>
                </div>
                <img
                  src={`data:image/png;base64,${activeEntry.input_thumb_b64}`}
                  alt={activeEntry.name}
                  style={{
                    width: "100%",
                    maxHeight: 155,
                    objectFit: "contain",
                    borderRadius: 10,
                    background: "rgba(0,0,0,0.4)",
                    border: "1px solid rgba(255,255,255,0.12)",
                  }}
                />
              </div>
            )}

            <div className="kpi-row">
              <div className="kpi-box">
                <div className="kpi-lbl">网格面数</div>
                <div className="kpi-num mono" style={{ color: "#e9d5ff" }}>
                  {(activeEntry.faces / 1000).toFixed(1)}K
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">GPU 耗时</div>
                <div className="kpi-num mono" style={{ color: "#fbbf24" }}>
                  {activeEntry.timing_sec.total}s
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">显存峰值</div>
                <div className="kpi-num mono" style={{ color: "#38bdf8" }}>
                  {activeEntry.peak_vram_gb} GB
                </div>
              </div>
              <div className="kpi-box">
                <div className="kpi-lbl">单次算力费</div>
                <div className="kpi-num mono" style={{ color: "#34d399" }}>
                  ¥{activeEntry.est_cost_rmb}
                </div>
              </div>
            </div>

            <div className="info-box">
              <div style={{ fontWeight: 700, color: "#e9d5ff", marginBottom: 4 }}>{activeEntry.name}</div>
              <div>• <strong>开源模型：</strong>{activeEntry.model}</div>
              <div>• <strong>云端显卡：</strong>{activeEntry.gpu}</div>
              <div>
                • <strong>阶段耗时：</strong>几何 {activeEntry.timing_sec.shape}s + 贴图 {activeEntry.timing_sec.texture}s
              </div>
              <div>• <strong>优点：</strong>单张古建照片即可自动生成 3D 轮廓与贴图，适合石狮、角楼、木塔等单体资产。</div>
              <div>• <strong>局限：</strong>背面细节靠 AI 脑补，近距离斗拱榫卯不如路线一精确。</div>
            </div>

            <button className="chip-btn" onClick={() => setAutoSpin((s) => !s)}>
              {autoSpin ? "暂停自动旋转" : "开启自动旋转"}
            </button>
          </div>
        </aside>
      )}

      {(generating || statusMsg) && (
        <div className="loading-veil">
          <div className="glass-hud" style={{ padding: "22px 28px", borderRadius: 14, maxWidth: 420, textAlign: "center" }}>
            {generating && <div className="spinner" />}
            <div style={{ fontWeight: 700, color: "#f5d0fe", marginBottom: 6 }}>Hunyuan3D-2 GPU 引擎</div>
            <div style={{ fontSize: 12, color: "#cbd5e1", lineHeight: 1.5 }}>{statusMsg}</div>
          </div>
        </div>
      )}

      <div className="bottom-hint glass-hud">
        <span><span className="keycap">左键拖拽</span> 360° 检视 AI 模型</span>
        <span><span className="keycap">滚轮</span> 放大观察贴图</span>
        <span>开启「线框拓扑」可对比 AI 网格密度</span>
      </div>
    </div>
  );
};
