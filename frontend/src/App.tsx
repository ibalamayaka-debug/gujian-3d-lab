import React, { useCallback, useEffect, useState } from "react";
import { BarChart3, Footprints, Gem, Landmark, Layers, Sparkles } from "lucide-react";
import { AiModelStudio } from "./components/AiModelStudio";
import { CompareBenchmark } from "./components/CompareBenchmark";
import { GamePalaceView } from "./components/GamePalaceView";
import { GsplatViewer } from "./components/GsplatViewer";
import { TreasureGalleryView } from "./components/TreasureGalleryView";
import type { AiModelEntry, CatalogResponse, GsSceneEntry, LabTab, LivePerfStats } from "./types";

export default function App() {
  const [tab, setTab] = useState<LabTab>("game");
  const [aiModels, setAiModels] = useState<AiModelEntry[]>([]);
  const [gsScenes, setGsScenes] = useState<GsSceneEntry[]>([]);
  const [perf, setPerf] = useState<LivePerfStats>({
    fps: 60,
    primitives: "—",
    drawCalls: 0,
    vramNote: "WebGL2 Ready",
  });

  useEffect(() => {
    let alive = true;
    fetch("/api/catalog")
      .then((r) => (r.ok ? (r.json() as Promise<CatalogResponse>) : Promise.reject(new Error("catalog"))))
      .then((data) => {
        if (!alive) return;
        setAiModels(data.ai || []);
        setGsScenes(data.gs || []);
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  const handlePerf = useCallback((stats: LivePerfStats) => {
    setPerf(stats);
  }, []);

  const handleAiCreated = useCallback((entry: AiModelEntry) => {
    setAiModels((prev) => [entry, ...prev.filter((x) => x.key !== entry.key)]);
  }, []);

  const handleGsCreated = useCallback((entry: GsSceneEntry) => {
    setGsScenes((prev) => [entry, ...prev.filter((x) => x.key !== entry.key)]);
  }, []);

  return (
    <div className="lab-shell">
      {/* Top Unified Comparison Navigation */}
      <header className="top-nav glass-hud">
        <div className="brand-wrap">
          <div className="brand-emblem">
            <Landmark size={19} />
          </div>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="serif" style={{ fontSize: 16, fontWeight: 700, color: "#fef08a" }}>
                古建三境 · GuJian 3D Lab
              </span>
              <span
                className="mono"
                style={{
                  fontSize: 10,
                  padding: "2px 7px",
                  borderRadius: 999,
                  background: "rgba(250,204,21,0.14)",
                  border: "1px solid rgba(250,204,21,0.38)",
                  color: "#fde047",
                }}
              >
                Modal L4 GPU × Cloudflare
              </span>
            </div>
            <div style={{ fontSize: 10.5, color: "#94a3b8" }}>
              中国古建筑 3D 游览三大开源路线同屏实测对比
            </div>
          </div>
        </div>

        <nav className="route-tabs" aria-label="3D Routes">
          <button
            className={`route-tab ${tab === "game" ? "active-game" : ""}`}
            onClick={() => setTab("game")}
          >
            <Footprints size={14} />
            <span>① 3D古建漫游</span>
          </button>
          <button
            className={`route-tab ${tab === "treasures" ? "active-treasures" : ""}`}
            onClick={() => setTab("treasures")}
          >
            <Gem size={14} />
            <span>国宝珍玩 3D 馆</span>
          </button>
          <button
            className={`route-tab ${tab === "ai3d" ? "active-ai3d" : ""}`}
            onClick={() => setTab("ai3d")}
          >
            <Sparkles size={14} />
            <span>② AI生3D</span>
          </button>
          <button
            className={`route-tab ${tab === "gsplat" ? "active-gsplat" : ""}`}
            onClick={() => setTab("gsplat")}
          >
            <Layers size={14} />
            <span>③ 3DGS溅射</span>
          </button>
          <button
            className={`route-tab ${tab === "compare" ? "active-compare" : ""}`}
            onClick={() => setTab("compare")}
          >
            <BarChart3 size={14} />
            <span>对比</span>
          </button>
        </nav>

        <div className="perf-pill mono">
          <span style={{ color: "#34d399", fontWeight: 700 }}>{perf.fps} FPS</span>
          <span style={{ color: "#cbd5e1" }}>{perf.primitives}</span>
          <span style={{ color: "#94a3b8" }}>{perf.drawCalls} calls</span>
        </div>
      </header>

      {/* Active Route Viewport */}
      {tab === "game" && <GamePalaceView onPerf={handlePerf} />}
      {tab === "treasures" && <TreasureGalleryView onPerf={handlePerf} />}
      {tab === "ai3d" && (
        <AiModelStudio models={aiModels} onModelCreated={handleAiCreated} onPerf={handlePerf} />
      )}
      {tab === "gsplat" && (
        <GsplatViewer scenes={gsScenes} onSceneCreated={handleGsCreated} onPerf={handlePerf} />
      )}
      {tab === "compare" && (
        <CompareBenchmark aiModels={aiModels} gsScenes={gsScenes} onSwitchTab={setTab} />
      )}
    </div>
  );
}
