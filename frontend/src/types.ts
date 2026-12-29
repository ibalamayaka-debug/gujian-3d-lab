export type LabTab = "game" | "treasures" | "ai3d" | "gsplat" | "compare";

export type GameMonument = "taihe" | "qinian";
export type WeatherMood = "dawn" | "noon" | "snow" | "lantern";

export type TreasureId = "cabbage" | "dongpo" | "ding" | "meiping" | "showcase";
export type TreasureLightMood = "backlight" | "spotlight" | "warm";

export interface AiModelEntry {
  key: string;
  preset_id: string;
  name: string;
  dynasty: string;
  style: string;
  model: string;
  textured: boolean;
  input_source: string;
  gpu: string;
  peak_vram_gb: number;
  vertices: number;
  faces: number;
  glb_kb: number;
  timing_sec: {
    shape: number;
    texture: number;
    total: number;
  };
  est_cost_rmb: number;
  input_thumb_b64?: string;
}

export interface GsSceneEntry {
  key: string;
  scene_id: string;
  quality?: "high" | "standard";
  resolution?: string;
  name: string;
  subtitle: string;
  engine: string;
  gpu: string;
  peak_vram_gb: number;
  training_views: number;
  iterations: number;
  num_gaussians: number;
  final_psnr_db: number;
  splat_kb: number;
  timing_sec: number;
  est_cost_rmb: number;
  curve: Array<{
    step: number;
    loss: number;
    psnr_db: number;
    gaussians: number;
  }>;
  preview_b64?: string;
  has_mesh?: boolean;
  mesh_meta?: {
    method: string;
    vertices: number;
    faces: number;
    mesh_kb: number;
    extract_sec: number;
  };
}

export interface CatalogResponse {
  ai: AiModelEntry[];
  gs: GsSceneEntry[];
}

export interface LivePerfStats {
  fps: number;
  primitives: string;
  drawCalls: number;
  vramNote: string;
}
