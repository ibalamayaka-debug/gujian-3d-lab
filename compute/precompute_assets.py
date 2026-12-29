"""
Precompute real open-source AI 3D models (.glb via Tencent Hunyuan3D-2) and real CUDA `gsplat`
3D Gaussian Splatting scenes (.splat) on Modal NVIDIA L4 GPU, saving them under public/precomputed/
so Cloudflare Workers serves them globally at zero GPU cost.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "public" / "precomputed"
MODAL_URL = "https://ibalamayaka-debug--gujian-3d-gpu-fastapi-app.us-east.modal.run"

AI_JOBS = [
    {"key": "corner_tower", "preset_id": "corner_tower", "steps": 22, "paint_texture": True, "max_faces": 20000},
    {"key": "qinian_hall", "preset_id": "qinian_hall", "steps": 22, "paint_texture": True, "max_faces": 20000},
    {"key": "yingxian_pagoda", "preset_id": "yingxian_pagoda", "steps": 22, "paint_texture": True, "max_faces": 20000},
]

GS_JOBS = [
    {"key": "taihe_palace_gs", "scene_id": "taihe_palace_gs", "iterations": 1600, "n_views": 40},
    {"key": "qinian_rotunda_gs", "scene_id": "qinian_rotunda_gs", "iterations": 1600, "n_views": 40},
    {"key": "pagoda_pavilion_gs", "scene_id": "pagoda_pavilion_gs", "iterations": 1600, "n_views": 40},
]


def post_json(path: str, payload: dict, token: str, timeout: int = 420) -> dict:
    req = urllib.request.Request(
        f"{MODAL_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        print(f"HTTP {e.code} on {path}: {body[:1400]}", file=sys.stderr, flush=True)
        raise


def main() -> None:
    token = os.environ.get("COMPUTE_AUTH_TOKEN", "").strip()
    if not token:
        print("ERROR: COMPUTE_AUTH_TOKEN missing", file=sys.stderr)
        sys.exit(1)

    with urllib.request.urlopen(f"{MODAL_URL}/health", timeout=120) as r:
        print("Modal GPU Health:", r.read().decode("utf-8"), flush=True)

    ai_catalog: list[dict] = []
    gs_catalog: list[dict] = []

    # 1. Reconstruct 3 genuine CUDA gsplat 3DGS scenes (reuse if already saved)
    for job in GS_JOBS:
        key = job["key"]
        cdir = OUT_DIR / "gs" / key
        if (cdir / "meta.json").exists() and (cdir / "scene.splat").exists():
            meta = json.loads((cdir / "meta.json").read_text(encoding="utf-8"))
            print(f"✓ 3DGS {key} (reused) | {meta['num_gaussians']} splats | {meta['final_psnr_db']} dB", flush=True)
            gs_catalog.append(meta)
            continue
        print(f"-> Training CUDA gsplat 3DGS: {key} ({job['iterations']} iters)...", flush=True)
        res = post_json("/reconstruct-3dgs", job, token)
        meta = {"key": key, **res["meta"]}
        splat_bytes = base64.b64decode(res["splat_b64"])
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
        (cdir / "scene.splat").write_bytes(splat_bytes)
        print(
            f"✓ 3DGS {key} | {meta['num_gaussians']} splats | {meta['final_psnr_db']} dB | "
            f"{meta['splat_kb']} KB | {meta['timing_sec']}s | ¥{meta['est_cost_rmb']}",
            flush=True,
        )
        gs_catalog.append(meta)

    # 2. Generate 3 genuine open-source Tencent Hunyuan3D-2 textured .glb models
    for job in AI_JOBS:
        key = job["key"]
        print(f"-> Generating Hunyuan3D-2 AI model: {key}...", flush=True)
        res = post_json("/generate-ai-3d", job, token)
        meta = {"key": key, **res["meta"]}
        glb_bytes = base64.b64decode(res["glb_b64"])
        cdir = OUT_DIR / "ai" / key
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "meta.json").write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
        (cdir / "model.glb").write_bytes(glb_bytes)
        print(
            f"✓ AI {key} | {meta['faces']} faces | textured={meta['textured']} | "
            f"{meta['glb_kb']} KB | {meta['timing_sec']['total']}s | ¥{meta['est_cost_rmb']}",
            flush=True,
        )
        ai_catalog.append(meta)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = {"ai": ai_catalog, "gs": gs_catalog}
    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"Saved catalog.json: {len(ai_catalog)} AI models + {len(gs_catalog)} 3DGS scenes!", flush=True)


if __name__ == "__main__":
    main()
