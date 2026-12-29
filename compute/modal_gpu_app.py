"""
Modal Serverless NVIDIA L4 (24 GB VRAM) GPU Engine for GuJian 3D Lab.
Hosts two genuine open-source 3D GPU pipelines side-by-side:
  1. POST /generate-ai-3d    -> Tencent Hunyuan3D-2mini + Hunyuan3D-2 PBR Paint (.glb)
  2. POST /reconstruct-3dgs  -> Nerfstudio CUDA `gsplat` 3D Gaussian Splatting (.splat)
"""

import os
from pathlib import Path

import modal

app = modal.App("gujian-3d-gpu")
HERE = Path(__file__).parent
hf_vol = modal.Volume.from_name("gujian-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install(
        "git",
        "build-essential",
        "ninja-build",
        "libgl1",
        "libglib2.0-0",
        "libgomp1",
        "libsm6",
        "libxext6",
        "libxrender1",
    )
    .env(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": "8.9",
            "TORCH_EXTENSIONS_DIR": "/opt/torch_ext",
            "CC": "gcc",
            "CXX": "g++",
            "HF_HOME": "/cache/hf",
            "U2NET_HOME": "/cache/hf/u2net",
            "MAX_JOBS": "8",
        }
    )
    .pip_install(
        "torch==2.5.1+cu124",
        "torchvision==0.20.1+cu124",
        "gsplat",
        "diffusers",
        "transformers",
        "accelerate",
        "einops",
        "omegaconf",
        "trimesh",
        "pygltflib",
        "xatlas",
        "fast-simplification",
        "opencv-python-headless",
        "pillow",
        "scipy",
        "numpy<2.0",
        "rembg",
        "onnxruntime",
        "pybind11",
        "ninja",
        "huggingface_hub",
        "requests",
        "scikit-image",
        "fastapi[standard]",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git /opt/Hunyuan3D-2",
        "pip install --no-deps -e /opt/Hunyuan3D-2",
        "cd /opt/Hunyuan3D-2/hy3dgen/texgen/custom_rasterizer && python setup.py install",
        "cd /opt/Hunyuan3D-2/hy3dgen/texgen/differentiable_renderer && python setup.py build_ext --inplace",
        "python -c 'import gsplat.cuda._backend as b; assert b._C is not None; print(\"gsplat CUDA precompiled OK\")'",
    )
    .pip_install("transformers==4.46.3", "diffusers==0.31.0", "huggingface_hub==0.27.1", "pymeshlab", "tqdm")
    .add_local_file(str(HERE / "gujian_engines.py"), "/app/gujian_engines.py", copy=True)
)


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=24576,
    timeout=600,
    scaledown_window=180,
    volumes={"/cache/hf": hf_vol},
    secrets=[modal.Secret.from_name("pipe-calc3d-secrets")],
)
@modal.asgi_app()
def fastapi_app():
    import sys

    sys.path.insert(0, "/app")
    import torch
    from fastapi import Body, FastAPI, Header, HTTPException
    from gujian_engines import (
        AI_PRESETS,
        GS_PRESETS,
        extract_hard_mesh_from_splat,
        run_cuda_gsplat_reconstruction,
        run_hunyuan3d_generation,
    )

    web_app = FastAPI(title="GuJian 3D Lab — Modal GPU (Hunyuan3D-2 + CUDA gsplat 3DGS)")

    @web_app.get("/health")
    def health():
        import gsplat

        return {
            "status": "ok",
            "rev": "v1-hunyuan3d2-gsplat",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "torch_version": torch.__version__,
            "gsplat_version": getattr(gsplat, "__version__", "installed"),
            "ai_presets": list(AI_PRESETS.keys()),
            "gs_presets": list(GS_PRESETS.keys()),
        }

    @web_app.post("/generate-ai-3d")
    def generate_ai_3d(payload: dict = Body(...), authorization: str | None = Header(default=None)):
        expected = os.environ.get("COMPUTE_AUTH_TOKEN", "")
        if expected and (not authorization or authorization != f"Bearer {expected}"):
            raise HTTPException(status_code=401, detail="Unauthorized")
        try:
            res = run_hunyuan3d_generation(
                image_b64=payload.get("image_b64"),
                preset_id=str(payload.get("preset_id", "corner_tower")),
                steps=int(payload.get("steps", 24)),
                paint_texture=bool(payload.get("paint_texture", True)),
                max_faces=int(payload.get("max_faces", 24000)),
            )
            try:
                hf_vol.commit()
            except Exception:
                pass
            return res
        except Exception as exc:
            import traceback

            raise HTTPException(status_code=500, detail=f"{exc}\n{traceback.format_exc()[-1000:]}")

    @web_app.post("/reconstruct-3dgs")
    def reconstruct_3dgs(payload: dict = Body(...), authorization: str | None = Header(default=None)):
        expected = os.environ.get("COMPUTE_AUTH_TOKEN", "")
        if expected and (not authorization or authorization != f"Bearer {expected}"):
            raise HTTPException(status_code=401, detail="Unauthorized")
        try:
            res = run_cuda_gsplat_reconstruction(
                scene_id=str(payload.get("scene_id", "taihe_palace_hd")),
                iterations=int(payload.get("iterations", 1600)),
                n_views=int(payload.get("n_views", 40)),
                quality=payload.get("quality"),
            )
            return res
        except Exception as exc:
            import traceback

            raise HTTPException(status_code=500, detail=f"{exc}\n{traceback.format_exc()[-1000:]}")

    @web_app.post("/extract-3dgs-mesh")
    def extract_3dgs_mesh(payload: dict = Body(...), authorization: str | None = Header(default=None)):
        expected = os.environ.get("COMPUTE_AUTH_TOKEN", "")
        if expected and (not authorization or authorization != f"Bearer {expected}"):
            raise HTTPException(status_code=401, detail="Unauthorized")
        try:
            import base64

            splat_b64 = payload.get("splat_b64")
            if not splat_b64:
                raise ValueError("splat_b64 is required")
            splat_bytes = base64.b64decode(splat_b64)
            return extract_hard_mesh_from_splat(
                splat_bytes=splat_bytes,
                poisson_depth=int(payload.get("poisson_depth", 9)),
                target_faces=int(payload.get("target_faces", 55000)),
            )
        except Exception as exc:
            import traceback

            raise HTTPException(status_code=500, detail=f"{exc}\n{traceback.format_exc()[-1000:]}")

    return web_app
