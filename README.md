# 古建三境 · GuJian 3D Lab

**One Cloudflare Web App Comparing All 3 Open-Source 3D Chinese Ancient Architecture Exploration Paradigms (Modal NVIDIA L4 GPU + Cloudflare Workers + Three.js + WebGL2 EWA 3DGS).**

- **Live 3D Comparison Web App:** https://gujian-3d-lab.ibalamayaka.workers.dev
- **Cloud GPU Backend:** Modal Linux NVIDIA L4 (24 GB VRAM) running **Tencent Hunyuan3D-2** & **Nerfstudio CUDA `gsplat`**
- **Edge Deployment:** Cloudflare Workers (`cf` CLI) + Static Edge Assets `/precomputed/` + `GUJIAN_3D_KV`

## Three Interactive Modes Inside One App

1. **路线一 · 3D 游戏漫游（Three.js《营造法式》第一人称漫游）**
   - Procedural PBR **Hall of Supreme Harmony (太和殿)** & **Temple of Heaven Hall of Prayer (祈年殿)** with carved marble balustrades, walkable 3-tier Sumeru terraces, `InstancedMesh` dougong brackets, curved upturned eaves, and Canvas-painted Hexi polychrome architraves.
   - WASD first-person stair-climbing + 4 atmosphere presets (`晨曦金阳`, `正午晴空`, `紫禁落雪`, `元宵灯夜`). **0 Cloud GPU cost.**
2. **路线二 · 开源 AI 图生 3D 大模型（Modal L4 GPU · Tencent Hunyuan3D-2）**
   - Pre-generated textured `.glb` heritage monuments (**故宫角楼**, **天坛祈年殿**, **应县木塔**) + live photo upload to generate custom 3D Chinese ancient buildings on Modal GPU, inspectable in PBR / Wireframe / Clay / WASD modes.
3. **路线三 · CUDA `gsplat` 3D 高斯溅射实景漫游（WebGL2 EWA `.splat` 渲染器）**
   - Real multi-view differentiable 3D Gaussian Splatting trained on Modal NVIDIA L4 GPU via Nerfstudio `gsplat`, exported to standard 32-byte `.splat` binary files, rendered in-browser at 60 FPS with custom WebGL2 EWA covariance projection, real-time counting depth sort, ellipsoid scale inspection, and live Modal GPU re-training.
4. **三方案全景对比（Live Benchmark Panel）**
   - Real measured latency, GPU VRAM, PSNR, asset size, FPS, and per-run vs 10,000-visitor cloud compute costs.
