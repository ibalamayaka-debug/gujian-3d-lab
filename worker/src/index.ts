export interface Env {
  GUJIAN_3D_KV: KVNamespace;
  RATE_LIMIT_KV: KVNamespace;
  COMPUTE_BASE_URL?: string;
  COMPUTE_AUTH_TOKEN?: string;
  ALLOWED_ORIGIN: string;
  MAX_RUNS_PER_IP_PER_HOUR: string;
  ASSETS?: Fetcher;
}

const VALID_KINDS = new Set(["ai", "gs"]);
const VALID_FILES = new Set(["meta.json", "model.glb", "scene.splat", "mesh.glb"]);

function corsHeaders(env: Env): Record<string, string> {
  return {
    "Access-Control-Allow-Origin": env.ALLOWED_ORIGIN || "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Authorization",
  };
}

function jsonResp(data: unknown, status: number, env: Env): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", ...corsHeaders(env) },
  });
}

async function fetchStaticAsset(
  env: Env,
  assetPath: string,
  reqUrl: string,
  expectJson: boolean
): Promise<ArrayBuffer | null> {
  if (!env.ASSETS) return null;
  try {
    const ar = await env.ASSETS.fetch(new Request(new URL(assetPath, reqUrl)));
    if (!ar.ok) return null;
    const ct = (ar.headers.get("content-type") || "").toLowerCase();
    // Guard against Cloudflare SPA notFoundHandling returning index.html with 200
    if (ct.includes("text/html")) return null;
    if (expectJson && !ct.includes("json")) return null;
    const buf = await ar.arrayBuffer();
    if (buf.byteLength < 8) return null;
    // Also check leading bytes for `<!do` or `<htm`
    const head = new Uint8Array(buf, 0, Math.min(8, buf.byteLength));
    if (head[0] === 0x3c && (head[1] === 0x21 || head[1] === 0x68 || head[1] === 0x48)) {
      return null;
    }
    return buf;
  } catch {
    return null;
  }
}

function base64ToUint8Array(b64: string): Uint8Array {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function sha16(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("")
    .slice(0, 16);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(env) });
    }

    const url = new URL(request.url);
    const path = url.pathname;

    if (!path.startsWith("/api/")) {
      if (env.ASSETS) return env.ASSETS.fetch(request);
      return new Response("Not Found", { status: 404 });
    }

    if (path === "/api/health") {
      return jsonResp(
        {
          status: "ok",
          service: "gujian-3d-lab",
          routes: [
            "Route 1: Three.js First-Person Procedural Yingzao Fashi 3D Game",
            "Route 2: Modal GPU Open-Source Tencent Hunyuan3D-2 Image-to-3D (.glb)",
            "Route 3: Modal GPU CUDA gsplat 3D Gaussian Splatting (.splat)",
          ],
          compute_configured: Boolean(env.COMPUTE_BASE_URL),
        },
        200,
        env
      );
    }

    if (path === "/api/catalog" && request.method === "GET") {
      let staticCat: { ai: Array<{ key: string }>; gs: Array<{ key: string }> } = { ai: [], gs: [] };
      const rawBuf = await fetchStaticAsset(env, "/precomputed/catalog.json", request.url, true);
      if (rawBuf) {
        try {
          staticCat = JSON.parse(new TextDecoder().decode(rawBuf));
        } catch {}
      }

      let kvAi: Array<{ key: string }> = [];
      let kvGs: Array<{ key: string }> = [];
      try {
        const [aRaw, gRaw] = await Promise.all([
          env.GUJIAN_3D_KV.get("index:ai"),
          env.GUJIAN_3D_KV.get("index:gs"),
        ]);
        if (aRaw) kvAi = JSON.parse(aRaw);
        if (gRaw) kvGs = JSON.parse(gRaw);
      } catch {}

      const seenAi = new Set(staticCat.ai.map((x) => x.key));
      const seenGs = new Set(staticCat.gs.map((x) => x.key));

      return jsonResp(
        {
          ai: [...staticCat.ai, ...kvAi.filter((x) => !seenAi.has(x.key))],
          gs: [...staticCat.gs, ...kvGs.filter((x) => !seenGs.has(x.key))],
        },
        200,
        env
      );
    }

    const assetMatch = path.match(/^\/api\/assets\/(ai|gs)\/([a-z0-9_-]{3,40})\/([a-z0-9_.-]+)$/);
    if (assetMatch && (request.method === "GET" || request.method === "HEAD")) {
      const [, kind, key, filename] = assetMatch;
      if (!VALID_KINDS.has(kind) || !VALID_FILES.has(filename)) {
        return jsonResp({ error: "Invalid asset path" }, 400, env);
      }
      const isJson = filename.endsWith(".json");
      const contentType = isJson
        ? "application/json; charset=utf-8"
        : filename.endsWith(".glb")
          ? "model/gltf-binary"
          : "application/octet-stream";

      let buf: ArrayBuffer | null = null;
      try {
        buf = await env.GUJIAN_3D_KV.get(`${kind}:${key}:${filename}`, "arrayBuffer");
      } catch {}

      if (!buf) {
        buf = await fetchStaticAsset(env, `/precomputed/${kind}/${key}/${filename}`, request.url, isJson);
      }
      if (!buf) {
        return jsonResp({ error: "Asset not found in KV or Edge Assets" }, 404, env);
      }
      return new Response(request.method === "HEAD" ? null : buf, {
        status: 200,
        headers: {
          "Content-Type": contentType,
          "Cache-Control": "public, max-age=31536000, immutable",
          ...corsHeaders(env),
        },
      });
    }

    if (path === "/api/generate-ai" && request.method === "POST") {
      if (!env.COMPUTE_BASE_URL) {
        return jsonResp({ error: "Modal GPU endpoint not configured" }, 503, env);
      }
      let body: {
        preset_id?: string;
        image_b64?: string;
        steps?: number;
        paint_texture?: boolean;
        max_faces?: number;
      };
      try {
        body = (await request.json()) as typeof body;
      } catch {
        return jsonResp({ error: "Invalid JSON body" }, 400, env);
      }

      const ip = request.headers.get("CF-Connecting-IP") || "unknown";
      const hourBucket = Math.floor(Date.now() / 3600000);
      const rlKey = `rl:gujian:${ip}:${hourBucket}`;
      const limit = Number(env.MAX_RUNS_PER_IP_PER_HOUR || "15");
      const used = Number((await env.RATE_LIMIT_KV.get(rlKey)) || "0");
      if (used >= limit) {
        return jsonResp({ error: `Rate limit reached (${limit}/hour)` }, 429, env);
      }

      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (env.COMPUTE_AUTH_TOKEN) headers["Authorization"] = `Bearer ${env.COMPUTE_AUTH_TOKEN}`;

      const modalRes = await fetch(`${env.COMPUTE_BASE_URL.replace(/\/$/, "")}/generate-ai-3d`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          preset_id: body.preset_id || "corner_tower",
          image_b64: body.image_b64 || null,
          steps: Math.min(Math.max(Number(body.steps ?? 22), 12), 36),
          paint_texture: body.paint_texture !== false,
          max_faces: Math.min(Math.max(Number(body.max_faces ?? 22000), 8000), 40000),
        }),
      });
      if (!modalRes.ok) {
        const err = await modalRes.text();
        return jsonResp({ error: `Modal Hunyuan3D-2 failed (${modalRes.status}): ${err.slice(0, 600)}` }, 502, env);
      }

      const payload = (await modalRes.json()) as {
        meta: Record<string, unknown>;
        glb_b64: string;
      };
      const key = await sha16(`ai|${Date.now()}|${body.preset_id || "upload"}`);
      const entry = { key, ...payload.meta };

      try {
        const glbBytes = base64ToUint8Array(payload.glb_b64);
        await Promise.all([
          env.GUJIAN_3D_KV.put(`ai:${key}:meta.json`, JSON.stringify(entry)),
          env.GUJIAN_3D_KV.put(`ai:${key}:model.glb`, glbBytes),
        ]);
        const idxRaw = await env.GUJIAN_3D_KV.get("index:ai");
        const idxList: Array<{ key: string }> = idxRaw ? JSON.parse(idxRaw) : [];
        const updated = [entry, ...idxList.filter((x) => x.key !== key)].slice(0, 20);
        await Promise.all([
          env.GUJIAN_3D_KV.put("index:ai", JSON.stringify(updated)),
          env.RATE_LIMIT_KV.put(rlKey, String(used + 1), { expirationTtl: 3900 }),
        ]);
      } catch {}

      return jsonResp(
        {
          status: "ok",
          key,
          meta: entry,
          glb_b64: payload.glb_b64,
          urls: {
            meta: `/api/assets/ai/${key}/meta.json`,
            model: `/api/assets/ai/${key}/model.glb`,
          },
        },
        200,
        env
      );
    }

    if (path === "/api/reconstruct-3dgs" && request.method === "POST") {
      if (!env.COMPUTE_BASE_URL) {
        return jsonResp({ error: "Modal GPU endpoint not configured" }, 503, env);
      }
      let body: { scene_id?: string; iterations?: number; n_views?: number; quality?: string };
      try {
        body = (await request.json()) as typeof body;
      } catch {
        return jsonResp({ error: "Invalid JSON body" }, 400, env);
      }

      const ip = request.headers.get("CF-Connecting-IP") || "unknown";
      const hourBucket = Math.floor(Date.now() / 3600000);
      const rlKey = `rl:gujian:${ip}:${hourBucket}`;
      const limit = Number(env.MAX_RUNS_PER_IP_PER_HOUR || "15");
      const used = Number((await env.RATE_LIMIT_KV.get(rlKey)) || "0");
      if (used >= limit) {
        return jsonResp({ error: `Rate limit reached (${limit}/hour)` }, 429, env);
      }

      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (env.COMPUTE_AUTH_TOKEN) headers["Authorization"] = `Bearer ${env.COMPUTE_AUTH_TOKEN}`;

      const isHd = body.quality === "high" || String(body.scene_id || "").endsWith("_hd");
      const modalRes = await fetch(`${env.COMPUTE_BASE_URL.replace(/\/$/, "")}/reconstruct-3dgs`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          scene_id: body.scene_id || "taihe_palace_hd",
          iterations: Math.min(Math.max(Number(body.iterations ?? (isHd ? 4200 : 1600)), 600), 5400),
          n_views: Math.min(Math.max(Number(body.n_views ?? (isHd ? 72 : 40)), 24), 84),
          quality: isHd ? "high" : "standard",
        }),
      });
      if (!modalRes.ok) {
        const err = await modalRes.text();
        return jsonResp({ error: `Modal CUDA gsplat failed (${modalRes.status}): ${err.slice(0, 600)}` }, 502, env);
      }

      const payload = (await modalRes.json()) as {
        meta: Record<string, unknown>;
        splat_b64: string;
      };
      const key = await sha16(`gs|${Date.now()}|${body.scene_id || "taihe"}`);
      const entry = { key, ...payload.meta };

      try {
        const splatBytes = base64ToUint8Array(payload.splat_b64);
        await Promise.all([
          env.GUJIAN_3D_KV.put(`gs:${key}:meta.json`, JSON.stringify(entry)),
          env.GUJIAN_3D_KV.put(`gs:${key}:scene.splat`, splatBytes),
        ]);
        const idxRaw = await env.GUJIAN_3D_KV.get("index:gs");
        const idxList: Array<{ key: string }> = idxRaw ? JSON.parse(idxRaw) : [];
        const updated = [entry, ...idxList.filter((x) => x.key !== key)].slice(0, 20);
        await Promise.all([
          env.GUJIAN_3D_KV.put("index:gs", JSON.stringify(updated)),
          env.RATE_LIMIT_KV.put(rlKey, String(used + 1), { expirationTtl: 3900 }),
        ]);
      } catch {}

      return jsonResp(
        {
          status: "ok",
          key,
          meta: entry,
          splat_b64: payload.splat_b64,
          urls: {
            meta: `/api/assets/gs/${key}/meta.json`,
            splat: `/api/assets/gs/${key}/scene.splat`,
          },
        },
        200,
        env
      );
    }

    if (path === "/api/extract-3dgs-mesh" && request.method === "POST") {
      if (!env.COMPUTE_BASE_URL) {
        return jsonResp({ error: "Modal GPU endpoint not configured" }, 503, env);
      }
      let body: { key?: string; poisson_depth?: number; target_faces?: number };
      try {
        body = (await request.json()) as typeof body;
      } catch {
        return jsonResp({ error: "Invalid JSON body" }, 400, env);
      }
      const key = String(body.key || "").trim();
      if (!/^[a-z0-9_-]{3,40}$/.test(key)) {
        return jsonResp({ error: "Invalid 3DGS scene key" }, 400, env);
      }

      // Check cached extracted mesh first (KV -> Static Edge Assets)
      let existingMesh: ArrayBuffer | null = null;
      try {
        existingMesh = await env.GUJIAN_3D_KV.get(`gs:${key}:mesh.glb`, "arrayBuffer");
      } catch {}
      if (!existingMesh) {
        existingMesh = await fetchStaticAsset(env, `/precomputed/gs/${key}/mesh.glb`, request.url, false);
      }
      if (existingMesh) {
        return jsonResp(
          {
            status: "ok",
            cached: true,
            key,
            mesh_url: `/api/assets/gs/${key}/mesh.glb`,
            mesh_kb: Number((existingMesh.byteLength / 1024).toFixed(1)),
          },
          200,
          env
        );
      }

      // Fetch the `.splat` bytes (KV -> Static Edge) and send to Modal Screened Poisson extractor
      let splatBuf: ArrayBuffer | null = null;
      try {
        splatBuf = await env.GUJIAN_3D_KV.get(`gs:${key}:scene.splat`, "arrayBuffer");
      } catch {}
      if (!splatBuf) {
        splatBuf = await fetchStaticAsset(env, `/precomputed/gs/${key}/scene.splat`, request.url, false);
      }
      if (!splatBuf) {
        return jsonResp({ error: "Source .splat not found" }, 404, env);
      }

      const bytes = new Uint8Array(splatBuf);
      let bin = "";
      for (let i = 0; i < bytes.length; i += 0x8000) {
        bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      }
      const splat_b64 = btoa(bin);

      const headers: Record<string, string> = { "Content-Type": "application/json" };
      if (env.COMPUTE_AUTH_TOKEN) headers["Authorization"] = `Bearer ${env.COMPUTE_AUTH_TOKEN}`;
      const modalRes = await fetch(`${env.COMPUTE_BASE_URL.replace(/\/$/, "")}/extract-3dgs-mesh`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          splat_b64,
          poisson_depth: Math.min(Math.max(Number(body.poisson_depth ?? 9), 7), 10),
          target_faces: Math.min(Math.max(Number(body.target_faces ?? 55000), 15000), 90000),
        }),
      });
      if (!modalRes.ok) {
        const err = await modalRes.text();
        return jsonResp({ error: `Mesh extraction failed (${modalRes.status}): ${err.slice(0, 500)}` }, 502, env);
      }
      const payload = (await modalRes.json()) as { meta: Record<string, unknown>; glb_b64: string };
      try {
        await env.GUJIAN_3D_KV.put(`gs:${key}:mesh.glb`, base64ToUint8Array(payload.glb_b64));
      } catch {}

      return jsonResp(
        {
          status: "ok",
          cached: false,
          key,
          meta: payload.meta,
          glb_b64: payload.glb_b64,
          mesh_url: `/api/assets/gs/${key}/mesh.glb`,
        },
        200,
        env
      );
    }

    return jsonResp({ error: "Not found" }, 404, env);
  },
};
