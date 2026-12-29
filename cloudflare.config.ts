import { bindings, defineConfig } from "cf/config";
import * as entrypoint from "./worker/src/index.ts" with { type: "cf-worker" };

export default defineConfig({
  worker: {
    name: "gujian-3d-lab",
    compatibilityDate: "2026-11-17",
    entrypoint,
    assets: {
      notFoundHandling: "single-page-application",
      runWorkerFirst: ["/api/*"],
    },
    env: {
      GUJIAN_3D_KV: bindings.kv({ id: "2544eaf0c54048418c69b3dc8ccbda15" }),
      RATE_LIMIT_KV: bindings.kv({ id: "881e01edca014d0c8236b3c61688a937" }),
      COMPUTE_BASE_URL: bindings.text(
        "https://ibalamayaka-debug--gujian-3d-gpu-fastapi-app.us-east.modal.run"
      ),
      COMPUTE_AUTH_TOKEN: bindings.secret(),
      ALLOWED_ORIGIN: bindings.text("*"),
      MAX_RUNS_PER_IP_PER_HOUR: bindings.text("15"),
      ASSETS: bindings.assets(),
    },
  },
});
