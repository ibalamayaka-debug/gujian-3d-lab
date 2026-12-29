import * as THREE from "three";

export interface TreasurePbrSet {
  map: THREE.CanvasTexture;
  normalMap?: THREE.CanvasTexture;
  roughnessMap?: THREE.CanvasTexture;
}

function finalizeTex(
  canvas: HTMLCanvasElement,
  repX: number,
  repY: number,
  anisotropy: number,
  isColor: boolean
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repX, repY);
  tex.anisotropy = anisotropy;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function hash2(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return n - Math.floor(n);
}

function heightToNormalCanvas(heightCanvas: HTMLCanvasElement, strength = 2.6): HTMLCanvasElement {
  const w = heightCanvas.width;
  const h = heightCanvas.height;
  const src = heightCanvas.getContext("2d")!.getImageData(0, 0, w, h).data;
  const out = document.createElement("canvas");
  out.width = w;
  out.height = h;
  const octx = out.getContext("2d")!;
  const img = octx.createImageData(w, h);
  const dst = img.data;

  const sample = (x: number, y: number) => src[(((y + h) % h) * w + ((x + w) % w)) * 4] / 255;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const tl = sample(x - 1, y - 1);
      const t = sample(x, y - 1);
      const tr = sample(x + 1, y - 1);
      const l = sample(x - 1, y);
      const r = sample(x + 1, y);
      const bl = sample(x - 1, y + 1);
      const b = sample(x, y + 1);
      const br = sample(x + 1, y + 1);

      const dx = (tr + 2 * r + br - (tl + 2 * l + bl)) * strength;
      const dy = (bl + 2 * b + br - (tl + 2 * t + tr)) * strength;
      const inv = 1 / Math.hypot(dx, dy, 1);
      const idx = (y * w + x) * 4;
      dst[idx] = Math.round((-dx * inv * 0.5 + 0.5) * 255);
      dst[idx + 1] = Math.round((dy * inv * 0.5 + 0.5) * 255);
      dst[idx + 2] = Math.round((inv * 0.5 + 0.5) * 255);
      dst[idx + 3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  return out;
}

// 1. 1024x1024 Jadeite Cabbage Leaf PBR (翠玉白菜 · 冰糯白玉帮 -> 翠绿翡翠叶脉 + 矿物棉絮纹 + 雕玉光泽)
export function makeJadeiteLeafPbr(anisotropy: number): TreasurePbrSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  const cRough = document.createElement("canvas");
  cCol.width = cHeight.width = cRough.width = W;
  cCol.height = cHeight.height = cRough.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;
  const rtx = cRough.getContext("2d")!;

  // Vertical gradient: canvas y=H (UV v=0 bottom stalk) -> milky jade white; y=0 (UV v=1 top tip) -> rich emerald jadeite
  const grad = ctx.createLinearGradient(0, H, 0, 0);
  grad.addColorStop(0.0, "#f3f5ef");
  grad.addColorStop(0.32, "#eaf0e5");
  grad.addColorStop(0.47, "#bfe0be");
  grad.addColorStop(0.62, "#46a666");
  grad.addColorStop(0.8, "#1b7d42");
  grad.addColorStop(1.0, "#0e542b");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  htx.fillStyle = "#787878";
  htx.fillRect(0, 0, W, H);
  // Polished jadeite wax-luster roughness (~0.18 - 0.30)
  rtx.fillStyle = "#3e3e3e";
  rtx.fillRect(0, 0, W, H);

  // Organic mineral jadeite mottling & translucent emerald clouds (翡翠色根与棉絮纹理)
  for (let i = 0; i < 220; i++) {
    const px = hash2(i, 1.3) * W;
    const py = hash2(i, 7.9) * H;
    const rad = 26 + hash2(i, 12.1) * 95;
    const isGreenZone = py < H * 0.58;
    const g = ctx.createRadialGradient(px, py, 2, px, py, rad);
    if (isGreenZone) {
      g.addColorStop(0, i % 3 === 0 ? "rgba(12, 72, 34, 0.24)" : "rgba(130, 224, 152, 0.16)");
    } else {
      g.addColorStop(0, i % 2 === 0 ? "rgba(255, 255, 252, 0.26)" : "rgba(182, 212, 186, 0.14)");
    }
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }

  // Central thick white jade stalk midrib (白菜白玉主脉) running up the center
  const ribGrad = ctx.createLinearGradient(W * 0.34, 0, W * 0.66, 0);
  ribGrad.addColorStop(0.0, "rgba(244,248,240,0)");
  ribGrad.addColorStop(0.32, "rgba(244,248,240,0.45)");
  ribGrad.addColorStop(0.5, "rgba(252,254,248,0.78)");
  ribGrad.addColorStop(0.68, "rgba(244,248,240,0.45)");
  ribGrad.addColorStop(1.0, "rgba(244,248,240,0)");
  ctx.fillStyle = ribGrad;
  ctx.fillRect(W * 0.34, H * 0.28, W * 0.32, H * 0.72);

  // Longitudinal fibrous celery/cabbage stalk striations + branching upper leaf veins
  for (let i = -14; i <= 14; i++) {
    const x0 = W * 0.5 + i * 24;
    const x1 = W * 0.5 + i * 38;
    const isCenter = Math.abs(i) <= 3;

    ctx.strokeStyle = isCenter ? "rgba(255,255,250,0.34)" : "rgba(210, 240, 215, 0.22)";
    ctx.lineWidth = isCenter ? 8 : 4;
    htx.strokeStyle = isCenter ? "#d8d8d8" : "#aeaeae";
    htx.lineWidth = isCenter ? 10 : 5;
    for (const target of [ctx, htx]) {
      target.beginPath();
      target.moveTo(x0, H);
      target.quadraticCurveTo(x0 + i * 6, H * 0.52, x1, 40);
      target.stroke();
    }
  }

  // Delicate dendritic leaf veins branching outward on the emerald upper blade
  for (let row = 0; row < 12; row++) {
    const yStart = H * 0.58 - row * 46;
    for (const side of [-1, 1]) {
      ctx.strokeStyle = "rgba(186, 240, 196, 0.28)";
      ctx.lineWidth = 3.5;
      htx.strokeStyle = "#cccccc";
      htx.lineWidth = 5;
      for (const target of [ctx, htx]) {
        target.beginPath();
        target.moveTo(W * 0.5, yStart);
        target.bezierCurveTo(
          W * 0.5 + side * 110,
          yStart - 22,
          W * 0.5 + side * 260,
          yStart - 64,
          W * 0.5 + side * 470,
          yStart - 120
        );
        target.stroke();
      }
    }
  }

  // Subtle carved emerald creases near ruffled leaf tip
  for (let x = 0; x < W; x += 28) {
    ctx.strokeStyle = "rgba(8, 52, 24, 0.22)";
    ctx.lineWidth = 4;
    htx.strokeStyle = "#484848";
    htx.lineWidth = 6;
    for (const target of [ctx, htx]) {
      target.beginPath();
      target.moveTo(x, 0);
      target.quadraticCurveTo(x + 12, 120, x - 6, 240);
      target.stroke();
    }
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 2.6), 1, 1, anisotropy, false),
    roughnessMap: finalizeTex(cRough, 1, 1, anisotropy, false),
  };
}

// 2a. 1024x1024 Meat-Shaped Stone (东坡肉石) Top Braised Pork Rind PBR (酱红卤猪皮 + 真实凹凸毛孔)
export function makeDongpoRindPbr(anisotropy: number): TreasurePbrSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  const cRough = document.createElement("canvas");
  cCol.width = cHeight.width = cRough.width = W;
  cCol.height = cHeight.height = cRough.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;
  const rtx = cRough.getContext("2d")!;

  // Rich glossy soy-caramel braised pork rind base
  const g = ctx.createRadialGradient(W * 0.48, H * 0.46, 40, W * 0.5, H * 0.5, W * 0.65);
  g.addColorStop(0.0, "#7c3012");
  g.addColorStop(0.55, "#60220b");
  g.addColorStop(1.0, "#431507");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);

  htx.fillStyle = "#b0b0b0";
  htx.fillRect(0, 0, W, H);
  // Glossy soy-glazed pork skin roughness (~0.20 - 0.36)
  rtx.fillStyle = "#484848";
  rtx.fillRect(0, 0, W, H);

  // Subtle caramel mottling & braised gelatin sheen variation
  for (let i = 0; i < 160; i++) {
    const px = hash2(i, 2.2) * W;
    const py = hash2(i, 9.1) * H;
    const rad = 28 + hash2(i, 15.3) * 85;
    const mg = ctx.createRadialGradient(px, py, 2, px, py, rad);
    mg.addColorStop(0, i % 2 === 0 ? "rgba(155, 68, 24, 0.22)" : "rgba(42, 12, 4, 0.24)");
    mg.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = mg;
    ctx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }

  // Natural agate pitted pork-skin pores (真实细密猪皮毛孔与微凹纹理!)
  const grid = 26;
  for (let gy = 14; gy < H - 14; gy += grid) {
    for (let gx = 14; gx < W - 14; gx += grid) {
      const ox = gx + (hash2(gx, gy) - 0.5) * 14;
      const oy = gy + (hash2(gy, gx + 17) - 0.5) * 14;
      const r = 2.8 + hash2(gx * 3, gy * 5) * 3.8;

      // Slight raised rim around each pore
      htx.fillStyle = "#dedede";
      htx.beginPath();
      htx.arc(ox, oy, r * 1.45, 0, Math.PI * 2);
      htx.fill();

      // Deep dark dimpled pore center
      ctx.fillStyle = "rgba(32, 9, 3, 0.78)";
      ctx.beginPath();
      ctx.arc(ox, oy, r, 0, Math.PI * 2);
      ctx.fill();

      htx.fillStyle = "#141414";
      htx.beginPath();
      htx.arc(ox, oy, r * 0.9, 0, Math.PI * 2);
      htx.fill();

      rtx.fillStyle = "#a8a8a8";
      rtx.beginPath();
      rtx.arc(ox, oy, r * 1.1, 0, Math.PI * 2);
      rtx.fill();
    }
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 3.6), 1, 1, anisotropy, false),
    roughnessMap: finalizeTex(cRough, 1, 1, anisotropy, false),
  };
}

// 2b. 1024x1024 Meat-Shaped Stone (东坡肉石) Side 5-Layer Fat & Lean Agate Strata PBR (肥瘦相间五花层理)
export function makeDongpoStrataPbr(anisotropy: number): TreasurePbrSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  const cRough = document.createElement("canvas");
  cCol.width = cHeight.width = cRough.width = W;
  cCol.height = cHeight.height = cRough.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;
  const rtx = cRough.getContext("2d")!;

  const imgCol = ctx.createImageData(W, H);
  const imgH = htx.createImageData(W, H);
  const imgR = rtx.createImageData(W, H);
  const dc = imgCol.data;
  const dh = imgH.data;
  const dr = imgR.data;

  // Color stops along warped vertical coordinate t (0 = top pork skin, 1 = bottom stone base)
  // Authentic Taipei Palace Museum Meat-Shaped Stone stratigraphy:
  // 0.00 - 0.14: Braised soy-caramel rind
  // 0.14 - 0.36: Thick creamy-ivory translucent fat layer
  // 0.36 - 0.50: Tender soy-braised reddish-brown lean meat layer
  // 0.50 - 0.65: Second pearly fat layer
  // 0.65 - 0.87: Deep juicy braised lean meat layer
  // 0.87 - 1.00: Natural raw jasper-agate stone crust base
  const stops: Array<[number, number, number, number, number]> = [
    // [t, R, G, B, rough(0..255)]
    [0.0, 92, 33, 12, 62],
    [0.11, 118, 46, 17, 70],
    [0.15, 224, 194, 148, 86],
    [0.24, 244, 232, 206, 76],
    [0.34, 234, 212, 176, 84],
    [0.39, 146, 60, 28, 102],
    [0.45, 118, 44, 20, 112],
    [0.51, 226, 202, 166, 86],
    [0.59, 240, 224, 194, 82],
    [0.65, 152, 66, 32, 108],
    [0.75, 116, 46, 22, 124],
    [0.86, 98, 44, 26, 148],
    [0.92, 122, 104, 86, 185],
    [1.0, 96, 82, 68, 205],
  ];

  const evalStop = (t: number): [number, number, number, number] => {
    const tc = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      const a = stops[i];
      const b = stops[i + 1];
      if (tc >= a[0] && tc <= b[0]) {
        const f = (tc - a[0]) / Math.max(1e-5, b[0] - a[0]);
        const s = f * f * (3 - 2 * f);
        return [
          a[1] + (b[1] - a[1]) * s,
          a[2] + (b[2] - a[2]) * s,
          a[3] + (b[3] - a[3]) * s,
          a[4] + (b[4] - a[4]) * s,
        ];
      }
    }
    const last = stops[stops.length - 1];
    return [last[1], last[2], last[3], last[4]];
  };

  for (let y = 0; y < H; y++) {
    const v = y / (H - 1);
    for (let x = 0; x < W; x++) {
      const u = x / W;
      // Seamless periodic wavy geological banding wrapping around u ∈ [0, 1]
      const wave =
        0.024 * Math.sin(u * Math.PI * 2 + 0.5) +
        0.014 * Math.sin(u * Math.PI * 4 - 1.2 + v * 3.0) +
        0.008 * Math.cos(u * Math.PI * 6 + v * 6.5);
      const t = v + wave;

      let [r, g, b, rough] = evalStop(t);

      // Fine fibrous lean-meat grain & delicate chalcedony micro-striations
      const microBand = Math.sin(t * 140 + Math.sin(u * Math.PI * 8) * 1.4) * 7;
      const grain = (hash2(x * 0.6, y * 0.6) - 0.5) * 14;
      r = Math.max(0, Math.min(255, r + microBand + grain));
      g = Math.max(0, Math.min(255, g + microBand * 0.7 + grain * 0.8));
      b = Math.max(0, Math.min(255, b + microBand * 0.5 + grain * 0.6));

      // Height relief: fat layers slightly proud/smooth, lean fibers slightly recessed/textured
      const hVal = Math.max(0, Math.min(255, Math.round(128 + microBand * 3.2 + grain * 1.8)));

      const idx = (y * W + x) * 4;
      dc[idx] = Math.round(r);
      dc[idx + 1] = Math.round(g);
      dc[idx + 2] = Math.round(b);
      dc[idx + 3] = 255;

      dh[idx] = dh[idx + 1] = dh[idx + 2] = hVal;
      dh[idx + 3] = 255;

      const rv = Math.max(30, Math.min(245, Math.round(rough + grain)));
      dr[idx] = dr[idx + 1] = dr[idx + 2] = rv;
      dr[idx + 3] = 255;
    }
  }

  ctx.putImageData(imgCol, 0, 0);
  htx.putImageData(imgH, 0, 0);
  rtx.putImageData(imgR, 0, 0);

  // Add subtle pork-skin pores along the top rind wrap (y = 0..120)
  for (let i = 0; i < 320; i++) {
    const px = hash2(i, 4.1) * W;
    const py = hash2(i, 9.7) * 112;
    const pr = 2.2 + hash2(i, 17.3) * 3.0;
    ctx.fillStyle = "rgba(32, 10, 4, 0.72)";
    ctx.beginPath();
    ctx.arc(px, py, pr, 0, Math.PI * 2);
    ctx.fill();
    htx.fillStyle = "#181818";
    htx.beginPath();
    htx.arc(px, py, pr, 0, Math.PI * 2);
    htx.fill();
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 2.8), 1, 1, anisotropy, false),
    roughnessMap: finalizeTex(cRough, 1, 1, anisotropy, false),
  };
}

// 3. 1024x1024 Ming Yongle Imperial Blue-and-White Porcelain Meiping Vase (明青花缠枝莲纹梅瓶 · 苏麻离青)
export function makeBlueWhitePorcelainPbr(anisotropy: number): TreasurePbrSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  cCol.width = cHeight.width = W;
  cCol.height = cHeight.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;

  // Warm Ming "Sweet-White" (甜白釉) porcelain base
  ctx.fillStyle = "#f1f0e8";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#808080";
  htx.fillRect(0, 0, W, H);

  // Subtle horizontal potter's wheel throwing rings in height map
  for (let y = 0; y < H; y += 6) {
    const v = 124 + Math.round(Math.sin(y * 0.25) * 8);
    htx.fillStyle = `rgb(${v},${v},${v})`;
    htx.fillRect(0, y, W, 3);
  }

  const cobalt = "#15367a";
  const cobaltSoft = "#2b54a3";
  const ironSpot = "#091738";

  // Horizontal double cobalt framing fillets (青花双弦纹)
  const drawBandLines = (y: number) => {
    ctx.fillStyle = cobalt;
    ctx.fillRect(0, y, W, 7);
    ctx.fillRect(0, y + 13, W, 4);
  };
  drawBandLines(68);
  drawBandLines(256);
  drawBandLines(736);
  drawBandLines(916);

  // Upper Shoulder: Ruyi Cloud-Collar Lappets (肩部如意云肩纹)
  const lappets = 8;
  const lw = W / lappets;
  for (let i = 0; i < lappets; i++) {
    const cx = i * lw + lw * 0.5;
    ctx.fillStyle = cobalt;
    ctx.beginPath();
    ctx.moveTo(i * lw + 4, 92);
    ctx.quadraticCurveTo(i * lw + 6, 232, cx, 244);
    ctx.quadraticCurveTo((i + 1) * lw - 6, 232, (i + 1) * lw - 4, 92);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#f1f0e8";
    ctx.beginPath();
    ctx.moveTo(i * lw + 18, 102);
    ctx.quadraticCurveTo(i * lw + 20, 212, cx, 224);
    ctx.quadraticCurveTo((i + 1) * lw - 20, 212, (i + 1) * lw - 18, 102);
    ctx.closePath();
    ctx.fill();

    // Small cobalt lotus bud inside each Ruyi lappet
    ctx.fillStyle = cobaltSoft;
    ctx.beginPath();
    ctx.arc(cx, 162, 22, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f1f0e8";
    ctx.beginPath();
    ctx.arc(cx, 162, 9, 0, Math.PI * 2);
    ctx.fill();
  }

  // Main Belly: Imperial Scrolling Lotus Vines (腹部缠枝莲花纹)
  const flowers = 4;
  const fw = W / flowers;
  // Continuous undulating cobalt vine stem
  ctx.strokeStyle = cobalt;
  ctx.lineWidth = 9;
  ctx.beginPath();
  for (let x = 0; x <= W; x += 8) {
    const y = 496 + Math.sin((x / W) * Math.PI * 8) * 118;
    if (x === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  for (let i = 0; i < flowers; i++) {
    const cx = i * fw + fw * 0.5;
    const cy = 496 + (i % 2 === 0 ? -56 : 56);

    // Scrolling cobalt leaves flanking each lotus
    for (const s of [-1, 1]) {
      ctx.fillStyle = cobalt;
      ctx.beginPath();
      ctx.ellipse(cx + s * 86, cy + s * 42, 36, 15, s * 0.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = cobaltSoft;
      ctx.beginPath();
      ctx.ellipse(cx + s * 68, cy - s * 68, 28, 12, -s * 0.6, 0, Math.PI * 2);
      ctx.fill();
    }

    // 10-Petal Blossoming Ming Lotus Flower (明代缠枝莲大花头)
    for (let p = 0; p < 10; p++) {
      const a = (p / 10) * Math.PI * 2;
      ctx.save();
      ctx.translate(cx + Math.cos(a) * 48, cy + Math.sin(a) * 48);
      ctx.rotate(a);
      ctx.fillStyle = p % 2 === 0 ? cobalt : cobaltSoft;
      ctx.beginPath();
      ctx.ellipse(0, 0, 32, 16, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#f1f0e8";
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.restore();
    }
    ctx.fillStyle = "#f1f0e8";
    ctx.beginPath();
    ctx.arc(cx, cy, 24, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = cobalt;
    ctx.lineWidth = 6;
    ctx.stroke();
    ctx.fillStyle = cobalt;
    ctx.beginPath();
    ctx.arc(cx, cy, 10, 0, Math.PI * 2);
    ctx.fill();

    // Authentic Ming Sumali-Qing cobalt iron-rust spots (铁锈斑)
    for (let k = 0; k < 22; k++) {
      const a = hash2(i * 19 + k, 3.1) * Math.PI * 2;
      const rad = 14 + hash2(k, i * 11 + 5.7) * 58;
      ctx.fillStyle = ironSpot;
      ctx.beginPath();
      ctx.arc(cx + Math.cos(a) * rad, cy + Math.sin(a) * rad, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Lower Belly: Upright Lotus Petal Band (胫部仰莲瓣纹)
  const petals = 16;
  const pw = W / petals;
  for (let i = 0; i < petals; i++) {
    const px = i * pw;
    ctx.strokeStyle = cobalt;
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.moveTo(px + 6, 910);
    ctx.lineTo(px + 6, 792);
    ctx.quadraticCurveTo(px + pw * 0.5, 748, px + pw - 6, 792);
    ctx.lineTo(px + pw - 6, 910);
    ctx.stroke();

    ctx.fillStyle = cobaltSoft;
    ctx.beginPath();
    ctx.ellipse(px + pw * 0.5, 845, 11, 32, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  // Unglazed warm porcelain foot ring at very bottom (露胎细白足底)
  ctx.fillStyle = "#dfd6c4";
  ctx.fillRect(0, 958, W, 66);

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 1.0), 1, 1, anisotropy, false),
  };
}

// 4a. 1024x1024 Western Zhou Mao Gong Ding Bronze Exterior PBR (毛公鼎 · 重环纹 + 弦纹 + 铜绿古包浆)
export function makeBronzeDingPbr(anisotropy: number): TreasurePbrSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  const cRough = document.createElement("canvas");
  cCol.width = cHeight.width = cRough.width = W;
  cCol.height = cHeight.height = cRough.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;
  const rtx = cRough.getContext("2d")!;

  // Deep oxidized Western Zhou antique bronze base
  ctx.fillStyle = "#3f3f33";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#787878";
  htx.fillRect(0, 0, W, H);
  rtx.fillStyle = "#b8b8b8";
  rtx.fillRect(0, 0, W, H);

  // Authentic malachite-turquoise verdigris patina & antique oxidation clouds (千年青铜包浆与铜绿)
  for (let i = 0; i < 240; i++) {
    const px = hash2(i, 2.7) * W;
    const py = hash2(i, 8.3) * H;
    const rad = 22 + hash2(i, 14.9) * 86;
    const g = ctx.createRadialGradient(px, py, 2, px, py, rad);
    const kind = i % 3;
    if (kind === 0) g.addColorStop(0, "rgba(62, 118, 96, 0.28)"); // verdigris green
    else if (kind === 1) g.addColorStop(0, "rgba(116, 94, 58, 0.22)"); // warm aged bronze
    else g.addColorStop(0, "rgba(28, 30, 24, 0.3)"); // deep dark patina
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }

  // Mao Gong Ding's signature upper-belly decorative band: Twin Bowstring Ridges (弦纹) + Double-Ring Scale Motif (重环纹)
  const bandTop = 180;
  const bandBot = 365;
  ctx.fillStyle = "rgba(48, 96, 78, 0.36)";
  ctx.fillRect(0, bandTop, W, bandBot - bandTop);
  htx.fillStyle = "#484848";
  htx.fillRect(0, bandTop, W, bandBot - bandTop);
  rtx.fillStyle = "#e4e4e4";
  rtx.fillRect(0, bandTop, W, bandBot - bandTop);

  // Raised horizontal bowstring fillets
  for (const ry of [bandTop, bandBot, bandBot + 36]) {
    ctx.fillStyle = "#6c6244";
    ctx.fillRect(0, ry - 7, W, 14);
    htx.fillStyle = "#f2f2f2";
    htx.fillRect(0, ry - 7, W, 14);
    rtx.fillStyle = "#888888";
    rtx.fillRect(0, ry - 7, W, 14);
  }

  // Repeating Western Zhou Interlocking Scale-Rings (重环纹浮雕)
  const units = 12;
  const uw = W / units;
  for (let i = 0; i < units; i++) {
    const cx = i * uw + uw * 0.5;
    const cy = (bandTop + bandBot) * 0.5;
    for (const [c, col, lw] of [
      [ctx, "#786c4a", 11] as const,
      [htx, "#ffffff", 12] as const,
      [rtx, "#7c7c7c", 12] as const,
    ]) {
      c.strokeStyle = col;
      c.lineWidth = lw;
      c.beginPath();
      c.ellipse(cx, cy, uw * 0.38, 62, 0, 0, Math.PI * 2);
      c.stroke();
      c.beginPath();
      c.ellipse(cx, cy, uw * 0.2, 34, 0, 0, Math.PI * 2);
      c.stroke();
    }
    // Central raised bronze boss
    ctx.fillStyle = "#867852";
    ctx.beginPath();
    ctx.arc(cx, cy, 11, 0, Math.PI * 2);
    ctx.fill();
    htx.fillStyle = "#ffffff";
    htx.beginPath();
    htx.arc(cx, cy, 11, 0, Math.PI * 2);
    htx.fill();
  }

  // Fine cast-bronze sand-mold pitting across surface
  for (let i = 0; i < 8500; i++) {
    const gx = Math.floor(hash2(i, 5.5) * W);
    const gy = Math.floor(hash2(i, 19.1) * H);
    const sz = 1 + (i % 3);
    ctx.fillStyle = i % 3 === 0 ? "rgba(74, 134, 108, 0.14)" : "rgba(22, 24, 18, 0.14)";
    ctx.fillRect(gx, gy, sz, sz);
    htx.fillStyle = i % 2 === 0 ? "rgba(175,175,175,0.28)" : "rgba(55,55,55,0.28)";
    htx.fillRect(gx, gy, sz, sz);
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 3.2), 1, 1, anisotropy, false),
    roughnessMap: finalizeTex(cRough, 1, 1, anisotropy, false),
  };
}

// 4b. 1024x1024 Western Zhou Mao Gong Ding Inner Inscription PBR (毛公鼎内壁五百字西周金文铭文)
export function makeBronzeInscriptionPbr(anisotropy: number): TreasurePbrSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  cCol.width = cHeight.width = W;
  cCol.height = cHeight.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;

  ctx.fillStyle = "#36382d";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#989898";
  htx.fillRect(0, 0, W, H);

  // Subtle green-bronze patina inside the bowl
  for (let i = 0; i < 120; i++) {
    const px = hash2(i, 3.1) * W;
    const py = hash2(i, 9.5) * H;
    const rad = 28 + hash2(i, 16.2) * 70;
    const g = ctx.createRadialGradient(px, py, 2, px, py, rad);
    g.addColorStop(0, "rgba(62, 110, 88, 0.2)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }

  // Famous opening excerpts of Mao Gong Ding inscription (王若曰父瘖丕顯文武皇天引厭劂德...) in neat vertical archaic columns
  const excerpt =
    "王若曰父瘖丕顯文武皇天引厭劂德配我有周膺受大命率懷不廷方亡不閈于文武耿光唯天將集厥命亦唯先正襄辟厥辟勞勤大命肆皇天亡斁臨保我有周丕鞏先王配命";
  const glyphs = Array.from(excerpt);

  ctx.font = '600 32px "Noto Serif TC", "Songti TC", "Noto Serif SC", serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  htx.font = ctx.font;
  htx.textAlign = "center";
  htx.textBaseline = "middle";

  const cols = 20;
  const rows = 14;
  let gi = 0;
  for (let col = cols - 1; col >= 0; col--) {
    const x = 44 + col * 49;
    for (let row = 0; row < rows; row++) {
      const y = 165 + row * 48;
      const ch = glyphs[gi % glyphs.length];
      gi++;
      // Recessed gilded-verdigris inscribed bronze strokes
      ctx.fillStyle = "#8a9972";
      ctx.fillText(ch, x, y);
      htx.fillStyle = "#222222";
      htx.fillText(ch, x, y);
    }
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 3.0), 1, 1, anisotropy, false),
  };
}

// 5. 512x512 Carved Dark Rosewood Museum Stand Texture (雕花紫檀木座)
export function makeRosewoodStandPbr(anisotropy: number): TreasurePbrSet {
  const W = 512;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  cCol.width = cHeight.width = W;
  cCol.height = cHeight.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;

  ctx.fillStyle = "#2b100c";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#808080";
  htx.fillRect(0, 0, W, H);

  for (let y = 0; y < H; y += 2) {
    const r = hash2(y, 6.4);
    ctx.fillStyle = r > 0.5 ? `rgba(18, 5, 3, ${0.18 + r * 0.2})` : `rgba(82, 32, 22, ${0.12 + r * 0.14})`;
    ctx.fillRect(0, y, W, 2);
    const hv = Math.round(112 + r * 32);
    htx.fillStyle = `rgb(${hv},${hv},${hv})`;
    htx.fillRect(0, y, W, 2);
  }

  return {
    map: finalizeTex(cCol, 2, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 1.8), 2, 1, anisotropy, false),
  };
}

// 6. 512x512 Imperial Museum Silk-Velvet Showcase Cloth Texture (博物展柜织锦绒布台面)
export function makeMuseumVelvetPbr(anisotropy: number): TreasurePbrSet {
  const W = 512;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  cCol.width = cHeight.width = W;
  cCol.height = cHeight.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;

  ctx.fillStyle = "#2a0e12";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#808080";
  htx.fillRect(0, 0, W, H);

  // Subtle imperial brocade lattice weave
  ctx.strokeStyle = "rgba(186, 138, 52, 0.08)";
  ctx.lineWidth = 2;
  for (let i = -H; i < W + H; i += 32) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + H, H);
    ctx.moveTo(i, 0);
    ctx.lineTo(i - H, H);
    ctx.stroke();
  }

  for (let i = 0; i < 6000; i++) {
    const x = Math.floor(hash2(i, 3.3) * W);
    const y = Math.floor(hash2(i, 11.7) * H);
    ctx.fillStyle = i % 2 === 0 ? "rgba(0,0,0,0.12)" : "rgba(140,42,42,0.08)";
    ctx.fillRect(x, y, 2, 2);
    htx.fillStyle = i % 2 === 0 ? "#969696" : "#6c6c6c";
    htx.fillRect(x, y, 2, 2);
  }

  return {
    map: finalizeTex(cCol, 4, 4, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 1.4), 4, 4, anisotropy, false),
  };
}
