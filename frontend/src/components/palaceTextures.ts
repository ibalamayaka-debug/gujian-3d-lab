import * as THREE from "three";

export interface PbrTextureSet {
  map: THREE.CanvasTexture;
  normalMap?: THREE.CanvasTexture;
  bumpMap?: THREE.CanvasTexture;
  roughnessMap?: THREE.CanvasTexture;
  emissiveMap?: THREE.CanvasTexture;
}

function finalizeTex(
  canvas: HTMLCanvasElement,
  repeatX: number,
  repeatY: number,
  anisotropy: number,
  isColor: boolean
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.anisotropy = anisotropy;
  tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// Convert a grayscale height canvas into a crisp tangent-space RGB Normal Map
function heightToNormalCanvas(heightCanvas: HTMLCanvasElement, strength = 2.8): HTMLCanvasElement {
  const w = heightCanvas.width;
  const h = heightCanvas.height;
  const hCtx = heightCanvas.getContext("2d")!;
  const src = hCtx.getImageData(0, 0, w, h).data;

  const outCanvas = document.createElement("canvas");
  outCanvas.width = w;
  outCanvas.height = h;
  const outCtx = outCanvas.getContext("2d")!;
  const outImg = outCtx.createImageData(w, h);
  const dst = outImg.data;

  const sample = (x: number, y: number): number => {
    const xx = (x + w) % w;
    const yy = (y + h) % h;
    return src[(yy * w + xx) * 4] / 255;
  };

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
      const dz = 1.0;
      const invLen = 1.0 / Math.hypot(dx, dy, dz);

      const idx = (y * w + x) * 4;
      dst[idx] = Math.round((-dx * invLen * 0.5 + 0.5) * 255);
      dst[idx + 1] = Math.round((dy * invLen * 0.5 + 0.5) * 255);
      dst[idx + 2] = Math.round((dz * invLen * 0.5 + 0.5) * 255);
      dst[idx + 3] = 255;
    }
  }
  outCtx.putImageData(outImg, 0, 0);
  return outCanvas;
}

// Deterministic pseudo-random helper for repeatable procedural grain
function hash2(x: number, y: number): number {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
  return n - Math.floor(n);
}

// 1. 1024x1024 Authentic Weathered Imperial Roof Tiles (古建琉璃筒瓦 + 板瓦瓦沟 + 搭接瓦缝 + 积灰哑光粗糙度 + 法线贴图)
export function makeImperialTilePbr(
  palette: "gold" | "azure",
  anisotropy: number,
  repX = 1,
  repY = 1
): PbrTextureSet {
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

  // Rich antique mineral ceramic palette (less neon/plastic, more historical weathered kiln glaze)
  const pal =
    palette === "gold"
      ? {
          panDark: "#6a4107",
          panMid: "#9c6810",
          tubDark: "#825108",
          tubMid: "#c78e16",
          tubCrown: "#e3b23c",
          groove: "#2c1803",
          dust: "rgba(95, 76, 52, 0.24)",
        }
      : {
          panDark: "#10214a",
          panMid: "#1a3573",
          tubDark: "#142a60",
          tubMid: "#224696",
          tubCrown: "#3b66bd",
          groove: "#070f24",
          dust: "rgba(72, 82, 98, 0.24)",
        };

  ctx.fillStyle = pal.panMid;
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#505050";
  htx.fillRect(0, 0, W, H);
  // Roughness: bright white (240) = very matte/dusty, mid-gray (150) = soft aged ceramic satin
  rtx.fillStyle = "#d8d8d8";
  rtx.fillRect(0, 0, W, H);

  // 16 distinct wide pan-tile + tubular-tile columns per 1024px (64px per tile pitch -> ultra crisp ribs!)
  const pitch = 64;
  for (let x = 0; x < W; x += pitch) {
    // Left half (0..28): Concave Pan Tile (板瓦瓦沟)
    const panGrad = ctx.createLinearGradient(x, 0, x + 28, 0);
    panGrad.addColorStop(0.0, pal.groove);
    panGrad.addColorStop(0.22, pal.panDark);
    panGrad.addColorStop(0.5, pal.panMid);
    panGrad.addColorStop(0.82, pal.panDark);
    panGrad.addColorStop(1.0, pal.groove);
    ctx.fillStyle = panGrad;
    ctx.fillRect(x, 0, 28, H);

    const panH = htx.createLinearGradient(x, 0, x + 28, 0);
    panH.addColorStop(0.0, "#181818");
    panH.addColorStop(0.5, "#424242");
    panH.addColorStop(1.0, "#181818");
    htx.fillStyle = panH;
    htx.fillRect(x, 0, 28, H);

    // Pan valleys accumulate dust -> very matte (roughness ~0.88 - 0.96)
    rtx.fillStyle = "#e8e8e8";
    rtx.fillRect(x, 0, 28, H);

    // Right half (28..64): Raised Semicircular Tubular Tile (凸起筒瓦)
    const tx = x + 28;
    const tw = 36;
    const tubGrad = ctx.createLinearGradient(tx, 0, tx + tw, 0);
    tubGrad.addColorStop(0.0, pal.groove);
    tubGrad.addColorStop(0.14, pal.tubDark);
    tubGrad.addColorStop(0.45, pal.tubCrown);
    tubGrad.addColorStop(0.68, pal.tubMid);
    tubGrad.addColorStop(0.88, pal.tubDark);
    tubGrad.addColorStop(1.0, pal.groove);
    ctx.fillStyle = tubGrad;
    ctx.fillRect(tx, 0, tw, H);

    const tubH = htx.createLinearGradient(tx, 0, tx + tw, 0);
    tubH.addColorStop(0.0, "#101010");
    tubH.addColorStop(0.18, "#888888");
    tubH.addColorStop(0.5, "#ffffff");
    tubH.addColorStop(0.82, "#888888");
    tubH.addColorStop(1.0, "#101010");
    htx.fillStyle = tubH;
    htx.fillRect(tx, 0, tw, H);

    // Tubular tile crown has gentle antique ceramic satin (0.58-0.70), edges matte (0.88)
    const tubR = rtx.createLinearGradient(tx, 0, tx + tw, 0);
    tubR.addColorStop(0.0, "#f2f2f2");
    tubR.addColorStop(0.25, "#c4c4c4");
    tubR.addColorStop(0.5, "#9c9c9c");
    tubR.addColorStop(0.75, "#c4c4c4");
    tubR.addColorStop(1.0, "#f2f2f2");
    rtx.fillStyle = tubR;
    rtx.fillRect(tx, 0, tw, H);
  }

  // Overlapping horizontal tile courses (瓦片叠压台阶与暗影缝隙)
  const rowH = 64;
  for (let row = 0; row < H / rowH; row++) {
    const y = row * rowH;

    // Deep dark overlap shadow under each tile lip
    ctx.fillStyle = "rgba(10, 6, 2, 0.62)";
    ctx.fillRect(0, y, W, 7);
    // Subtle sunlit top lip highlight below the overlap shadow
    ctx.fillStyle = "rgba(255, 240, 200, 0.14)";
    ctx.fillRect(0, y + 7, W, 3);
    // Slight ramp shading from top to bottom of each tile piece
    const tileSlope = ctx.createLinearGradient(0, y + 7, 0, y + rowH);
    tileSlope.addColorStop(0, "rgba(0,0,0,0.16)");
    tileSlope.addColorStop(0.3, "rgba(0,0,0,0.0)");
    tileSlope.addColorStop(1, "rgba(255,255,255,0.07)");
    ctx.fillStyle = tileSlope;
    ctx.fillRect(0, y + 7, W, rowH - 7);

    // Strong stepped height drop at each overlap joint so normalMap catches real light
    htx.fillStyle = "#080808";
    htx.fillRect(0, y, W, 7);
    htx.fillStyle = "#d8d8d8";
    htx.fillRect(0, y + 7, W, 4);

    // Overlap seam is matte dust/mortar
    rtx.fillStyle = "#f5f5f5";
    rtx.fillRect(0, y, W, 10);

    // Individual tile kiln firing variation & weathered dust patches
    for (let col = 0; col < W / pitch; col++) {
      const x = col * pitch;
      const rnd = hash2(col * 3.1, row * 7.3);
      const delta = (rnd - 0.5) * 0.24;
      ctx.fillStyle =
        delta > 0 ? `rgba(255,244,210,${delta * 0.45})` : `rgba(25,18,10,${-delta * 0.85})`;
      ctx.fillRect(x, y + 7, pitch, rowH - 7);

      // Occasional weathered dusty/patina tile
      if (rnd > 0.72) {
        ctx.fillStyle = pal.dust;
        ctx.fillRect(x, y + 7, pitch, rowH - 7);
        rtx.fillStyle = "rgba(240,240,240,0.55)";
        rtx.fillRect(x, y + 7, pitch, rowH - 7);
      }
    }
  }

  // Fine ceramic kiln micro-grain & age speckles so surface never looks digitally smooth
  for (let i = 0; i < 6500; i++) {
    const gx = Math.floor(hash2(i, 1.7) * W);
    const gy = Math.floor(hash2(i, 9.3) * H);
    const sz = 1 + (i % 3);
    ctx.fillStyle = i % 2 === 0 ? "rgba(20,14,8,0.09)" : "rgba(245,235,215,0.06)";
    ctx.fillRect(gx, gy, sz, sz);
    rtx.fillStyle = i % 2 === 0 ? "rgba(245,245,245,0.18)" : "rgba(180,180,180,0.12)";
    rtx.fillRect(gx, gy, sz + 1, sz + 1);
  }

  const cNormal = heightToNormalCanvas(cHeight, 3.4);

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    normalMap: finalizeTex(cNormal, repX, repY, anisotropy, false),
    roughnessMap: finalizeTex(cRough, repX, repY, anisotropy, false),
  };
}

// 1b. 1024x1024 Aged Matte Vermilion Timber Pillar Texture (古建大红漆木柱 · 木纹纤维 + 披麻挂灰微肌理 + 岁月陈旧哑光)
export function makeVermilionTimberPbr(anisotropy: number, repX = 2, repY = 2): PbrTextureSet {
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

  // Authentic aged cinnabar-ochre mineral red base (deeper, warmer, not glossy plastic red)
  const baseGrad = ctx.createLinearGradient(0, 0, 0, H);
  baseGrad.addColorStop(0.0, "#7c1d18");
  baseGrad.addColorStop(0.5, "#8c221c");
  baseGrad.addColorStop(0.88, "#7b1c17");
  baseGrad.addColorStop(1.0, "#5e1512"); // subtle base patina near stone plinth
  ctx.fillStyle = baseGrad;
  ctx.fillRect(0, 0, W, H);

  htx.fillStyle = "#808080";
  htx.fillRect(0, 0, W, H);
  // Matte-satin aged lacquer: roughness ~0.76 - 0.90 (never shiny!)
  rtx.fillStyle = "#d2d2d2";
  rtx.fillRect(0, 0, W, H);

  // Subtle vertical wood fiber grain & hand-brushed lacquer strokes
  for (let x = 0; x < W; x += 2) {
    const r = hash2(x, 4.1);
    const alpha = 0.04 + r * 0.08;
    ctx.fillStyle = r > 0.5 ? `rgba(48, 8, 6, ${alpha})` : `rgba(175, 62, 46, ${alpha * 0.7})`;
    ctx.fillRect(x, 0, 2, H);

    const hv = Math.round(114 + r * 28);
    htx.fillStyle = `rgb(${hv},${hv},${hv})`;
    htx.fillRect(x, 0, 2, H);

    const rv = Math.round(196 + r * 44);
    rtx.fillStyle = `rgb(${rv},${rv},${rv})`;
    rtx.fillRect(x, 0, 2, H);
  }

  // Fine vertical timber seasoning hairline cracks & antique lacquer craquelure
  for (let i = 0; i < 42; i++) {
    const cx = Math.floor(hash2(i, 12.7) * W);
    const cy = Math.floor(hash2(i, 23.4) * H);
    const len = 120 + Math.floor(hash2(i, 31.2) * 340);
    ctx.strokeStyle = "rgba(42, 8, 6, 0.32)";
    ctx.lineWidth = 1.5;
    htx.strokeStyle = "#303030";
    htx.lineWidth = 2;
    rtx.strokeStyle = "#f4f4f4";
    rtx.lineWidth = 3;
    for (const target of [ctx, htx, rtx]) {
      target.beginPath();
      target.moveTo(cx, cy);
      target.lineTo(cx + (hash2(i, 55.1) - 0.5) * 8, cy + len);
      target.stroke();
    }
  }

  // Subtle linen-cloth primer weave & chalky dust mottling (披麻挂灰)
  for (let i = 0; i < 5500; i++) {
    const px = Math.floor(hash2(i, 2.3) * W);
    const py = Math.floor(hash2(i, 8.9) * H);
    const w = 2 + (i % 5);
    const h = 2 + ((i * 3) % 7);
    ctx.fillStyle = i % 3 === 0 ? "rgba(38,10,8,0.08)" : "rgba(190,85,68,0.05)";
    ctx.fillRect(px, py, w, h);
    htx.fillStyle = i % 2 === 0 ? "rgba(155,155,155,0.22)" : "rgba(95,95,95,0.22)";
    htx.fillRect(px, py, w, h);
  }

  const cNormal = heightToNormalCanvas(cHeight, 1.8);

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    normalMap: finalizeTex(cNormal, repX, repY, anisotropy, false),
    roughnessMap: finalizeTex(cRough, repX, repY, anisotropy, false),
  };
}

// 1c. 1024x1024 Matte Crimson Palace Plaster & Masonry Wall Texture (故宫红土灰泥哑光宫墙 · 隐约砖缝 + 抹灰肌理 + 雨痕)
export function makePalaceWallPbr(anisotropy: number, repX = 4, repY = 1): PbrTextureSet {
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

  // Chalky imperial iron-oxide red ochre plaster (红土子哑光墙面)
  ctx.fillStyle = "#8a2720";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#808080";
  htx.fillRect(0, 0, W, H);
  // Very matte mineral plaster: roughness ~0.86 - 0.98
  rtx.fillStyle = "#ececec";
  rtx.fillRect(0, 0, W, H);

  // Subtle weathered plaster patches & lime-wash tonal mottling
  for (let i = 0; i < 180; i++) {
    const px = hash2(i, 3.3) * W;
    const py = hash2(i, 6.7) * H;
    const rad = 32 + hash2(i, 11.1) * 90;
    const g = ctx.createRadialGradient(px, py, 4, px, py, rad);
    const dark = i % 2 === 0;
    g.addColorStop(0, dark ? "rgba(68, 16, 12, 0.14)" : "rgba(176, 78, 62, 0.11)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(px - rad, py - rad, rad * 2, rad * 2);

    const hg = htx.createRadialGradient(px, py, 4, px, py, rad);
    hg.addColorStop(0, dark ? "rgba(105,105,105,0.25)" : "rgba(150,150,150,0.25)");
    hg.addColorStop(1, "rgba(128,128,128,0)");
    htx.fillStyle = hg;
    htx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }

  // Very subtle ghosting of underlying imperial brick courses beneath the red plaster
  const brickH = 64;
  const brickW = 160;
  for (let y = 0; y < H; y += brickH) {
    ctx.fillStyle = "rgba(52, 14, 10, 0.11)";
    ctx.fillRect(0, y, W, 3);
    htx.fillStyle = "rgba(85, 85, 85, 0.35)";
    htx.fillRect(0, y, W, 4);
    const off = ((y / brickH) % 2) * (brickW * 0.5);
    for (let x = -brickW; x < W + brickW; x += brickW) {
      ctx.fillStyle = "rgba(52, 14, 10, 0.08)";
      ctx.fillRect(x + off, y, 3, brickH);
      htx.fillStyle = "rgba(90, 90, 90, 0.3)";
      htx.fillRect(x + off, y, 4, brickH);
    }
  }

  // Subtle top eave shadow & bottom damp weathering gradient
  const weatherGrad = ctx.createLinearGradient(0, 0, 0, H);
  weatherGrad.addColorStop(0.0, "rgba(38, 10, 8, 0.24)");
  weatherGrad.addColorStop(0.16, "rgba(0, 0, 0, 0)");
  weatherGrad.addColorStop(0.82, "rgba(0, 0, 0, 0)");
  weatherGrad.addColorStop(1.0, "rgba(42, 22, 18, 0.28)");
  ctx.fillStyle = weatherGrad;
  ctx.fillRect(0, 0, W, H);

  // Fine sand-plaster grain across entire surface
  for (let i = 0; i < 9000; i++) {
    const gx = Math.floor(hash2(i, 5.1) * W);
    const gy = Math.floor(hash2(i, 19.7) * H);
    const sz = 1 + (i % 3);
    ctx.fillStyle = i % 2 === 0 ? "rgba(45,12,10,0.09)" : "rgba(215,130,110,0.06)";
    ctx.fillRect(gx, gy, sz, sz);
    htx.fillStyle = i % 2 === 0 ? "rgba(165,165,165,0.28)" : "rgba(92,92,92,0.28)";
    htx.fillRect(gx, gy, sz, sz);
  }

  const cNormal = heightToNormalCanvas(cHeight, 2.0);

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    normalMap: finalizeTex(cNormal, repX, repY, anisotropy, false),
    roughnessMap: finalizeTex(cRough, repX, repY, anisotropy, false),
  };
}

// 1d. 512x512 Aged Dark Rosewood Timber Texture (老紫檀/楠木哑光木纹)
export function makeDarkWoodPbr(anisotropy: number): PbrTextureSet {
  const W = 512;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  cCol.width = cHeight.width = W;
  cCol.height = cHeight.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;

  ctx.fillStyle = "#3c1713";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#808080";
  htx.fillRect(0, 0, W, H);

  for (let x = 0; x < W; x += 2) {
    const r = hash2(x, 8.2);
    ctx.fillStyle = r > 0.5 ? `rgba(22, 6, 4, ${0.15 + r * 0.18})` : `rgba(92, 42, 30, ${0.1 + r * 0.14})`;
    ctx.fillRect(x, 0, 2, H);
    const hv = Math.round(108 + r * 40);
    htx.fillStyle = `rgb(${hv},${hv},${hv})`;
    htx.fillRect(x, 0, 2, H);
  }

  return {
    map: finalizeTex(cCol, 2, 2, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 1.8), 2, 2, anisotropy, false),
  };
}

// 2. 1024x512 Qing Imperial Hexi Golden Dragon Polychrome Painting (金龙和玺彩画额枋)
export function makeHexiPolychromePbr(anisotropy: number): PbrTextureSet {
  const W = 1024;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cBump = document.createElement("canvas");
  cCol.width = cBump.width = W;
  cCol.height = cBump.height = H;
  const ctx = cCol.getContext("2d")!;
  const btx = cBump.getContext("2d")!;

  // Rich mineral malachite green & lapis blue base (青绿矿物颜料底色)
  ctx.fillStyle = "#0d574f";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#606060";
  btx.fillRect(0, 0, W, H);

  // Top & bottom vermilion-gold trim beams
  ctx.fillStyle = "#7c1a16";
  ctx.fillRect(0, 0, W, 42);
  ctx.fillRect(0, H - 42, W, 42);

  // Central Royal Lapis Blue Cartouche Panel (枋心)
  ctx.fillStyle = "#13326b";
  ctx.fillRect(0, 56, W, H - 112);

  // Gold-leaf framing fillets (沥粉贴金边线)
  const drawGoldLine = (y: number, lw: number) => {
    ctx.fillStyle = "#e6b822";
    ctx.fillRect(0, y, W, lw);
    btx.fillStyle = "#ffffff";
    btx.fillRect(0, y, W, lw);
  };
  drawGoldLine(42, 10);
  drawGoldLine(66, 6);
  drawGoldLine(H - 52, 10);
  drawGoldLine(H - 72, 6);

  // Repeating Imperial Dragon & Auspicious Cloud Medallions (和玺龙纹藻头)
  const segW = 256;
  for (let x = 0; x < W; x += segW) {
    ctx.fillStyle = (x / segW) % 2 === 0 ? "#0f6156" : "#163876";
    ctx.fillRect(x + 14, 78, segW - 28, H - 156);

    ctx.strokeStyle = "#ecc538";
    ctx.lineWidth = 7;
    ctx.strokeRect(x + 18, 84, segW - 36, H - 168);
    btx.strokeStyle = "#ffffff";
    btx.lineWidth = 7;
    btx.strokeRect(x + 18, 84, segW - 36, H - 168);

    const cx = x + segW * 0.5;
    const cy = H * 0.5;
    ctx.strokeStyle = "#e8bd2e";
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.arc(cx, cy, 74, 0.25, Math.PI * 1.85);
    ctx.stroke();

    ctx.strokeStyle = "#f7dc7a";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(cx - 56, cy - 22, 26, 0, Math.PI * 1.6);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx + 56, cy + 22, 26, Math.PI, Math.PI * 2.6);
    ctx.stroke();

    const pg = ctx.createRadialGradient(cx, cy, 4, cx, cy, 24);
    pg.addColorStop(0, "#fef3c7");
    pg.addColorStop(0.5, "#d97706");
    pg.addColorStop(1, "#991b1b");
    ctx.fillStyle = pg;
    ctx.beginPath();
    ctx.arc(cx, cy, 22, 0, Math.PI * 2);
    ctx.fill();

    btx.strokeStyle = "#f0f0f0";
    btx.lineWidth = 10;
    btx.beginPath();
    btx.arc(cx, cy, 74, 0, Math.PI * 2);
    btx.stroke();
  }

  return {
    map: finalizeTex(cCol, 4, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cBump, 2.0), 4, 1, anisotropy, false),
  };
}

// 3. 1024x1024 Carved Three-Intersection Hexagonal Lattice Doors (三交六椀菱花隔扇门 + 室内暖光自发光贴图)
export function makeLatticeDoorPbr(anisotropy: number, repX = 6): PbrTextureSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cBump = document.createElement("canvas");
  const cEmis = document.createElement("canvas");
  cCol.width = cBump.width = cEmis.width = W;
  cCol.height = cBump.height = cEmis.height = H;
  const ctx = cCol.getContext("2d")!;
  const btx = cBump.getContext("2d")!;
  const etx = cEmis.getContext("2d")!;

  ctx.fillStyle = "#6c1512";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#a0a0a0";
  btx.fillRect(0, 0, W, H);
  etx.fillStyle = "#000000";
  etx.fillRect(0, 0, W, H);

  for (let leaf = 0; leaf < 2; leaf++) {
    const ox = leaf * 512;
    ctx.fillStyle = "#821a16";
    ctx.fillRect(ox + 12, 12, 488, 1000);
    ctx.strokeStyle = "#4d0e0c";
    ctx.lineWidth = 10;
    ctx.strokeRect(ox + 12, 12, 488, 1000);

    const wx = ox + 46;
    const wy = 46;
    const ww = 420;
    const wh = 610;
    const paperGrad = ctx.createLinearGradient(wx, wy, wx, wy + wh);
    paperGrad.addColorStop(0, "#ebd094");
    paperGrad.addColorStop(0.5, "#ddb262");
    paperGrad.addColorStop(1, "#be8938");
    ctx.fillStyle = paperGrad;
    ctx.fillRect(wx, wy, ww, wh);

    const emGrad = etx.createRadialGradient(wx + ww / 2, wy + wh * 0.55, 20, wx + ww / 2, wy + wh * 0.55, 320);
    emGrad.addColorStop(0, "#ffb84d");
    emGrad.addColorStop(0.65, "#c26214");
    emGrad.addColorStop(1, "#521f04");
    etx.fillStyle = emGrad;
    etx.fillRect(wx, wy, ww, wh);

    btx.fillStyle = "#303030";
    btx.fillRect(wx, wy, ww, wh);

    ctx.save();
    ctx.beginPath();
    ctx.rect(wx, wy, ww, wh);
    ctx.clip();
    etx.save();
    etx.beginPath();
    etx.rect(wx, wy, ww, wh);
    etx.clip();

    const step = 42;
    ctx.strokeStyle = "#7a1814";
    ctx.lineWidth = 6;
    btx.strokeStyle = "#f2f2f2";
    btx.lineWidth = 6;
    etx.strokeStyle = "#000000";
    etx.lineWidth = 7;

    for (let x = wx - wh; x < wx + ww + wh; x += step) {
      for (const targetCtx of [ctx, btx, etx]) {
        targetCtx.beginPath();
        targetCtx.moveTo(x, wy);
        targetCtx.lineTo(x + wh * 0.58, wy + wh);
        targetCtx.moveTo(x, wy);
        targetCtx.lineTo(x - wh * 0.58, wy + wh);
        targetCtx.stroke();
      }
    }
    for (let y = wy; y <= wy + wh; y += step * 0.86) {
      for (const targetCtx of [ctx, btx, etx]) {
        targetCtx.beginPath();
        targetCtx.moveTo(wx, y);
        targetCtx.lineTo(wx + ww, y);
        targetCtx.stroke();
      }
    }
    ctx.fillStyle = "#e6b822";
    for (let y = wy + 18; y < wy + wh; y += step * 0.86) {
      for (let x = wx + 20; x < wx + ww; x += step) {
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
    etx.restore();

    ctx.fillStyle = "#781713";
    ctx.fillRect(wx, 686, ww, 286);
    ctx.strokeStyle = "#d9a31c";
    ctx.lineWidth = 8;
    ctx.strokeRect(wx + 14, 700, ww - 28, 258);
    ctx.strokeStyle = "#f2cf58";
    ctx.lineWidth = 3;
    ctx.strokeRect(wx + 28, 714, ww - 56, 230);

    const rx = ox + (leaf === 0 ? 430 : 82);
    ctx.fillStyle = "#e8be2c";
    ctx.beginPath();
    ctx.arc(rx, 748, 20, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#78350f";
    ctx.lineWidth = 4;
    ctx.stroke();

    btx.strokeStyle = "#ffffff";
    btx.lineWidth = 10;
    btx.strokeRect(wx + 14, 700, ww - 28, 258);
  }

  return {
    map: finalizeTex(cCol, repX, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cBump, 2.2), repX, 1, anisotropy, false),
    emissiveMap: finalizeTex(cEmis, repX, 1, anisotropy, true),
  };
}

// 4. 1024x1024 Carved Weathered White Marble (汉白玉哑光石纹 + 雕刻石缝)
export function makeCarvedMarblePbr(anisotropy: number, repX = 6, repY = 3): PbrTextureSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cBump = document.createElement("canvas");
  cCol.width = cBump.width = W;
  cCol.height = cBump.height = H;
  const ctx = cCol.getContext("2d")!;
  const btx = cBump.getContext("2d")!;

  ctx.fillStyle = "#e6e2d8";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#888888";
  btx.fillRect(0, 0, W, H);

  for (let i = 0; i < 420; i++) {
    ctx.strokeStyle = i % 3 === 0 ? "rgba(164,158,148,0.22)" : "rgba(255,252,245,0.28)";
    ctx.lineWidth = 1.5 + (i % 3);
    const x0 = (i * 197) % W;
    const y0 = (i * 313) % H;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.bezierCurveTo(x0 + 60, y0 + 30, x0 + 120, y0 - 40, x0 + 190, y0 + 45);
    ctx.stroke();
  }

  // Fine weathered stone grain
  for (let i = 0; i < 4500; i++) {
    const gx = Math.floor(hash2(i, 4.7) * W);
    const gy = Math.floor(hash2(i, 13.1) * H);
    ctx.fillStyle = i % 2 === 0 ? "rgba(110,104,95,0.08)" : "rgba(255,255,255,0.08)";
    ctx.fillRect(gx, gy, 2, 2);
  }

  for (let y = 0; y < H; y += 128) {
    ctx.fillStyle = "rgba(112,106,96,0.36)";
    ctx.fillRect(0, y, W, 3);
    btx.fillStyle = "#222222";
    btx.fillRect(0, y, W, 4);
    const shift = ((y / 128) % 2) * 128;
    for (let x = shift; x < W; x += 256) {
      ctx.fillStyle = "rgba(112,106,96,0.26)";
      ctx.fillRect(x, y, 3, 128);
      btx.fillStyle = "#323232";
      btx.fillRect(x, y, 4, 128);
    }
  }

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cBump, 2.2), repX, repY, anisotropy, false),
  };
}

// 5. 1024x1024 Imperial Carved Dragon Carpet Marble Ramp (暖赭古石九龙戏珠丹陛御路 · 上色浮雕 + 粗凿质感)
export function makeDragonRampPbr(anisotropy: number): PbrTextureSet {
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

  // Warm aged imperial ochre-sandstone base instead of washed-out white
  ctx.fillStyle = "#c9b38c";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#5c5c5c";
  htx.fillRect(0, 0, W, H);
  rtx.fillStyle = "#ebebeb";
  rtx.fillRect(0, 0, W, H);

  // Subtle weathered stone mottling
  for (let i = 0; i < 6500; i++) {
    const gx = Math.floor(hash2(i, 2.9) * W);
    const gy = Math.floor(hash2(i, 14.3) * H);
    const sz = 1 + (i % 3);
    ctx.fillStyle = i % 2 === 0 ? "rgba(92, 68, 42, 0.14)" : "rgba(244, 232, 204, 0.1)";
    ctx.fillRect(gx, gy, sz, sz);
    htx.fillStyle = i % 2 === 0 ? "rgba(155,155,155,0.22)" : "rgba(65,65,65,0.22)";
    htx.fillRect(gx, gy, sz, sz);
  }

  // Deep antique ochre-crimson recessed outer frame + carved scroll border (卷草边饰)
  ctx.strokeStyle = "#7a3b22";
  ctx.lineWidth = 42;
  ctx.strokeRect(30, 30, W - 60, H - 60);
  ctx.strokeStyle = "#d8b468";
  ctx.lineWidth = 14;
  ctx.strokeRect(30, 30, W - 60, H - 60);
  htx.strokeStyle = "#ffffff";
  htx.lineWidth = 28;
  htx.strokeRect(30, 30, W - 60, H - 60);

  // Carved sea waves at bottom (海水江崖) with shadowed crevices
  for (let row = 0; row < 4; row++) {
    const y = H - 84 - row * 50;
    for (let x = 76; x < W - 76; x += 72) {
      ctx.strokeStyle = "#6e5134";
      ctx.lineWidth = 14;
      ctx.beginPath();
      ctx.arc(x, y, 34, Math.PI, 0);
      ctx.stroke();

      ctx.strokeStyle = "#dec698";
      ctx.lineWidth = 7;
      ctx.beginPath();
      ctx.arc(x, y, 34, Math.PI, 0);
      ctx.stroke();

      htx.strokeStyle = "#f0f0f0";
      htx.lineWidth = 12;
      htx.beginPath();
      htx.arc(x, y, 34, Math.PI, 0);
      htx.stroke();
    }
  }

  // Central Coiling Carved Clouds & Imperial Dragons (云龙浮雕 + 赭金勾色)
  for (let i = 0; i < 3; i++) {
    const cy = 220 + i * 235;
    // Deep shadow recess behind carved dragon
    ctx.strokeStyle = "#6c4828";
    ctx.lineWidth = 30;
    ctx.beginPath();
    ctx.moveTo(180, cy + 44);
    ctx.bezierCurveTo(320, cy - 106, 700, cy + 114, 844, cy - 36);
    ctx.stroke();

    // Raised antique gold-ochre dragon body
    ctx.strokeStyle = "#e2c382";
    ctx.lineWidth = 18;
    ctx.beginPath();
    ctx.moveTo(180, cy + 40);
    ctx.bezierCurveTo(320, cy - 110, 700, cy + 110, 844, cy - 40);
    ctx.stroke();

    htx.strokeStyle = "#ffffff";
    htx.lineWidth = 24;
    htx.beginPath();
    htx.moveTo(180, cy + 40);
    htx.bezierCurveTo(320, cy - 110, 700, cy + 110, 844, cy - 40);
    htx.stroke();

    // Flaming pearl in antique cinnabar-gold
    ctx.fillStyle = "#9c3b22";
    ctx.beginPath();
    ctx.arc(W / 2, cy, 40, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#e6be6a";
    ctx.beginPath();
    ctx.arc(W / 2, cy, 28, 0, Math.PI * 2);
    ctx.fill();
    htx.fillStyle = "#ffffff";
    htx.beginPath();
    htx.arc(W / 2, cy, 36, 0, Math.PI * 2);
    htx.fill();
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 3.4), 1, 1, anisotropy, false),
    roughnessMap: finalizeTex(cRough, 1, 1, anisotropy, false),
  };
}

// 5b. 1024x512 Colored Imperial Staircase Stone & Carved Riser PBR (宫廷上色石阶 · 暖赭青砖踏步 + 朱赭纹饰立面)
export function makeImperialStairPbr(anisotropy: number, repX = 4, repY = 1): PbrTextureSet {
  const W = 1024;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  const cRough = document.createElement("canvas");
  cCol.width = cHeight.width = cRough.width = W;
  cCol.height = cHeight.height = cRough.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;
  const rtx = cRough.getContext("2d")!;

  // Warm aged ochre-terracotta stone base (distinct warm imperial color vs white terrace)
  ctx.fillStyle = "#b88e62";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#808080";
  htx.fillRect(0, 0, W, H);
  rtx.fillStyle = "#f0f0f0";
  rtx.fillRect(0, 0, W, H);

  // Stone slab blocks with subtle warm terracotta / sandstone variation
  const blockW = 256;
  for (let x = 0; x < W; x += blockW) {
    const shade = (hash2(x, 3.7) - 0.5) * 26;
    ctx.fillStyle = `rgb(${Math.round(182 + shade)}, ${Math.round(138 + shade * 0.8)}, ${Math.round(96 + shade * 0.6)})`;
    ctx.fillRect(x + 3, 4, blockW - 6, H - 8);

    // Chiseled mortar joints
    ctx.fillStyle = "rgba(74, 44, 24, 0.55)";
    ctx.fillRect(x, 0, 5, H);
    htx.fillStyle = "#242424";
    htx.fillRect(x, 0, 6, H);
  }

  // Imperial crimson-ochre decorative trim band near stair lip (朱赭踏步边饰)
  ctx.fillStyle = "#8a2d22";
  ctx.fillRect(0, 18, W, 38);
  ctx.fillStyle = "#d4a858";
  ctx.fillRect(0, 14, W, 6);
  ctx.fillRect(0, 56, W, 6);
  htx.fillStyle = "#c8c8c8";
  htx.fillRect(0, 14, W, 48);

  // Subtle carved fret ticks along the band
  ctx.strokeStyle = "#e0be78";
  ctx.lineWidth = 3;
  for (let x = 16; x < W; x += 48) {
    ctx.strokeRect(x, 24, 30, 26);
    htx.strokeStyle = "#f4f4f4";
    htx.lineWidth = 3;
    htx.strokeRect(x, 24, 30, 26);
  }

  // Heavy rough chiseled stone pores & foot-traffic patina
  for (let i = 0; i < 6000; i++) {
    const gx = Math.floor(hash2(i, 6.1) * W);
    const gy = Math.floor(hash2(i, 15.7) * H);
    const sz = 1 + (i % 3);
    ctx.fillStyle = i % 2 === 0 ? "rgba(62, 38, 22, 0.14)" : "rgba(240, 220, 185, 0.08)";
    ctx.fillRect(gx, gy, sz, sz);
    htx.fillStyle = i % 2 === 0 ? "rgba(175,175,175,0.28)" : "rgba(65,65,65,0.28)";
    htx.fillRect(gx, gy, sz, sz);
  }

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 3.2), repX, repY, anisotropy, false),
    roughnessMap: finalizeTex(cRough, repX, repY, anisotropy, false),
  };
}

// 5c. 1024x512 Rough Carved Ancient Chinese Balustrade Panel PBR (粗凿古代花纹栏板 · 回纹 + 宝瓶祥云莲花浮雕)
export function makeCarvedBalustradePbr(anisotropy: number, repX = 1, repY = 1): PbrTextureSet {
  const W = 1024;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  const cRough = document.createElement("canvas");
  cCol.width = cHeight.width = cRough.width = W;
  cCol.height = cHeight.height = cRough.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;
  const rtx = cRough.getContext("2d")!;

  // Weathered rough antique limestone-marble base (warmer, aged, deeply textured)
  ctx.fillStyle = "#cfc7b8";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#767676";
  htx.fillRect(0, 0, W, H);
  // Extremely matte rough chiseled stone (0.90 - 0.99)
  rtx.fillStyle = "#f2f2f2";
  rtx.fillRect(0, 0, W, H);

  // Heavy rough chiseled pitting & age mottling across the entire stone slab
  for (let i = 0; i < 140; i++) {
    const px = hash2(i, 1.9) * W;
    const py = hash2(i, 7.4) * H;
    const rad = 18 + hash2(i, 13.8) * 58;
    const g = ctx.createRadialGradient(px, py, 2, px, py, rad);
    g.addColorStop(0, i % 2 === 0 ? "rgba(92, 84, 72, 0.18)" : "rgba(235, 228, 214, 0.14)");
    g.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(px - rad, py - rad, rad * 2, rad * 2);
  }

  // Top Handrail Molding (寻杖) & Bottom Base Curb (地栿)
  ctx.fillStyle = "#dcd5c8";
  ctx.fillRect(0, 0, W, 56);
  ctx.fillRect(0, H - 54, W, 54);
  ctx.fillStyle = "rgba(68, 60, 50, 0.55)";
  ctx.fillRect(0, 56, W, 8);
  ctx.fillRect(0, H - 62, W, 8);

  htx.fillStyle = "#e6e6e6";
  htx.fillRect(0, 0, W, 54);
  htx.fillRect(0, H - 52, W, 52);
  htx.fillStyle = "#181818";
  htx.fillRect(0, 54, W, 10);
  htx.fillRect(0, H - 62, W, 10);

  // Traditional Chinese Key-Fret Border (回纹边饰) along top and bottom rails
  const drawKeyFretRow = (yTop: number) => {
    const unit = 48;
    for (let x = 8; x < W - 8; x += unit) {
      for (const [c, col, lw] of [
        [ctx, "#7a7060", 5] as const,
        [htx, "#d8d8d8", 5] as const,
      ]) {
        c.strokeStyle = col;
        c.lineWidth = lw;
        c.beginPath();
        c.moveTo(x, yTop + 32);
        c.lineTo(x, yTop + 4);
        c.lineTo(x + 36, yTop + 4);
        c.lineTo(x + 36, yTop + 28);
        c.lineTo(x + 12, yTop + 28);
        c.lineTo(x + 12, yTop + 14);
        c.lineTo(x + 26, yTop + 14);
        c.stroke();
      }
    }
  };
  drawKeyFretRow(68);
  drawKeyFretRow(H - 104);

  // Two Carved Balustrade Panel Bays (华板 + 宝瓶祥云莲花浮雕) per 1024px tile
  for (let bay = 0; bay < 2; bay++) {
    const bx = bay * 512 + 26;
    const by = 114;
    const bw = 460;
    const bh = 282;

    // Deeply recessed panel background (darker weathered groove)
    ctx.fillStyle = "#b3aa98";
    ctx.fillRect(bx, by, bw, bh);
    htx.fillStyle = "#404040";
    htx.fillRect(bx, by, bw, bh);

    // Double chiseled relief border frame (如意卷角框)
    ctx.strokeStyle = "#6c6252";
    ctx.lineWidth = 12;
    ctx.strokeRect(bx, by, bw, bh);
    ctx.strokeStyle = "#dfd8ca";
    ctx.lineWidth = 6;
    ctx.strokeRect(bx + 12, by + 12, bw - 24, bh - 24);
    htx.strokeStyle = "#f0f0f0";
    htx.lineWidth = 12;
    htx.strokeRect(bx + 6, by + 6, bw - 12, bh - 12);

    // Corner Ruyi Cloud Scrolls (四角如意云纹)
    const cx = bx + bw * 0.5;
    const cy = by + bh * 0.5;
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        const rx = cx + sx * (bw * 0.34);
        const ry = cy + sy * (bh * 0.28);
        for (const [c, col, lw] of [
          [ctx, "#6f6454", 12] as const,
          [ctx, "#e2dacb", 6] as const,
          [htx, "#f2f2f2", 12] as const,
        ]) {
          c.strokeStyle = col;
          c.lineWidth = lw;
          c.beginPath();
          c.arc(rx, ry, 28, 0, Math.PI * 1.55);
          c.stroke();
        }
      }
    }

    // Central Carved Auspicious Lotus & Cloud Medallion (中心缠枝莲花祥云宝瓶纹)
    for (const [c, col, lw] of [
      [ctx, "#665c4d", 14] as const,
      [ctx, "#e4ddd0", 7] as const,
      [htx, "#ffffff", 14] as const,
    ]) {
      c.strokeStyle = col;
      c.lineWidth = lw;
      // Outer trefoil cloud arch
      c.beginPath();
      c.ellipse(cx, cy, 118, 78, 0, 0, Math.PI * 2);
      c.stroke();

      // Interlocking lotus petals (八瓣莲花浮雕)
      for (let p = 0; p < 8; p++) {
        const a = (p / 8) * Math.PI * 2;
        c.beginPath();
        c.ellipse(cx + Math.cos(a) * 42, cy + Math.sin(a) * 34, 24, 13, a, 0, Math.PI * 2);
        c.stroke();
      }
      // Side cloud tendrils
      c.beginPath();
      c.moveTo(cx - 118, cy);
      c.bezierCurveTo(cx - 155, cy - 48, cx - 190, cy + 48, cx - 205, cy);
      c.moveTo(cx + 118, cy);
      c.bezierCurveTo(cx + 155, cy - 48, cx + 190, cy + 48, cx + 205, cy);
      c.stroke();
    }
  }

  // Dense rough stone chisel grain & weathering pits
  for (let i = 0; i < 11000; i++) {
    const gx = Math.floor(hash2(i, 4.3) * W);
    const gy = Math.floor(hash2(i, 18.9) * H);
    const sz = 1 + (i % 3);
    ctx.fillStyle = i % 2 === 0 ? "rgba(62, 54, 44, 0.16)" : "rgba(248, 244, 234, 0.1)";
    ctx.fillRect(gx, gy, sz, sz);
    htx.fillStyle = i % 2 === 0 ? "rgba(195,195,195,0.34)" : "rgba(42,42,42,0.34)";
    htx.fillRect(gx, gy, sz, sz);
    rtx.fillStyle = i % 2 === 0 ? "rgba(255,255,255,0.25)" : "rgba(218,218,218,0.25)";
    rtx.fillRect(gx, gy, sz + 1, sz + 1);
  }

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 3.8), repX, repY, anisotropy, false),
    roughnessMap: finalizeTex(cRough, repX, repY, anisotropy, false),
  };
}

// 5d. 512x512 Rough Carved Balustrade Post Texture (粗凿望柱云龙莲瓣石纹)
export function makeCarvedPostPbr(anisotropy: number): PbrTextureSet {
  const W = 512;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cHeight = document.createElement("canvas");
  const cRough = document.createElement("canvas");
  cCol.width = cHeight.width = cRough.width = W;
  cCol.height = cHeight.height = cRough.height = H;
  const ctx = cCol.getContext("2d")!;
  const htx = cHeight.getContext("2d")!;
  const rtx = cRough.getContext("2d")!;

  ctx.fillStyle = "#cdc5b6";
  ctx.fillRect(0, 0, W, H);
  htx.fillStyle = "#7c7c7c";
  htx.fillRect(0, 0, W, H);
  rtx.fillStyle = "#f4f4f4";
  rtx.fillRect(0, 0, W, H);

  // Carved collar bands & vertical corner bevel flutes
  for (const y of [48, 96, 412, 456]) {
    ctx.fillStyle = "rgba(74, 66, 56, 0.55)";
    ctx.fillRect(0, y, W, 10);
    ctx.fillStyle = "#e3dcd0";
    ctx.fillRect(0, y + 10, W, 12);
    htx.fillStyle = "#222222";
    htx.fillRect(0, y, W, 10);
    htx.fillStyle = "#efefef";
    htx.fillRect(0, y + 10, W, 12);
  }

  // Carved vertical cloud-scroll cartouche on post face
  ctx.strokeStyle = "#6e6456";
  ctx.lineWidth = 10;
  ctx.strokeRect(72, 134, W - 144, 248);
  htx.strokeStyle = "#f0f0f0";
  htx.lineWidth = 12;
  htx.strokeRect(72, 134, W - 144, 248);

  for (let y = 178; y <= 340; y += 54) {
    ctx.strokeStyle = "#7a6f5e";
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.arc(W / 2, y, 42, 0, Math.PI);
    ctx.stroke();
    htx.strokeStyle = "#ffffff";
    htx.lineWidth = 10;
    htx.beginPath();
    ctx.arc(W / 2, y, 42, 0, Math.PI);
    htx.stroke();
  }

  // Heavy rough chiseled grain
  for (let i = 0; i < 6000; i++) {
    const gx = Math.floor(hash2(i, 7.7) * W);
    const gy = Math.floor(hash2(i, 16.3) * H);
    const sz = 1 + (i % 3);
    ctx.fillStyle = i % 2 === 0 ? "rgba(60, 52, 42, 0.16)" : "rgba(246, 242, 232, 0.1)";
    ctx.fillRect(gx, gy, sz, sz);
    htx.fillStyle = i % 2 === 0 ? "rgba(195,195,195,0.34)" : "rgba(40,40,40,0.34)";
    htx.fillRect(gx, gy, sz, sz);
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cHeight, 3.6), 1, 1, anisotropy, false),
    roughnessMap: finalizeTex(cRough, 1, 1, anisotropy, false),
  };
}

// 6. 1024x1024 Weathered Imperial Courtyard Flagstone Masonry (故宫金砖石板广场)
export function makeCourtyardFlagstonePbr(anisotropy: number): PbrTextureSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cBump = document.createElement("canvas");
  cCol.width = cBump.width = W;
  cCol.height = cBump.height = H;
  const ctx = cCol.getContext("2d")!;
  const btx = cBump.getContext("2d")!;

  ctx.fillStyle = "#544c41";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#181818";
  btx.fillRect(0, 0, W, H);

  const step = 64;
  for (let y = 0; y < H; y += step) {
    const off = ((y / step) % 2) * (step / 2);
    for (let x = -step; x < W + step; x += step) {
      const hash = Math.abs((x * 31 + y * 97) % 31);
      const base = 132 + hash;
      ctx.fillStyle = `rgb(${base}, ${base - 13}, ${base - 29})`;
      ctx.fillRect(x + off + 3, y + 3, step - 6, step - 6);

      ctx.fillStyle = "rgba(255,248,232,0.05)";
      ctx.fillRect(x + off + 5, y + 5, step - 10, 6);

      btx.fillStyle = `rgb(${175 + (hash % 35)}, ${175 + (hash % 35)}, ${175 + (hash % 35)})`;
      btx.fillRect(x + off + 3, y + 3, step - 6, step - 6);
    }
  }

  return {
    map: finalizeTex(cCol, 24, 24, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cBump, 2.2), 24, 24, anisotropy, false),
  };
}

// 7. 512x512 Handcrafted Painted Silk Palace Lantern Texture (宫灯透光绢纱 + 雕花木框 + 金龙/福纹)
export function makePalaceLanternSilkPbr(anisotropy: number): PbrTextureSet {
  const W = 512;
  const H = 512;
  const cCol = document.createElement("canvas");
  const cEmis = document.createElement("canvas");
  cCol.width = cEmis.width = W;
  cCol.height = cEmis.height = H;
  const ctx = cCol.getContext("2d")!;
  const etx = cEmis.getContext("2d")!;

  const g = ctx.createRadialGradient(W / 2, H / 2, 24, W / 2, H / 2, W * 0.56);
  g.addColorStop(0.0, "#fff7d6");
  g.addColorStop(0.28, "#fbbf24");
  g.addColorStop(0.62, "#dc2626");
  g.addColorStop(1.0, "#7f1d1d");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);

  const eg = etx.createRadialGradient(W / 2, H / 2, 18, W / 2, H / 2, W * 0.54);
  eg.addColorStop(0.0, "#fffbeb");
  eg.addColorStop(0.35, "#f59e0b");
  eg.addColorStop(0.75, "#dc2626");
  eg.addColorStop(1.0, "#450a0a");
  etx.fillStyle = eg;
  etx.fillRect(0, 0, W, H);

  for (let x = 0; x < W; x += 12) {
    ctx.fillStyle = "rgba(80, 10, 10, 0.14)";
    ctx.fillRect(x, 0, 2, H);
  }

  const panels = 6;
  const pw = W / panels;
  for (let i = 0; i < panels; i++) {
    const px = i * pw;
    ctx.fillStyle = "#3b0c0c";
    ctx.fillRect(px, 0, 9, H);
    etx.fillStyle = "#080202";
    etx.fillRect(px, 0, 9, H);

    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 3;
    ctx.strokeRect(px + 14, 34, pw - 22, H - 68);

    const cx = px + pw * 0.5 + 3;
    const cy = H * 0.5;
    ctx.strokeStyle = "#991b1b";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(cx, cy, 24, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = "#7f1d1d";
    ctx.font = 'bold 28px "Noto Serif SC", serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(i % 2 === 0 ? "福" : "寿", cx, cy + 2);
  }

  ctx.fillStyle = "#3b0c0c";
  ctx.fillRect(0, 0, W, 28);
  ctx.fillRect(0, H - 28, W, 28);
  etx.fillStyle = "#050101";
  etx.fillRect(0, 0, W, 28);
  etx.fillRect(0, H - 28, W, 28);

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    emissiveMap: finalizeTex(cEmis, 1, 1, anisotropy, true),
  };
}

// 8. Soft Additive Radial Glow Sprite Texture for Volumetric Lantern Halo
export function makeLanternHaloTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(128, 128, 4, 128, 128, 124);
  g.addColorStop(0.0, "rgba(255, 244, 200, 0.95)");
  g.addColorStop(0.22, "rgba(255, 175, 58, 0.55)");
  g.addColorStop(0.55, "rgba(230, 72, 24, 0.18)");
  g.addColorStop(1.0, "rgba(200, 30, 10, 0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 256);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// 9. Royal Imperial Hall Plaque Texture (繁體字、從右向左書寫御筆匾額 · 如視覺左至右為「殿 和 太」/「殿 年 祈」)
export function makeImperialPlaqueTexture(titleTradZh: string, anisotropy: number): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 768;
  c.height = 384;
  const ctx = c.getContext("2d")!;

  const drawPlaque = () => {
    // Antique gilded carved dragon outer frame
    ctx.fillStyle = "#c89218";
    ctx.fillRect(0, 0, 768, 384);
    ctx.strokeStyle = "#ecd06a";
    ctx.lineWidth = 10;
    ctx.strokeRect(12, 12, 744, 360);

    // Subtle carved frame scroll corners
    ctx.strokeStyle = "#8a5a08";
    ctx.lineWidth = 6;
    ctx.strokeRect(24, 24, 720, 336);

    // Deep imperial lapis-blue lacquered interior
    ctx.fillStyle = "#0e224d";
    ctx.fillRect(38, 38, 692, 308);
    ctx.strokeStyle = "#deb328";
    ctx.lineWidth = 5;
    ctx.strokeRect(48, 48, 672, 288);

    // Traditional red imperial seal at top center (御寶印章)
    ctx.fillStyle = "#a3221a";
    ctx.fillRect(366, 60, 36, 42);
    ctx.strokeStyle = "#e8c456";
    ctx.lineWidth = 2;
    ctx.strokeRect(368, 62, 32, 38);

    // Draw Traditional Chinese characters strictly RIGHT-TO-LEFT (從右向左書寫!)
    const chars = Array.from(titleTradZh);
    const count = chars.length;
    ctx.fillStyle = "#f2cf58";
    ctx.shadowColor = "rgba(0,0,0,0.72)";
    ctx.shadowBlur = 10;
    ctx.font = 'bold 132px "Noto Serif TC", "Kaiti TC", "STKaiti", "Songti TC", "PMingLiU", "Noto Serif SC", serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    const spanW = 460;
    const rightX = 384 + spanW * 0.5;
    const stepX = count > 1 ? spanW / (count - 1) : 0;
    for (let i = 0; i < count; i++) {
      const cx = count > 1 ? rightX - i * stepX : 384;
      ctx.fillText(chars[i], cx, 212);
    }
    ctx.shadowBlur = 0;
  };

  drawPlaque();
  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = anisotropy;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;

  if (typeof document !== "undefined" && document.fonts?.ready) {
    document.fonts.ready.then(() => {
      drawPlaque();
      tex.needsUpdate = true;
    });
  }
  return tex;
}

// 10. 128x128 Delicate 6-Pointed Crystalline Snowflake Texture (透明柔边六角冰晶雪花贴图，绝无方块边缘)
export function makeSnowflakeTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const ctx = c.getContext("2d")!;
  const cx = 64;
  const cy = 64;

  // Soft feathery translucent crystal halo
  const halo = ctx.createRadialGradient(cx, cy, 2, cx, cy, 56);
  halo.addColorStop(0.0, "rgba(255, 255, 255, 0.92)");
  halo.addColorStop(0.32, "rgba(235, 245, 255, 0.42)");
  halo.addColorStop(0.7, "rgba(220, 236, 255, 0.1)");
  halo.addColorStop(1.0, "rgba(220, 236, 255, 0.0)");
  ctx.fillStyle = halo;
  ctx.fillRect(0, 0, 128, 128);

  // Crisp 6-fold dendritic crystal arms & side chevrons
  ctx.save();
  ctx.translate(cx, cy);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.94)";
  ctx.lineCap = "round";
  for (let i = 0; i < 6; i++) {
    ctx.rotate(Math.PI / 3);
    // Main crystal spine
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(0, -48);
    ctx.stroke();

    // Inner & outer dendritic side branches
    ctx.lineWidth = 2.2;
    for (const [yPos, len] of [
      [-18, 12],
      [-31, 15],
      [-41, 9],
    ] as const) {
      ctx.beginPath();
      ctx.moveTo(0, yPos);
      ctx.lineTo(-len * 0.72, yPos - len * 0.65);
      ctx.moveTo(0, yPos);
      ctx.lineTo(len * 0.72, yPos - len * 0.65);
      ctx.stroke();
    }
  }
  // Tiny hexagonal core crystal
  ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
  ctx.beginPath();
  ctx.arc(0, 0, 6.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// 11. 64x64 Soft Feathered Snow Flurry Puff Texture (远景细雪柔边团粒)
export function makeSnowFlurryTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(32, 32, 2, 32, 32, 28);
  g.addColorStop(0.0, "rgba(255, 255, 255, 0.95)");
  g.addColorStop(0.42, "rgba(240, 248, 255, 0.55)");
  g.addColorStop(0.78, "rgba(225, 238, 255, 0.14)");
  g.addColorStop(1.0, "rgba(225, 238, 255, 0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// 12. 256x256 Organic Billowing Incense Smoke Wisp Texture (自然卷曲柔边青烟贴图)
export function makeSmokeWispTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const ctx = c.getContext("2d")!;

  // Layered asymmetric soft cloud puffs so smoke curls organically when rotating & expanding
  const puffs: Array<[number, number, number, number]> = [
    [128, 128, 76, 0.32],
    [102, 114, 64, 0.28],
    [154, 120, 60, 0.26],
    [120, 152, 58, 0.25],
    [146, 150, 52, 0.22],
    [118, 94, 48, 0.22],
    [152, 98, 44, 0.18],
    [92, 138, 46, 0.2],
  ];
  for (const [x, y, r, alpha] of puffs) {
    const g = ctx.createRadialGradient(x, y, r * 0.08, x, y, r);
    g.addColorStop(0.0, `rgba(245, 238, 224, ${alpha})`);
    g.addColorStop(0.45, `rgba(226, 218, 205, ${alpha * 0.55})`);
    g.addColorStop(0.8, `rgba(205, 200, 192, ${alpha * 0.14})`);
    g.addColorStop(1.0, "rgba(200, 195, 190, 0.0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
  }

  // Soft circular edge mask ensuring 100% zero square clipping
  ctx.globalCompositeOperation = "destination-in";
  const mask = ctx.createRadialGradient(128, 128, 24, 128, 128, 122);
  mask.addColorStop(0.0, "rgba(255,255,255,1)");
  mask.addColorStop(0.7, "rgba(255,255,255,0.75)");
  mask.addColorStop(1.0, "rgba(255,255,255,0)");
  ctx.fillStyle = mask;
  ctx.fillRect(0, 0, 256, 256);
  ctx.globalCompositeOperation = "source-over";

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// 13. 64x64 Soft Luminous Star Point Texture (柔边夜空星光)
export function makeStarDotTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const ctx = c.getContext("2d")!;
  const g = ctx.createRadialGradient(32, 32, 1, 32, 32, 30);
  g.addColorStop(0.0, "rgba(255, 252, 230, 1.0)");
  g.addColorStop(0.28, "rgba(254, 243, 199, 0.65)");
  g.addColorStop(0.65, "rgba(254, 240, 180, 0.14)");
  g.addColorStop(1.0, "rgba(254, 240, 180, 0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
