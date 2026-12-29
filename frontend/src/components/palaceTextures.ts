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

// 5. 1024x1024 Imperial Carved Dragon Carpet Marble Ramp (九龙戏珠汉白玉丹陛御路)
export function makeDragonRampPbr(anisotropy: number): PbrTextureSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cBump = document.createElement("canvas");
  cCol.width = cBump.width = W;
  cCol.height = cBump.height = H;
  const ctx = cCol.getContext("2d")!;
  const btx = cBump.getContext("2d")!;

  ctx.fillStyle = "#e5e1d7";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#686868";
  btx.fillRect(0, 0, W, H);

  ctx.strokeStyle = "#b0a99a";
  ctx.lineWidth = 28;
  ctx.strokeRect(24, 24, W - 48, H - 48);
  btx.strokeStyle = "#ffffff";
  btx.lineWidth = 28;
  btx.strokeRect(24, 24, W - 48, H - 48);

  for (let row = 0; row < 4; row++) {
    const y = H - 80 - row * 48;
    for (let x = 70; x < W - 70; x += 72) {
      ctx.strokeStyle = "#b8b0a2";
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.arc(x, y, 34, Math.PI, 0);
      ctx.stroke();
      btx.strokeStyle = "#e8e8e8";
      btx.lineWidth = 10;
      btx.beginPath();
      btx.arc(x, y, 34, Math.PI, 0);
      btx.stroke();
    }
  }

  for (let i = 0; i < 3; i++) {
    const cy = 220 + i * 235;
    for (const target of [
      { c: ctx, col: "#b4ac9d", w: 18 },
      { c: btx, col: "#ffffff", w: 22 },
    ]) {
      target.c.strokeStyle = target.col;
      target.c.lineWidth = target.w;
      target.c.beginPath();
      target.c.moveTo(180, cy + 40);
      target.c.bezierCurveTo(320, cy - 110, 700, cy + 110, 844, cy - 40);
      target.c.stroke();
      target.c.fillStyle = target.col;
      target.c.beginPath();
      target.c.arc(W / 2, cy, 34, 0, Math.PI * 2);
      target.c.fill();
    }
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    normalMap: finalizeTex(heightToNormalCanvas(cBump, 2.8), 1, 1, anisotropy, false),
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

// 9. Royal Imperial Hall Plaque Texture ("太和殿" / "祈年殿" 蓝底金字御笔匾额)
export function makeImperialPlaqueTexture(titleZh: string, anisotropy: number): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext("2d")!;

  ctx.fillStyle = "#d9a21b";
  ctx.fillRect(0, 0, 512, 256);
  ctx.strokeStyle = "#f5d76e";
  ctx.lineWidth = 8;
  ctx.strokeRect(10, 10, 492, 236);

  ctx.fillStyle = "#10285c";
  ctx.fillRect(28, 28, 456, 200);
  ctx.strokeStyle = "#e8bc28";
  ctx.lineWidth = 4;
  ctx.strokeRect(36, 36, 440, 184);

  ctx.fillStyle = "#f8db64";
  ctx.shadowColor = "rgba(0,0,0,0.65)";
  ctx.shadowBlur = 8;
  ctx.font = 'bold 94px "Noto Serif SC", "Songti SC", Georgia, serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(titleZh, 256, 134);

  const tex = new THREE.CanvasTexture(c);
  tex.anisotropy = anisotropy;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
