import * as THREE from "three";

export interface PbrTextureSet {
  map: THREE.CanvasTexture;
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
  if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

// 1. 1024x1024 Glazed Imperial Roof Tiles (琉璃筒瓦 + 勾头瓦当 + 真实凹凸法线质感)
export function makeImperialTilePbr(
  palette: "gold" | "azure",
  anisotropy: number,
  repX = 14,
  repY = 6
): PbrTextureSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cBump = document.createElement("canvas");
  cCol.width = cBump.width = W;
  cCol.height = cBump.height = H;
  const ctx = cCol.getContext("2d")!;
  const btx = cBump.getContext("2d")!;

  const pal =
    palette === "gold"
      ? { base: "#dfa010", hi: "#fef08a", mid: "#eab308", dark: "#784804", groove: "#452402" }
      : { base: "#1d4ed8", hi: "#93c5fd", mid: "#2563eb", dark: "#172554", groove: "#0c1638" };

  ctx.fillStyle = pal.base;
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#404040";
  btx.fillRect(0, 0, W, H);

  const colW = 32; // 32 tubular tiles across 1024px
  for (let x = 0; x < W; x += colW) {
    // Concave pan tile (板瓦) + Convex tubular tile (筒瓦)
    const g = ctx.createLinearGradient(x, 0, x + colW, 0);
    g.addColorStop(0.0, pal.groove);
    g.addColorStop(0.18, pal.dark);
    g.addColorStop(0.45, pal.hi);
    g.addColorStop(0.68, pal.mid);
    g.addColorStop(0.88, pal.dark);
    g.addColorStop(1.0, pal.groove);
    ctx.fillStyle = g;
    ctx.fillRect(x, 0, colW, H);

    const bg = btx.createLinearGradient(x, 0, x + colW, 0);
    bg.addColorStop(0.0, "#101010");
    bg.addColorStop(0.25, "#707070");
    bg.addColorStop(0.5, "#ffffff");
    bg.addColorStop(0.75, "#707070");
    bg.addColorStop(1.0, "#101010");
    btx.fillStyle = bg;
    btx.fillRect(x, 0, colW, H);
  }

  // Overlapping horizontal tile segments + subtle ceramic kiln variation
  const rowH = 64;
  for (let y = 0; y < H; y += rowH) {
    ctx.fillStyle = "rgba(0,0,0,0.34)";
    ctx.fillRect(0, y, W, 4);
    ctx.fillStyle = "rgba(255,255,255,0.22)";
    ctx.fillRect(0, y + 4, W, 3);

    btx.fillStyle = "#080808";
    btx.fillRect(0, y, W, 5);
    btx.fillStyle = "#e8e8e8";
    btx.fillRect(0, y + 5, W, 4);

    // Subtle tile-to-tile glaze variation
    for (let x = 0; x < W; x += colW) {
      const tint = ((x * 19 + y * 37) % 17) - 8;
      ctx.fillStyle = tint > 0 ? `rgba(255,255,255,${tint * 0.008})` : `rgba(0,0,0,${-tint * 0.01})`;
      ctx.fillRect(x, y + 4, colW, rowH - 4);
    }
  }

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    bumpMap: finalizeTex(cBump, repX, repY, anisotropy, false),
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

  // Rich mineral malachite green & lapis blue base (青绿底色)
  ctx.fillStyle = "#0b5e55";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#606060";
  btx.fillRect(0, 0, W, H);

  // Top & bottom vermilion-gold trim beams
  ctx.fillStyle = "#8a1818";
  ctx.fillRect(0, 0, W, 42);
  ctx.fillRect(0, H - 42, W, 42);

  // Central Royal Lapis Blue Cartouche Panel (枋心)
  ctx.fillStyle = "#123474";
  ctx.fillRect(0, 56, W, H - 112);

  // Gold-leaf framing fillets (沥粉贴金边线)
  const drawGoldLine = (y: number, lw: number) => {
    ctx.fillStyle = "#facc15";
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
    // Alternating turquoise & lapis panels
    ctx.fillStyle = (x / segW) % 2 === 0 ? "#0e6b5e" : "#153b82";
    ctx.fillRect(x + 14, 78, segW - 28, H - 156);

    // Ornate double gold bracket frame
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 7;
    ctx.strokeRect(x + 18, 84, segW - 36, H - 168);
    btx.strokeStyle = "#ffffff";
    btx.lineWidth = 7;
    btx.strokeRect(x + 18, 84, segW - 36, H - 168);

    // Stylized Golden Dragon Coil & Flaming Pearl (金龙戏珠纹)
    const cx = x + segW * 0.5;
    const cy = H * 0.5;
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.arc(cx, cy, 74, 0.25, Math.PI * 1.85);
    ctx.stroke();

    ctx.strokeStyle = "#fef08a";
    ctx.lineWidth = 5;
    ctx.beginPath();
    ctx.arc(cx - 56, cy - 22, 26, 0, Math.PI * 1.6);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx + 56, cy + 22, 26, Math.PI, Math.PI * 2.6);
    ctx.stroke();

    // Central crimson-gold flaming pearl
    const pg = ctx.createRadialGradient(cx, cy, 4, cx, cy, 24);
    pg.addColorStop(0, "#fef9c3");
    pg.addColorStop(0.5, "#f59e0b");
    pg.addColorStop(1, "#b91c1c");
    ctx.fillStyle = pg;
    ctx.beginPath();
    ctx.arc(cx, cy, 22, 0, Math.PI * 2);
    ctx.fill();

    // Raised gold relief on bump map
    btx.strokeStyle = "#f0f0f0";
    btx.lineWidth = 10;
    btx.beginPath();
    btx.arc(cx, cy, 74, 0, Math.PI * 2);
    btx.stroke();
  }

  return {
    map: finalizeTex(cCol, 4, 1, anisotropy, true),
    bumpMap: finalizeTex(cBump, 4, 1, anisotropy, false),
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

  ctx.fillStyle = "#7a1414";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#a0a0a0";
  btx.fillRect(0, 0, W, H);
  etx.fillStyle = "#000000";
  etx.fillRect(0, 0, W, H);

  // Two tall imperial door leaves per 1024px tile
  for (let leaf = 0; leaf < 2; leaf++) {
    const ox = leaf * 512;
    // Outer vermilion stile & rail frame
    ctx.fillStyle = "#991b1b";
    ctx.fillRect(ox + 12, 12, 488, 1000);
    ctx.strokeStyle = "#5c0f0f";
    ctx.lineWidth = 10;
    ctx.strokeRect(ox + 12, 12, 488, 1000);

    // Upper window lattice translucent warm silk-paper panel (隔心)
    const wx = ox + 46;
    const wy = 46;
    const ww = 420;
    const wh = 610;
    const paperGrad = ctx.createLinearGradient(wx, wy, wx, wy + wh);
    paperGrad.addColorStop(0, "#f5d796");
    paperGrad.addColorStop(0.5, "#e6b963");
    paperGrad.addColorStop(1, "#c89038");
    ctx.fillStyle = paperGrad;
    ctx.fillRect(wx, wy, ww, wh);

    // Warm golden candlelight glow from inside the hall on emissive map
    const emGrad = etx.createRadialGradient(wx + ww / 2, wy + wh * 0.55, 20, wx + ww / 2, wy + wh * 0.55, 320);
    emGrad.addColorStop(0, "#ffb84d");
    emGrad.addColorStop(0.65, "#c26214");
    emGrad.addColorStop(1, "#521f04");
    etx.fillStyle = emGrad;
    etx.fillRect(wx, wy, ww, wh);

    btx.fillStyle = "#303030";
    btx.fillRect(wx, wy, ww, wh);

    // Intricate 三交六椀菱花 (Imperial hexagonal-star gold-vermilion lattice)
    ctx.save();
    ctx.beginPath();
    ctx.rect(wx, wy, ww, wh);
    ctx.clip();
    etx.save();
    etx.beginPath();
    etx.rect(wx, wy, ww, wh);
    etx.clip();

    const step = 42;
    ctx.strokeStyle = "#8c1717";
    ctx.lineWidth = 6;
    btx.strokeStyle = "#f2f2f2";
    btx.lineWidth = 6;
    etx.strokeStyle = "#000000";
    etx.lineWidth = 7;

    for (let x = wx - wh; x < wx + ww + wh; x += step) {
      // +60 deg & -60 deg diagonals + horizontals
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
    // Gold intersection rosettes
    ctx.fillStyle = "#facc15";
    for (let y = wy + 18; y < wy + wh; y += step * 0.86) {
      for (let x = wx + 20; x < wx + ww; x += step) {
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
    etx.restore();

    // Lower carved skirt panel (裙板) with gilded relief border & golden dragon medallion
    ctx.fillStyle = "#8a1616";
    ctx.fillRect(wx, 686, ww, 286);
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = 8;
    ctx.strokeRect(wx + 14, 700, ww - 28, 258);
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 3;
    ctx.strokeRect(wx + 28, 714, ww - 56, 230);

    // Gilded bronze door ring handle (鎏金铺首)
    const rx = ox + (leaf === 0 ? 430 : 82);
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(rx, 748, 20, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#92400e";
    ctx.lineWidth = 4;
    ctx.stroke();

    btx.strokeStyle = "#ffffff";
    btx.lineWidth = 10;
    btx.strokeRect(wx + 14, 700, ww - 28, 258);
  }

  return {
    map: finalizeTex(cCol, repX, 1, anisotropy, true),
    bumpMap: finalizeTex(cBump, repX, 1, anisotropy, false),
    emissiveMap: finalizeTex(cEmis, repX, 1, anisotropy, true),
  };
}

// 4. 1024x1024 Carved White Marble + Relief Cloud Railing (汉白玉石纹 + 浮雕)
export function makeCarvedMarblePbr(anisotropy: number, repX = 6, repY = 3): PbrTextureSet {
  const W = 1024;
  const H = 1024;
  const cCol = document.createElement("canvas");
  const cBump = document.createElement("canvas");
  cCol.width = cBump.width = W;
  cCol.height = cBump.height = H;
  const ctx = cCol.getContext("2d")!;
  const btx = cBump.getContext("2d")!;

  ctx.fillStyle = "#efede7";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#888888";
  btx.fillRect(0, 0, W, H);

  // Subtle natural marble veining
  for (let i = 0; i < 420; i++) {
    ctx.strokeStyle = i % 3 === 0 ? "rgba(176,172,164,0.18)" : "rgba(255,255,255,0.32)";
    ctx.lineWidth = 1.5 + (i % 3);
    const x0 = ((i * 197) % W);
    const y0 = ((i * 313) % H);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.bezierCurveTo(x0 + 60, y0 + 30, x0 + 120, y0 - 40, x0 + 190, y0 + 45);
    ctx.stroke();
  }

  // Carved ashlar stone block joints + relief molding trim
  for (let y = 0; y < H; y += 128) {
    ctx.fillStyle = "rgba(130,124,114,0.32)";
    ctx.fillRect(0, y, W, 3);
    btx.fillStyle = "#282828";
    btx.fillRect(0, y, W, 4);
    const shift = ((y / 128) % 2) * 128;
    for (let x = shift; x < W; x += 256) {
      ctx.fillStyle = "rgba(130,124,114,0.24)";
      ctx.fillRect(x, y, 3, 128);
      btx.fillStyle = "#383838";
      btx.fillRect(x, y, 4, 128);
    }
  }

  return {
    map: finalizeTex(cCol, repX, repY, anisotropy, true),
    bumpMap: finalizeTex(cBump, repX, repY, anisotropy, false),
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

  ctx.fillStyle = "#eeece5";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#686868";
  btx.fillRect(0, 0, W, H);

  // Outer carved scroll border (卷草边饰)
  ctx.strokeStyle = "#b8b2a5";
  ctx.lineWidth = 28;
  ctx.strokeRect(24, 24, W - 48, H - 48);
  btx.strokeStyle = "#ffffff";
  btx.lineWidth = 28;
  btx.strokeRect(24, 24, W - 48, H - 48);

  // Carved sea waves at bottom (海水江崖)
  for (let row = 0; row < 4; row++) {
    const y = H - 80 - row * 48;
    for (let x = 70; x < W - 70; x += 72) {
      ctx.strokeStyle = "#c2bcb0";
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

  // Central Coiling Carved Clouds & Dragons (云龙浮雕)
  for (let i = 0; i < 3; i++) {
    const cy = 220 + i * 235;
    for (const target of [
      { c: ctx, col: "#bbb5a8", w: 18 },
      { c: btx, col: "#ffffff", w: 22 },
    ]) {
      target.c.strokeStyle = target.col;
      target.c.lineWidth = target.w;
      target.c.beginPath();
      target.c.moveTo(180, cy + 40);
      target.c.bezierCurveTo(320, cy - 110, 700, cy + 110, 844, cy - 40);
      target.c.stroke();
      // Flaming pearl
      target.c.fillStyle = target.col;
      target.c.beginPath();
      target.c.arc(W / 2, cy, 34, 0, Math.PI * 2);
      target.c.fill();
    }
  }

  return {
    map: finalizeTex(cCol, 1, 1, anisotropy, true),
    bumpMap: finalizeTex(cBump, 1, 1, anisotropy, false),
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

  ctx.fillStyle = "#5f5649";
  ctx.fillRect(0, 0, W, H);
  btx.fillStyle = "#181818";
  btx.fillRect(0, 0, W, H);

  const step = 64;
  for (let y = 0; y < H; y += step) {
    const off = ((y / step) % 2) * (step / 2);
    for (let x = -step; x < W + step; x += step) {
      const hash = Math.abs((x * 31 + y * 97) % 31);
      const base = 138 + hash;
      ctx.fillStyle = `rgb(${base}, ${base - 13}, ${base - 29})`;
      ctx.fillRect(x + off + 3, y + 3, step - 6, step - 6);

      // Subtle weathered highlight inside each stone
      ctx.fillStyle = "rgba(255,248,232,0.06)";
      ctx.fillRect(x + off + 5, y + 5, step - 10, 6);

      btx.fillStyle = `rgb(${175 + (hash % 35)}, ${175 + (hash % 35)}, ${175 + (hash % 35)})`;
      btx.fillRect(x + off + 3, y + 3, step - 6, step - 6);
    }
  }

  return {
    map: finalizeTex(cCol, 24, 24, anisotropy, true),
    bumpMap: finalizeTex(cBump, 24, 24, anisotropy, false),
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

  // Warm crimson-amber silk gradient (bright hot candle core in center, rich crimson toward edges)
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

  // Subtle woven silk vertical ribs
  for (let x = 0; x < W; x += 12) {
    ctx.fillStyle = "rgba(80, 10, 10, 0.14)";
    ctx.fillRect(x, 0, 2, H);
  }

  // Carved dark rosewood hexagonal ribs & top/bottom ornate filigree frames (红木雕花灯框)
  const panels = 6;
  const pw = W / panels;
  for (let i = 0; i < panels; i++) {
    const px = i * pw;
    // Vertical carved dark wood ribs (blocks light on emissive map!)
    ctx.fillStyle = "#3b0c0c";
    ctx.fillRect(px, 0, 9, H);
    etx.fillStyle = "#080202";
    etx.fillRect(px, 0, 9, H);

    // Gold inlay trim inside each silk panel
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 3;
    ctx.strokeRect(px + 14, 34, pw - 22, H - 68);

    // Auspicious cloud corner brackets + central emblem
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

  // Top & bottom carved wooden collar bands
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

  // Gilded dragon outer frame
  ctx.fillStyle = "#eab308";
  ctx.fillRect(0, 0, 512, 256);
  ctx.strokeStyle = "#fef08a";
  ctx.lineWidth = 8;
  ctx.strokeRect(10, 10, 492, 236);

  // Deep imperial lapis-blue interior
  ctx.fillStyle = "#10285c";
  ctx.fillRect(28, 28, 456, 200);
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = 4;
  ctx.strokeRect(36, 36, 440, 184);

  // Gold calligraphy
  ctx.fillStyle = "#fde047";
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
