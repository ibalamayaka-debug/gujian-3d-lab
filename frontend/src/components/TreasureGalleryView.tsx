import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { Eye, Gem, Lamp, RotateCw, Sparkles, Sun, ZoomIn } from "lucide-react";
import type { LivePerfStats, TreasureId, TreasureLightMood } from "../types";
import {
  makeBlueWhitePorcelainPbr,
  makeBronzeDingPbr,
  makeBronzeInscriptionPbr,
  makeDongpoRindPbr,
  makeDongpoStrataPbr,
  makeJadeiteLeafPbr,
  makeMuseumVelvetPbr,
  makeRosewoodStandPbr,
} from "./treasureTextures";

interface TreasureGalleryViewProps {
  onPerf: (stats: LivePerfStats) => void;
}

interface TreasureMeta {
  id: TreasureId;
  title: string;
  subtitle: string;
  dynasty: string;
  material: string;
  dimensions: string;
  highlight: string;
  closeupLabel: string;
  defaultCam: [number, number, number];
  defaultTarget: [number, number, number];
  closeupCam: [number, number, number];
  closeupTarget: [number, number, number];
}

const TREASURE_CATALOG: TreasureMeta[] = [
  {
    id: "cabbage",
    title: "翠玉白菜",
    subtitle: "台北故宫镇馆之宝 · 巧雕翡翠",
    dynasty: "清代（光绪）",
    material: "天然翡翠（半白半翠巧色雕）",
    dimensions: "长 18.7 cm · 宽 9.1 cm · 厚 5.07 cm",
    highlight:
      "基于台北故宫官方 OpenData 馆藏实拍图，经云端 L4 GPU Hunyuan3D-2 生成 4.2 万面实景贴图 3D 网格，完整还原白玉菜帮、翠绿卷叶、叶梢螽斯与雕花木座。",
    closeupLabel: "菜叶与螽斯微距",
    defaultCam: [2.6, 2.2, 4.1],
    defaultTarget: [0, 1.5, 0],
    closeupCam: [1.1, 2.45, 1.85],
    closeupTarget: [0.15, 2.15, 0.1],
  },
  {
    id: "dongpo",
    title: "肉形石（东坡肉）",
    subtitle: "台北故宫镇馆之宝 · 实景照片 3D 重建",
    dynasty: "清代",
    material: "天然玛瑙类碧石 + 鎏金海浪莲花托座",
    dimensions: "高 5.73 cm · 宽 6.6 cm · 厚 5.3 cm",
    highlight:
      "基于台北故宫官方 OpenData 馆藏实拍图，经云端 L4 GPU Hunyuan3D-2 生成 4.2 万面实景贴图 3D 网格，真实呈现酱红卤皮毛孔、肥瘦天然石理与鎏金海浪座。",
    closeupLabel: "猪皮毛孔与五花微距",
    defaultCam: [2.4, 2.0, 3.6],
    defaultTarget: [0, 1.18, 0],
    closeupCam: [1.2, 2.25, 1.65],
    closeupTarget: [0.05, 1.55, 0.05],
  },
  {
    id: "ding",
    title: "毛公鼎",
    subtitle: "故宫三宝 · 西周晚期青铜重器",
    dynasty: "西周宣王时期",
    material: "古青铜（铜绿包浆 · 内铸五百字金文）",
    dimensions: "通高 53.8 cm · 口径 47.9 cm · 重 34.7 kg",
    highlight: "双立耳、深腹圜底、三蹄足，口沿下饰重环纹与双弦纹；内壁铸有现存最长青铜铭文约 500 字。",
    closeupLabel: "俯瞰内壁西周金文",
    defaultCam: [3.6, 2.6, 4.3],
    defaultTarget: [0, 1.5, 0],
    closeupCam: [0.4, 3.95, 1.65],
    closeupTarget: [0, 1.65, -0.15],
  },
  {
    id: "meiping",
    title: "青花缠枝莲纹梅瓶",
    subtitle: "明代景德镇官窑 · 苏麻离青",
    dynasty: "明代永乐 / 宣德",
    material: "甜白釉高温釉下青花瓷",
    dimensions: "高 36.5 cm · 口径 6.2 cm · 腹径 22.8 cm",
    highlight: "丰肩敛腰经典梅瓶造型，进口苏麻离青绘制如意云肩、缠枝莲花与仰莲瓣纹，釉面莹润微带铁锈斑。",
    closeupLabel: "缠枝莲青花微距",
    defaultCam: [3.1, 2.4, 4.1],
    defaultTarget: [0, 1.85, 0],
    closeupCam: [1.35, 2.3, 1.85],
    closeupTarget: [0, 2.05, 0],
  },
  {
    id: "showcase",
    title: "故宫珍宝全景展柜",
    subtitle: "四件国宝同屏鉴赏 · 360° 巡览",
    dynasty: "西周 — 明 — 清",
    material: "翡翠 · 玛瑙碧石 · 青铜 · 官窑青花",
    dimensions: "全景虚拟博物展台",
    highlight: "将故宫三宝（翠玉白菜、肉形石、毛公鼎）与明代官窑青花梅瓶同台陈列，可自由环绕或切入单件微距。",
    closeupLabel: "展台正面全景",
    defaultCam: [0, 3.6, 9.2],
    defaultTarget: [0, 1.35, 0],
    closeupCam: [4.8, 3.1, 6.2],
    closeupTarget: [0, 1.35, 0],
  },
];

// Parametric Cupped & Ruffled Organic Cabbage Leaf Geometry (波浪卷边翡翠白菜叶)
function createCabbageLeafGeometry(
  maxWidth: number,
  height: number,
  cupDepth: number,
  flareOut: number,
  ruffleAmp: number,
  ruffleFreq: number,
  phase: number
): THREE.BufferGeometry {
  const segU = 22;
  const segV = 28;
  const verts: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];

  for (let j = 0; j <= segV; j++) {
    const v = j / segV; // 0 = root stalk base, 1 = ruffled emerald tip
    // Natural cabbage leaf silhouette: narrow solid stalk at bottom, lush broad blade in upper half, rounded top
    const widthProfile =
      0.26 + 0.74 * Math.pow(Math.sin(Math.min(1, v * 0.96) * Math.PI * 0.66), 0.72) * (1 - 0.28 * Math.pow(v, 5));
    const halfW = maxWidth * 0.5 * widthProfile;

    // Graceful outward flare + slight curl back at very top
    const spineZ = flareOut * Math.pow(v, 1.55) + 0.16 * Math.sin(v * Math.PI);
    const spineY = height * v;

    for (let i = 0; i <= segU; i++) {
      const u = i / segU; // 0..1 across width
      const s = u * 2 - 1; // -1..1

      // Cupped cross-section (deep U-shaped white stalk at bottom, gentler cup at upper blade)
      const cupWeight = 1.0 - 0.45 * v;
      const cupZ = -cupDepth * cupWeight * (1 - s * s);

      // Organic ruffled wave along upper emerald edges (白菜叶自然波浪卷边!)
      const edgeFactor = Math.pow(Math.abs(s), 1.35) * Math.pow(Math.max(0, (v - 0.36) / 0.64), 1.25);
      const tipFactor = Math.pow(Math.max(0, (v - 0.62) / 0.38), 1.5);
      const ruffleZ =
        ruffleAmp *
        (edgeFactor + 0.65 * tipFactor) *
        (Math.sin(s * ruffleFreq + phase) + 0.45 * Math.cos(s * ruffleFreq * 1.9 - phase));
      const ruffleY = ruffleAmp * 0.45 * tipFactor * Math.sin(s * ruffleFreq * 1.3 + phase);

      // Subtle central white midrib ridge
      const midrib = 0.045 * Math.exp(-s * s * 16) * (1 - v * 0.55);

      const x = s * halfW;
      const y = spineY + ruffleY;
      const z = spineZ + cupZ + ruffleZ + midrib;

      verts.push(x, y, z);
      uvs.push(u, v);
    }
  }

  const stride = segU + 1;
  for (let j = 0; j < segV; j++) {
    for (let i = 0; i < segU; i++) {
      const a = j * stride + i;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, b, c, b, d, c);
    }
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  geom.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geom.setIndex(indices);
  geom.computeVertexNormals();
  return geom;
}

// Tiny Sculpted Emerald Katydid / Locust Insect (翠玉白菜叶梢螽斯与蝗虫)
function createJadeInsect(mat: THREE.Material, scale = 1.0): THREE.Group {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.048, 0.19, 6, 10), mat);
  body.rotation.x = Math.PI * 0.5;
  g.add(body);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.05, 10, 8), mat);
  head.position.set(0, 0.015, 0.13);
  g.add(head);

  // Folded jade wings
  for (const s of [-1, 1]) {
    const wing = new THREE.Mesh(new THREE.SphereGeometry(0.055, 8, 8), mat);
    wing.scale.set(0.45, 0.65, 2.3);
    wing.position.set(s * 0.032, 0.025, -0.02);
    g.add(wing);

    // Delicate antennae
    const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.005, 0.007, 0.18, 5), mat);
    ant.position.set(s * 0.032, 0.055, 0.21);
    ant.rotation.set(0.95, 0, -s * 0.35);
    g.add(ant);

    // 3 tiny legs on each side
    for (let l = 0; l < 3; l++) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.007, 0.006, 0.11, 5), mat);
      leg.position.set(s * 0.06, -0.03, 0.06 - l * 0.065);
      leg.rotation.z = s * 0.9;
      g.add(leg);
    }
  }
  g.scale.setScalar(scale);
  return g;
}

// 1. Build Jadeite Cabbage (翠玉白菜)
function buildJadeiteCabbage(
  jadeLeafMat: THREE.MeshPhysicalMaterial,
  jadeRootMat: THREE.MeshPhysicalMaterial,
  insectMat: THREE.MeshPhysicalMaterial,
  rosewoodMat: THREE.MeshStandardMaterial,
  goldMat: THREE.MeshStandardMaterial
): THREE.Group {
  const root = new THREE.Group();

  // Carved Oval Rosewood & Gold-Collared Museum Stand (雕花紫檀灵芝座)
  const standBase = new THREE.Mesh(new THREE.CylinderGeometry(1.18, 1.32, 0.26, 36), rosewoodMat);
  standBase.scale.set(1.18, 1, 0.88);
  standBase.position.y = 0.13;
  standBase.castShadow = true;
  standBase.receiveShadow = true;
  root.add(standBase);

  const standMid = new THREE.Mesh(new THREE.CylinderGeometry(0.96, 1.1, 0.24, 36), rosewoodMat);
  standMid.scale.set(1.16, 1, 0.86);
  standMid.position.y = 0.38;
  standMid.castShadow = true;
  root.add(standMid);

  const goldCollar = new THREE.Mesh(new THREE.TorusGeometry(0.98, 0.028, 10, 40), goldMat);
  goldCollar.rotation.x = Math.PI / 2;
  goldCollar.scale.set(1.15, 0.86, 1);
  goldCollar.position.y = 0.5;
  root.add(goldCollar);

  // Tilted Sculpted Jadeite Cabbage Cluster (斜卧姿翠玉白菜)
  const cabbage = new THREE.Group();
  cabbage.position.set(-0.18, 0.62, 0);
  cabbage.rotation.z = -0.26; // iconic graceful museum slant

  // Solid Milky-White Jadeite Stalk Core (白玉菜根核心)
  const rootPts = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.32, 0.05),
    new THREE.Vector2(0.46, 0.32),
    new THREE.Vector2(0.42, 0.85),
    new THREE.Vector2(0.26, 1.45),
    new THREE.Vector2(0.0, 1.75),
  ];
  const coreMesh = new THREE.Mesh(new THREE.LatheGeometry(rootPts, 28), jadeRootMat);
  coreMesh.castShadow = true;
  cabbage.add(coreMesh);

  // 3 Concentric Whorls of Sculpted Cupped & Ruffled Jadeite Leaves (21 片立体卷边白菜叶)
  const whorls = [
    { count: 5, rad: 0.16, yOff: 0.24, w: 0.72, h: 1.82, cup: 0.24, flare: 0.2, ruff: 0.06, freq: 5.2, tilt: 0.08 },
    { count: 7, rad: 0.27, yOff: 0.12, w: 0.96, h: 2.22, cup: 0.3, flare: 0.42, ruff: 0.11, freq: 6.4, tilt: 0.18 },
    { count: 9, rad: 0.36, yOff: 0.02, w: 1.18, h: 2.52, cup: 0.34, flare: 0.68, ruff: 0.16, freq: 7.4, tilt: 0.3 },
  ];

  whorls.forEach((wh, wi) => {
    for (let i = 0; i < wh.count; i++) {
      const angle = (i / wh.count) * Math.PI * 2 + wi * 0.55;
      const leafGeom = createCabbageLeafGeometry(
        wh.w * (0.94 + (i % 3) * 0.06),
        wh.h * (0.92 + ((i + wi) % 3) * 0.06),
        wh.cup,
        wh.flare,
        wh.ruff,
        wh.freq,
        angle * 1.7
      );
      const leaf = new THREE.Mesh(leafGeom, jadeLeafMat);
      leaf.castShadow = true;
      leaf.receiveShadow = true;

      const pivot = new THREE.Group();
      pivot.rotation.y = angle;
      pivot.position.y = wh.yOff;
      leaf.position.z = wh.rad;
      leaf.rotation.x = wh.tilt;
      pivot.add(leaf);
      cabbage.add(pivot);
    }
  });

  // Two Iconic Sculpted Emerald Insects perched on the outer ruffled emerald leaf (螽斯与蝗虫!)
  const katydid = createJadeInsect(insectMat, 1.05);
  katydid.position.set(0.32, 2.08, 0.72);
  katydid.rotation.set(-0.68, 0.55, -0.2);
  cabbage.add(katydid);

  const locust = createJadeInsect(insectMat, 0.78);
  locust.position.set(-0.18, 2.26, 0.68);
  locust.rotation.set(-0.55, -0.45, 0.15);
  cabbage.add(locust);

  root.add(cabbage);
  return root;
}

// 2. Build Meat-Shaped Stone / Dongpo Pork (肉形石 · 东坡肉石)
function buildDongpoPorkStone(
  rindMat: THREE.MeshPhysicalMaterial,
  strataMat: THREE.MeshPhysicalMaterial,
  bottomMat: THREE.MeshStandardMaterial,
  rosewoodMat: THREE.MeshStandardMaterial,
  goldMat: THREE.MeshStandardMaterial
): THREE.Group {
  const root = new THREE.Group();

  // Dark Rosewood Base Platform
  const woodBase = new THREE.Mesh(new THREE.BoxGeometry(2.85, 0.24, 2.35), rosewoodMat);
  woodBase.position.y = 0.12;
  woodBase.castShadow = true;
  woodBase.receiveShadow = true;
  root.add(woodBase);

  // Iconic Gilded Bronze 4-Footed Imperial Display Cradle (台北故宫肉形石鎏金镂空四足金座!)
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.14, 0.34, 12), goldMat);
      foot.position.set(sx * 1.06, 0.38, sz * 0.84);
      foot.castShadow = true;
      root.add(foot);
    }
  }
  const goldTray = new THREE.Mesh(new THREE.BoxGeometry(2.42, 0.14, 1.98), goldMat);
  goldTray.position.y = 0.56;
  goldTray.castShadow = true;
  root.add(goldTray);

  // Openwork gilded corner collar rim cradling the stone base
  const rimH = 0.22;
  for (const sz of [-1, 1]) {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(2.44, rimH, 0.08), goldMat);
    bar.position.set(0, 0.68, sz * 0.96);
    root.add(bar);
  }
  for (const sx of [-1, 1]) {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.08, rimH, 1.98), goldMat);
    bar.position.set(sx * 1.18, 0.68, 0);
    root.add(bar);
  }

  // Sculpted Organic Rounded-Cuboid Pork-Belly Agate Block (天然五花肉块形态，无极点拉伸)
  const w = 2.18;
  const h = 1.98;
  const d = 1.78;
  const geom = new THREE.BoxGeometry(w, h, d, 32, 32, 32);
  const pos = geom.attributes.position;

  for (let i = 0; i < pos.count; i++) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    const nx = x / (w * 0.5);
    const ny = y / (h * 0.5);
    const nz = z / (d * 0.5);

    // Superellipsoid soft pillow rounding (p = 4.0 keeps square pork-cut silhouette with plump braised edges)
    const p = 4.0;
    const lp = Math.pow(Math.abs(nx), p) + Math.pow(Math.abs(ny), p) + Math.pow(Math.abs(nz), p);
    const scale = lp > 1e-6 ? 1.0 / Math.pow(lp, 1.0 / p) : 1.0;

    x *= scale;
    y *= scale;
    z *= scale;

    // Natural braised pork-belly organic contour: slightly plumper upper-mid fat, gently domed top skin, slight natural taper at base
    const topDome = ny > 0 ? 0.14 * Math.pow(ny, 1.6) * (1 - 0.35 * (nx * nx + nz * nz)) : 0;
    const bellySwell = 1.0 + 0.06 * Math.sin((ny + 0.3) * Math.PI * 0.7);
    const stoneOrganic =
      0.045 * Math.sin(nx * 2.8 + ny * 2.1) +
      0.032 * Math.cos(nz * 3.1 - ny * 1.9) +
      0.02 * Math.sin((nx + nz) * 4.5);

    // Slightly narrower bottom to sit snugly inside the gilded tray
    const baseTaper = ny < -0.25 ? 1.0 - (-0.25 - ny) * 0.12 : 1.0;

    pos.setXYZ(
      i,
      x * bellySwell * baseTaper + stoneOrganic * 0.65,
      y + topDome + stoneOrganic * 0.4,
      z * bellySwell * baseTaper + stoneOrganic * 0.55
    );
  }
  geom.computeVertexNormals();

  // 6-face material order in Three.js BoxGeometry: [+X, -X, +Y (Top Pork Rind!), -Y (Base), +Z, -Z]
  const porkMesh = new THREE.Mesh(geom, [strataMat, strataMat, rindMat, bottomMat, strataMat, strataMat]);
  porkMesh.position.y = 0.64 + h * 0.5;
  porkMesh.castShadow = true;
  porkMesh.receiveShadow = true;
  root.add(porkMesh);

  return root;
}

// 3. Build Mao Gong Ding Bronze Cauldron (毛公鼎 · 双立耳三蹄足 + 内壁西周金文铭文)
function buildMaoGongDing(
  bronzeExtMat: THREE.MeshStandardMaterial,
  bronzeInMat: THREE.MeshStandardMaterial,
  rosewoodMat: THREE.MeshStandardMaterial
): THREE.Group {
  const root = new THREE.Group();

  // Circular Rosewood Plinth
  const plinth = new THREE.Mesh(new THREE.CylinderGeometry(1.42, 1.54, 0.24, 48), rosewoodMat);
  plinth.position.y = 0.12;
  plinth.castShadow = true;
  plinth.receiveShadow = true;
  root.add(plinth);

  const bowlY = 0.88;

  // Exterior Heavy Deep Hemispherical Bronze Cauldron Body (深腹圜底 + 宽厚口沿)
  const extPts = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.55, 0.06),
    new THREE.Vector2(1.04, 0.28),
    new THREE.Vector2(1.26, 0.65),
    new THREE.Vector2(1.28, 1.02),
    new THREE.Vector2(1.22, 1.32),
    new THREE.Vector2(1.36, 1.42), // thick everted bronze rim
    new THREE.Vector2(1.36, 1.52),
    new THREE.Vector2(1.16, 1.52),
  ];
  const extBowl = new THREE.Mesh(new THREE.LatheGeometry(extPts, 64), bronzeExtMat);
  extBowl.position.y = bowlY;
  extBowl.castShadow = true;
  extBowl.receiveShadow = true;
  root.add(extBowl);

  // Inner Bowl Wall carrying the famous 500-Character Western Zhou Bronze Inscription (毛公鼎内壁金文铭文!)
  const inPts = [
    new THREE.Vector2(1.16, 1.51),
    new THREE.Vector2(1.14, 1.24),
    new THREE.Vector2(1.16, 0.86),
    new THREE.Vector2(0.95, 0.42),
    new THREE.Vector2(0.52, 0.17),
    new THREE.Vector2(0.0, 0.12),
  ];
  const inBowl = new THREE.Mesh(new THREE.LatheGeometry(inPts, 64), bronzeInMat);
  inBowl.position.y = bowlY;
  inBowl.receiveShadow = true;
  root.add(inBowl);

  // Two Massive Upright Square-Arched Rim Handles (双立耳，居中立于宽厚口沿上)
  for (const s of [-1, 1]) {
    const ear = new THREE.Group();
    const earW = 0.54;
    const earH = 0.52;
    const thick = 0.12;
    const topBar = new THREE.Mesh(new THREE.BoxGeometry(thick, 0.13, earW), bronzeExtMat);
    topBar.position.y = earH;
    ear.add(topBar);
    for (const sz of [-1, 1]) {
      const post = new THREE.Mesh(new THREE.BoxGeometry(thick, earH, 0.13), bronzeExtMat);
      post.position.set(0, earH * 0.5, sz * (earW * 0.5 - 0.065));
      post.castShadow = true;
      ear.add(post);
    }
    ear.position.set(s * 1.26, bowlY + 1.5, 0);
    root.add(ear);
  }

  // Exact piecewise-linear outer-belly elevation helper so leg tops conform cleanly to the bowl exterior without clipping inside
  const evalBowlExtY = (r: number): number => {
    for (let k = 0; k < 5; k++) {
      const p0 = extPts[k];
      const p1 = extPts[k + 1];
      if (r <= p1.x) {
        const t = Math.max(0, Math.min(1, (r - p0.x) / Math.max(1e-4, p1.x - p0.x)));
        return bowlY + p0.y + (p1.y - p0.y) * t;
      }
    }
    return bowlY + 1.02;
  };
  const evalBowlInY = (r: number): number => {
    // inPts runs top->bottom; search from bottom (index 5) upward
    for (let k = inPts.length - 1; k > 0; k--) {
      const p0 = inPts[k];
      const p1 = inPts[k - 1];
      if (r <= p1.x) {
        const t = Math.max(0, Math.min(1, (r - p0.x) / Math.max(1e-4, p1.x - p0.x)));
        return bowlY + p0.y + (p1.y - p0.y) * t;
      }
    }
    return bowlY + 1.45;
  };

  // Three Robust Western Zhou Hoof-Shaped Cabriole Legs (三蹄足 · 严格裁剪于鼎腹外壁夹层，绝不穿模入鼎内)
  const legPts = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.21, 0.0), // flat hoof resting flush on plinth y=0.24
    new THREE.Vector2(0.2, 0.14),
    new THREE.Vector2(0.14, 0.36),
    new THREE.Vector2(0.17, 0.64),
    new THREE.Vector2(0.24, 0.92),
    new THREE.Vector2(0.22, 1.12),
    new THREE.Vector2(0.0, 1.14),
  ];
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + Math.PI / 6;
    const legGeom = new THREE.LatheGeometry(legPts, 24);
    const mat4 = new THREE.Matrix4()
      .makeTranslation(Math.cos(a) * 0.9, 0.24, Math.sin(a) * 0.9)
      .multiply(new THREE.Matrix4().makeRotationX(Math.sin(a) * 0.08))
      .multiply(new THREE.Matrix4().makeRotationZ(-Math.cos(a) * 0.08));
    legGeom.applyMatrix4(mat4);

    // Clamp every vertex strictly below inner bowl wall (zero interior clipping) while bonding cleanly to exterior belly
    const pos = legGeom.attributes.position;
    for (let vi = 0; vi < pos.count; vi++) {
      const vx = pos.getX(vi);
      const vy = pos.getY(vi);
      const vz = pos.getZ(vi);
      const r = Math.hypot(vx, vz);
      const maxSafeY = Math.min(evalBowlExtY(r) + 0.035, evalBowlInY(r) - 0.06);
      const clampedY = Math.max(0.24, Math.min(vy, maxSafeY));
      pos.setY(vi, clampedY);
    }
    legGeom.computeVertexNormals();

    const leg = new THREE.Mesh(legGeom, bronzeExtMat);
    leg.castShadow = true;
    leg.receiveShadow = true;
    root.add(leg);
  }

  return root;
}

// 4. Build Ming Blue-and-White Porcelain Meiping Vase (明永乐青花缠枝莲纹梅瓶)
function buildBlueWhiteMeiping(
  porcelainMat: THREE.MeshPhysicalMaterial,
  innerGlazeMat: THREE.MeshPhysicalMaterial,
  rosewoodMat: THREE.MeshStandardMaterial
): THREE.Group {
  const root = new THREE.Group();

  // Carved Dark Rosewood Stand
  const stand = new THREE.Mesh(new THREE.CylinderGeometry(0.76, 0.88, 0.24, 40), rosewoodMat);
  stand.position.y = 0.12;
  stand.castShadow = true;
  stand.receiveShadow = true;
  root.add(stand);

  // Classic Ming Yongle High-Shouldered Slender-Waisted Meiping Profile (丰肩敛腰梅瓶曲线)
  const pts = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.56, 0.0),
    new THREE.Vector2(0.58, 0.14),
    new THREE.Vector2(0.54, 0.42),
    new THREE.Vector2(0.62, 0.92),
    new THREE.Vector2(0.84, 1.56),
    new THREE.Vector2(1.06, 2.15), // full proud shoulder
    new THREE.Vector2(1.04, 2.52),
    new THREE.Vector2(0.78, 2.86),
    new THREE.Vector2(0.32, 3.04), // narrow short neck
    new THREE.Vector2(0.28, 3.22),
    new THREE.Vector2(0.36, 3.32), // rolled lip
    new THREE.Vector2(0.32, 3.36),
    new THREE.Vector2(0.23, 3.28),
  ];
  const vaseGeom = new THREE.LatheGeometry(pts, 88);
  // Flip V coordinate so canvas top (shoulder Ruyi collar) sits at the top of the vase!
  const uv = vaseGeom.attributes.uv;
  for (let i = 0; i < uv.count; i++) {
    uv.setY(i, 1 - uv.getY(i));
  }
  uv.needsUpdate = true;

  const vase = new THREE.Mesh(vaseGeom, porcelainMat);
  vase.position.y = 0.24;
  vase.castShadow = true;
  vase.receiveShadow = true;
  root.add(vase);

  // Inner glazed throat cap
  const throat = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.18, 0.45, 32, 1, true), innerGlazeMat);
  throat.position.y = 3.32;
  root.add(throat);

  return root;
}

// Module-level GLB buffer cache so switching between treasures & showcase is instant
const glbBufferCache = new Map<string, ArrayBuffer>();

async function fetchTreasureGlbBuffer(url: string): Promise<ArrayBuffer> {
  const cached = glbBufferCache.get(url);
  if (cached) return cached;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const ct = (resp.headers.get("content-type") || "").toLowerCase();
  if (ct.includes("text/html")) throw new Error("HTML fallback instead of GLB");
  const buf = await resp.arrayBuffer();
  // Verify glTF binary magic header "glTF" (0x46546C67)
  if (buf.byteLength < 12 || new DataView(buf).getUint32(0, true) !== 0x46546c67) {
    throw new Error("Invalid GLB binary header");
  }
  glbBufferCache.set(url, buf);
  return buf;
}

function parseEnhancedTreasureGlb(
  buf: ArrayBuffer,
  targetHeight: number,
  aniso: number,
  preset: "jade" | "agate",
  initialRotY: number,
  backlightBoost: boolean
): Promise<THREE.Group> {
  return new Promise((resolve, reject) => {
    const loader = new GLTFLoader();
    loader.parse(
      buf,
      "",
      (gltf) => {
        const wrapper = new THREE.Group();
        const root = gltf.scene;
        const box = new THREE.Box3().setFromObject(root);
        const size = new THREE.Vector3();
        const center = new THREE.Vector3();
        box.getSize(size);
        box.getCenter(center);

        const sc = targetHeight / Math.max(size.y, 0.01);
        root.scale.setScalar(sc);
        root.position.set(-center.x * sc, -box.min.y * sc, -center.z * sc);

        root.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            const mesh = child as THREE.Mesh;
            mesh.castShadow = true;
            mesh.receiveShadow = true;
            // Hunyuan3D-2 GLBs omit vertex NORMAL attribute; compute smooth normals so PBR lighting & map colors render vividly!
            if (!mesh.geometry.getAttribute("normal")) {
              mesh.geometry.computeVertexNormals();
            }
            const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
            for (const rawMat of mats) {
              const mat = rawMat as THREE.MeshStandardMaterial;
              if (!mat) continue;
              mat.flatShading = false;
              mat.color = new THREE.Color(0xffffff);
              if (mat.map) {
                mat.map.anisotropy = aniso;
                mat.map.colorSpace = THREE.SRGBColorSpace;
                mat.map.needsUpdate = true;
                mat.emissive = new THREE.Color(0xffffff);
                mat.emissiveMap = mat.map;
                mat.emissiveIntensity = backlightBoost ? 0.2 : 0.12;
              }
              mat.roughness = preset === "jade" ? 0.36 : 0.42;
              mat.metalness = preset === "jade" ? 0.04 : 0.12;
              mat.envMapIntensity = 0.45;
              mat.needsUpdate = true;
            }
          }
        });
        wrapper.add(root);
        wrapper.rotation.y = initialRotY;
        resolve(wrapper);
      },
      (err) => reject(err)
    );
  });
}

export const TreasureGalleryView: React.FC<TreasureGalleryViewProps> = ({ onPerf }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [selected, setSelected] = useState<TreasureId>("cabbage");
  const [lightMood, setLightMood] = useState<TreasureLightMood>("backlight");
  const [autoRotate, setAutoRotate] = useState(true);
  const [loadingMsg, setLoadingMsg] = useState("");

  const autoRotateRef = useRef(autoRotate);
  autoRotateRef.current = autoRotate;
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  const activeMeta = TREASURE_CATALOG.find((x) => x.id === selected) || TREASURE_CATALOG[0];

  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;
    let disposed = false;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "default" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    el.appendChild(renderer.domElement);

    const aniso = Math.min(16, renderer.capabilities.getMaxAnisotropy());
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(lightMood === "warm" ? 0x120b09 : 0x09080d);
    scene.fog = new THREE.FogExp2(lightMood === "warm" ? 0x120b09 : 0x09080d, 0.032);

    // Subtle Studio PMREM Environment for natural jade, glaze & bronze reflections
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    envScene.background = new THREE.Color(0x141219);
    const softPanel1 = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 14),
      new THREE.MeshBasicMaterial({ color: 0xfff6e5, side: THREE.DoubleSide })
    );
    softPanel1.position.set(6, 9, 8);
    softPanel1.lookAt(0, 0, 0);
    envScene.add(softPanel1);
    const softPanel2 = new THREE.Mesh(
      new THREE.PlaneGeometry(12, 12),
      new THREE.MeshBasicMaterial({
        color: lightMood === "backlight" ? 0xb8f5d0 : 0xdbeafe,
        side: THREE.DoubleSide,
      })
    );
    softPanel2.position.set(-7, 5, -7);
    softPanel2.lookAt(0, 0, 0);
    envScene.add(softPanel2);
    const envRT = pmrem.fromScene(envScene, 0.04);
    scene.environment = envRT.texture;
    pmrem.dispose();

    const meta = TREASURE_CATALOG.find((x) => x.id === selected) || TREASURE_CATALOG[0];
    const camera = new THREE.PerspectiveCamera(42, el.clientWidth / el.clientHeight, 0.1, 120);
    camera.position.set(...meta.defaultCam);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.065;
    controls.target.set(...meta.defaultTarget);
    controls.minDistance = 1.45;
    controls.maxDistance = 18;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.autoRotate = autoRotateRef.current;
    controls.autoRotateSpeed = 1.1;
    controlsRef.current = controls;

    // Museum Showcase Lighting Rig (Balanced Front Key + Rim Backlight so real textures shine in full color)
    const hemi = new THREE.HemisphereLight(0xfff6e8, 0x2a1d1f, lightMood === "warm" ? 0.95 : 0.88);
    scene.add(hemi);

    const frontKey = new THREE.DirectionalLight(lightMood === "warm" ? 0xffe2b8 : 0xfffaf2, 1.55);
    frontKey.position.set(2.5, 4.8, 6.5);
    scene.add(frontKey);

    const keySpot = new THREE.SpotLight(
      lightMood === "warm" ? 0xffd79c : 0xfff8ec,
      lightMood === "spotlight" ? 56 : 40,
      26,
      Math.PI * 0.3,
      0.55,
      1.35
    );
    keySpot.position.set(4.5, 9.5, 5.2);
    keySpot.castShadow = true;
    keySpot.shadow.mapSize.set(1024, 1024);
    keySpot.shadow.bias = -0.0004;
    scene.add(keySpot);

    // Jade/Agate Translucent Rim Backlight (玉石透光背光!)
    const rimLight = new THREE.PointLight(
      lightMood === "backlight" ? 0xdfffe8 : lightMood === "warm" ? 0xffb35c : 0xcbd5ff,
      lightMood === "backlight" ? 30 : 14,
      18,
      1.5
    );
    rimLight.position.set(-2.8, 3.2, -3.4);
    scene.add(rimLight);

    // Soft Fill Light so shadow sides remain readable
    const fillLight = new THREE.DirectionalLight(lightMood === "warm" ? 0xffc680 : 0xe2eeff, 0.85);
    fillLight.position.set(-5, 3, 4);
    scene.add(fillLight);

    // Build Procedural PBR Materials
    const velvetPbr = makeMuseumVelvetPbr(aniso);
    const rosewoodPbr = makeRosewoodStandPbr(aniso);
    const jadeLeafPbr = makeJadeiteLeafPbr(aniso);
    const dongpoRindPbr = makeDongpoRindPbr(aniso);
    const dongpoStrataPbr = makeDongpoStrataPbr(aniso);
    const porcelainPbr = makeBlueWhitePorcelainPbr(aniso);
    const bronzeExtPbr = makeBronzeDingPbr(aniso);
    const bronzeInPbr = makeBronzeInscriptionPbr(aniso);

    const velvetMat = new THREE.MeshStandardMaterial({
      map: velvetPbr.map,
      normalMap: velvetPbr.normalMap,
      normalScale: new THREE.Vector2(0.8, 0.8),
      roughness: 0.94,
      metalness: 0.0,
      envMapIntensity: 0.14,
    });
    const rosewoodMat = new THREE.MeshStandardMaterial({
      map: rosewoodPbr.map,
      normalMap: rosewoodPbr.normalMap,
      normalScale: new THREE.Vector2(0.75, 0.75),
      roughness: 0.56,
      metalness: 0.04,
      envMapIntensity: 0.32,
    });
    const goldMat = new THREE.MeshStandardMaterial({
      color: 0xdca528,
      roughness: 0.32,
      metalness: 0.86,
      envMapIntensity: 0.85,
    });

    // Jadeite Cabbage Materials (真实翡翠折射率 ior=1.66 + 半透明玉质感)
    const jadeLeafMat = new THREE.MeshPhysicalMaterial({
      map: jadeLeafPbr.map,
      normalMap: jadeLeafPbr.normalMap,
      normalScale: new THREE.Vector2(1.15, 1.15),
      roughnessMap: jadeLeafPbr.roughnessMap,
      roughness: 0.88,
      metalness: 0.0,
      ior: 1.66,
      transmission: lightMood === "backlight" ? 0.28 : 0.16,
      thickness: 1.2,
      attenuationColor: new THREE.Color(0x34d399),
      attenuationDistance: 1.4,
      clearcoat: 0.42,
      clearcoatRoughness: 0.22,
      envMapIntensity: 0.55,
      side: THREE.DoubleSide,
    });
    const jadeRootMat = new THREE.MeshPhysicalMaterial({
      color: 0xf1f5ec,
      roughness: 0.24,
      metalness: 0.0,
      ior: 1.66,
      transmission: lightMood === "backlight" ? 0.24 : 0.12,
      thickness: 1.6,
      clearcoat: 0.38,
      clearcoatRoughness: 0.24,
      envMapIntensity: 0.5,
    });
    const insectMat = new THREE.MeshPhysicalMaterial({
      color: 0x157a3f,
      roughness: 0.22,
      metalness: 0.02,
      ior: 1.66,
      clearcoat: 0.5,
      clearcoatRoughness: 0.18,
    });

    // Dongpo Pork Stone Materials (天然玛瑙碧石 ior=1.54 + 酱红卤皮毛孔法线)
    const dongpoRindMat = new THREE.MeshPhysicalMaterial({
      map: dongpoRindPbr.map,
      normalMap: dongpoRindPbr.normalMap,
      normalScale: new THREE.Vector2(1.5, 1.5),
      roughnessMap: dongpoRindPbr.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      ior: 1.54,
      clearcoat: 0.52,
      clearcoatRoughness: 0.26,
      envMapIntensity: 0.5,
    });
    const dongpoStrataMat = new THREE.MeshPhysicalMaterial({
      map: dongpoStrataPbr.map,
      normalMap: dongpoStrataPbr.normalMap,
      normalScale: new THREE.Vector2(1.25, 1.25),
      roughnessMap: dongpoStrataPbr.roughnessMap,
      roughness: 1.0,
      metalness: 0.0,
      ior: 1.54,
      transmission: lightMood === "backlight" ? 0.12 : 0.05,
      thickness: 1.4,
      attenuationColor: new THREE.Color(0xf6c98e),
      clearcoat: 0.36,
      clearcoatRoughness: 0.32,
      envMapIntensity: 0.44,
    });
    const dongpoBottomMat = new THREE.MeshStandardMaterial({
      color: 0x6c5d4c,
      roughness: 0.9,
      metalness: 0.0,
    });

    // Ming Porcelain Material
    const porcelainMat = new THREE.MeshPhysicalMaterial({
      map: porcelainPbr.map,
      normalMap: porcelainPbr.normalMap,
      normalScale: new THREE.Vector2(0.45, 0.45),
      roughness: 0.16,
      metalness: 0.0,
      clearcoat: 0.88,
      clearcoatRoughness: 0.08,
      envMapIntensity: 0.72,
    });
    const innerGlazeMat = new THREE.MeshPhysicalMaterial({
      color: 0xebeae2,
      roughness: 0.18,
      clearcoat: 0.8,
      side: THREE.BackSide,
    });

    // Western Zhou Bronze Materials
    const bronzeExtMat = new THREE.MeshStandardMaterial({
      map: bronzeExtPbr.map,
      normalMap: bronzeExtPbr.normalMap,
      normalScale: new THREE.Vector2(1.45, 1.45),
      roughnessMap: bronzeExtPbr.roughnessMap,
      roughness: 1.0,
      metalness: 0.62,
      envMapIntensity: 0.52,
    });
    const bronzeInMat = new THREE.MeshStandardMaterial({
      map: bronzeInPbr.map,
      normalMap: bronzeInPbr.normalMap,
      normalScale: new THREE.Vector2(1.35, 1.35),
      roughness: 0.78,
      metalness: 0.55,
      envMapIntensity: 0.4,
      side: THREE.DoubleSide,
    });

    // Museum Showcase Pedestal Table
    const isShowcase = selected === "showcase";
    const tableGeom = isShowcase
      ? new THREE.BoxGeometry(12.8, 0.5, 4.4)
      : new THREE.CylinderGeometry(2.6, 2.85, 0.46, 64);
    const table = new THREE.Mesh(tableGeom, velvetMat);
    table.position.y = -0.23;
    table.receiveShadow = true;
    scene.add(table);

    // Subtle gilded brass trim ring around the exhibition table
    if (!isShowcase) {
      const brassRing = new THREE.Mesh(new THREE.TorusGeometry(2.62, 0.028, 12, 72), goldMat);
      brassRing.rotation.x = Math.PI / 2;
      brassRing.position.y = -0.01;
      scene.add(brassRing);
    } else {
      const brassBorder = new THREE.Mesh(new THREE.BoxGeometry(12.9, 0.06, 4.5), goldMat);
      brassBorder.position.y = -0.02;
      scene.add(brassBorder);
    }

    // Dark Museum Gallery Floor below pedestal
    const floor = new THREE.Mesh(
      new THREE.PlaneGeometry(80, 80),
      new THREE.MeshStandardMaterial({ color: 0x0b0a10, roughness: 0.9, metalness: 0.05 })
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.46;
    floor.receiveShadow = true;
    scene.add(floor);

    // Add Active Treasure(s) — Photorealistic Museum-Photo Hunyuan3D-2 GLBs for Jadeite Cabbage & Meat-Shaped Stone!
    const treasureContainer = new THREE.Group();
    scene.add(treasureContainer);

    const mountPhotoGlbOrFallback = (
      url: string,
      targetHeight: number,
      preset: "jade" | "agate",
      initialRotY: number,
      posX: number,
      buildFallback: () => THREE.Group
    ) => {
      setLoadingMsg("正在加载台北故宫实景重建 3D 文物 (4.2万面)…");
      fetchTreasureGlbBuffer(url)
        .then((buf) =>
          parseEnhancedTreasureGlb(buf, targetHeight, aniso, preset, initialRotY, lightMood === "backlight")
        )
        .then((glbGroup) => {
          if (disposed) return;
          glbGroup.position.set(posX, 0, 0);
          treasureContainer.add(glbGroup);
          setLoadingMsg("");
        })
        .catch(() => {
          if (disposed) return;
          const fb = buildFallback();
          fb.position.set(posX, 0, 0);
          treasureContainer.add(fb);
          setLoadingMsg("");
        });
    };

    setLoadingMsg("");
    if (selected === "cabbage") {
      mountPhotoGlbOrFallback("/precomputed/treasures/jadeite_cabbage.glb", 3.05, "jade", -Math.PI * 0.42, 0, () =>
        buildJadeiteCabbage(jadeLeafMat, jadeRootMat, insectMat, rosewoodMat, goldMat)
      );
    } else if (selected === "dongpo") {
      mountPhotoGlbOrFallback("/precomputed/treasures/meat_shaped_stone.glb", 2.38, "agate", 0, 0, () =>
        buildDongpoPorkStone(dongpoRindMat, dongpoStrataMat, dongpoBottomMat, rosewoodMat, goldMat)
      );
    } else if (selected === "ding") {
      treasureContainer.add(buildMaoGongDing(bronzeExtMat, bronzeInMat, rosewoodMat));
    } else if (selected === "meiping") {
      treasureContainer.add(buildBlueWhiteMeiping(porcelainMat, innerGlazeMat, rosewoodMat));
    } else {
      mountPhotoGlbOrFallback(
        "/precomputed/treasures/jadeite_cabbage.glb",
        3.0,
        "jade",
        -Math.PI * 0.42,
        -4.35,
        () => buildJadeiteCabbage(jadeLeafMat, jadeRootMat, insectMat, rosewoodMat, goldMat)
      );
      mountPhotoGlbOrFallback("/precomputed/treasures/meat_shaped_stone.glb", 2.25, "agate", 0, -1.45, () =>
        buildDongpoPorkStone(dongpoRindMat, dongpoStrataMat, dongpoBottomMat, rosewoodMat, goldMat)
      );

      const ding = buildMaoGongDing(bronzeExtMat, bronzeInMat, rosewoodMat);
      ding.position.set(1.55, 0, 0);
      treasureContainer.add(ding);

      const vase = buildBlueWhiteMeiping(porcelainMat, innerGlazeMat, rosewoodMat);
      vase.position.set(4.55, 0, 0);
      treasureContainer.add(vase);
    }

    const onResize = () => {
      if (!el) return;
      camera.aspect = el.clientWidth / el.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(el.clientWidth, el.clientHeight);
    };
    window.addEventListener("resize", onResize);

    // 24 FPS cinema frame cap to keep CPU/GPU cool and power-efficient
    const FRAME_INTERVAL_MS = 1000 / 24;
    let rafId = 0;
    let lastFrame = performance.now();
    let fpsFrames = 0;
    let fpsClock = lastFrame;

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      if (document.hidden) return;
      const elapsed = now - lastFrame;
      if (elapsed < FRAME_INTERVAL_MS - 1) return;
      lastFrame = now - (elapsed % FRAME_INTERVAL_MS);

      controls.autoRotate = autoRotateRef.current;
      controls.update();
      renderer.render(scene, camera);

      fpsFrames++;
      if (now - fpsClock >= 500) {
        const fps = Math.round((fpsFrames * 1000) / (now - fpsClock));
        fpsFrames = 0;
        fpsClock = now;
        onPerf({
          fps,
          primitives: `${(renderer.info.render.triangles / 1000).toFixed(1)}K tris`,
          drawCalls: renderer.info.render.calls,
          vramNote: "24 FPS 省电模式 · 实景 3D 重建",
        });
      }
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", onResize);
      envRT.dispose();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, [selected, lightMood, onPerf]);

  const moveCamera = (pos: [number, number, number], target: [number, number, number]) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    cam.position.set(...pos);
    ctrl.target.set(...target);
    ctrl.update();
  };

  return (
    <div className="viewport-full">
      <div ref={mountRef} className="viewport-full" />

      {loadingMsg && (
        <div className="loading-veil">
          <div style={{ textAlign: "center" }}>
            <div className="spinner" />
            <div style={{ fontSize: 13, color: "#fef08a", fontWeight: 600 }}>{loadingMsg}</div>
          </div>
        </div>
      )}

      {/* Left Gallery Selector Panel */}
      <aside className="side-panel side-left glass-hud">
        <div className="panel-header">
          <span style={{ color: "#6ee7b7", display: "flex", alignItems: "center", gap: 6 }}>
            <Gem size={15} /> 国宝珍玩 3D 鉴赏馆
          </span>
          <span className="mono" style={{ fontSize: 10, color: "#fde047" }}>
            物理玉石 / 釉瓷 PBR
          </span>
        </div>

        <div className="panel-body">
          <div>
            <div className="sec-title">
              <span>选择镇馆之宝 · Imperial Treasures</span>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {TREASURE_CATALOG.map((item) => (
                <button
                  key={item.id}
                  className={`card-btn ${selected === item.id ? "selected" : ""}`}
                  onClick={() => setSelected(item.id)}
                >
                  <div className="serif" style={{ fontSize: 13.5, fontWeight: 700, color: "#fef08a" }}>
                    {item.title}
                  </div>
                  <div style={{ fontSize: 10.5, color: "#94a3b8", marginTop: 2 }}>{item.subtitle}</div>
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="sec-title">
              <span>博物展柜打光 · Museum Lighting</span>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 5 }}>
              <button
                className={`chip-btn ${lightMood === "backlight" ? "on" : ""}`}
                onClick={() => setLightMood("backlight")}
              >
                <Sparkles size={12} /> 玉石透光
              </button>
              <button
                className={`chip-btn ${lightMood === "spotlight" ? "on" : ""}`}
                onClick={() => setLightMood("spotlight")}
              >
                <Sun size={12} /> 博物聚光
              </button>
              <button
                className={`chip-btn ${lightMood === "warm" ? "on" : ""}`}
                onClick={() => setLightMood("warm")}
              >
                <Lamp size={12} /> 宫廷暖鉴
              </button>
            </div>
          </div>

          <div>
            <div className="sec-title">
              <span>鉴赏机位 · Inspection Controls</span>
            </div>
            <div className="chip-grid">
              <button
                className="chip-btn"
                onClick={() => moveCamera(activeMeta.closeupCam, activeMeta.closeupTarget)}
              >
                <ZoomIn size={12} /> {activeMeta.closeupLabel}
              </button>
              <button
                className="chip-btn"
                onClick={() => moveCamera(activeMeta.defaultCam, activeMeta.defaultTarget)}
              >
                <Eye size={12} /> 复位标准视角
              </button>
            </div>
            <button
              className={`chip-btn ${autoRotate ? "on" : ""}`}
              style={{ width: "100%", marginTop: 6 }}
              onClick={() => setAutoRotate((v) => !v)}
            >
              <RotateCw size={12} /> {autoRotate ? "展台自动缓转：开启" : "展台自动缓转：已暂停"}
            </button>
          </div>
        </div>
      </aside>

      {/* Right Cultural Artifact Placard */}
      <aside className="side-panel side-right glass-hud" style={{ bottom: "auto", maxHeight: "calc(100vh - 104px)" }}>
        <div className="panel-header">
          <span className="serif" style={{ color: "#fef08a", fontSize: 14 }}>
            文物铭牌 · {activeMeta.title}
          </span>
          <span className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
            360° 实时渲染
          </span>
        </div>
        <div className="panel-body">
          <div className="kpi-row">
            <div className="kpi-box">
              <div className="kpi-lbl">年代 · Dynasty</div>
              <div style={{ fontSize: 12.5, fontWeight: 700, color: "#fde047", marginTop: 3 }}>
                {activeMeta.dynasty}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-lbl">材质 · Craft</div>
              <div style={{ fontSize: 11.5, fontWeight: 600, color: "#6ee7b7", marginTop: 3 }}>
                {activeMeta.material}
              </div>
            </div>
          </div>

          <div className="info-box">
            <div style={{ color: "#fbbf24", fontWeight: 700, fontSize: 10.5, marginBottom: 4 }}>
              馆藏尺寸 · {activeMeta.dimensions}
            </div>
            <div style={{ color: "#e2e8f0", lineHeight: 1.65 }}>{activeMeta.highlight}</div>
          </div>

          <div className="info-box" style={{ fontSize: 10.5, color: "#94a3b8" }}>
            • <strong>翠玉白菜：</strong>台北故宫官方馆藏图 × Hunyuan3D-2 生成 4.2 万面实景贴图网格 + 翡翠 IOR 1.66 物理光泽
            <br />• <strong>东坡肉石：</strong>台北故宫官方馆藏图 × Hunyuan3D-2 生成 4.2 万面实景网格，真实还原卤皮毛孔、五花石纹与鎏金海浪座
            <br />• <strong>省电限帧：</strong>全站 3D 视图已切换为 <strong>24 FPS</strong> 电影级帧率上限（切后台自动休眠），大幅降低 GPU 功耗
          </div>
        </div>
      </aside>

      <div className="bottom-hint glass-hud">
        <span><span className="keycap">左键拖拽</span> 360° 细赏文物</span>
        <span><span className="keycap">滚轮缩放</span> 微距查看毛孔、叶脉与铭文</span>
        <span>推荐切换「玉石透光」细赏翠玉白菜与东坡肉石</span>
      </div>
    </div>
  );
};
