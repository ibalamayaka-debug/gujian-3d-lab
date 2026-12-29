import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Compass, Eye, Footprints, Mountain, Snowflake, Sparkles, Sun, Sunrise } from "lucide-react";
import type { GameMonument, LivePerfStats, WeatherMood } from "../types";
import {
  makeCarvedBalustradePbr,
  makeCarvedMarblePbr,
  makeCarvedPostPbr,
  makeCourtyardFlagstonePbr,
  makeDarkWoodPbr,
  makeDragonRampPbr,
  makeHexiPolychromePbr,
  makeImperialPlaqueTexture,
  makeImperialStairPbr,
  makeImperialTilePbr,
  makeLanternHaloTexture,
  makeLatticeDoorPbr,
  makePalaceLanternSilkPbr,
  makePalaceWallPbr,
  makeSmokeWispTexture,
  makeSnowFlurryTexture,
  makeSnowflakeTexture,
  makeStarDotTexture,
  makeVermilionTimberPbr,
} from "./palaceTextures";

interface GamePalaceViewProps {
  onPerf: (stats: LivePerfStats) => void;
}

// Continuous curved hip roof elevation (举折凹曲 + 飞檐翘角)
function evalHipRoofY(
  x: number,
  z: number,
  wx: number,
  wz: number,
  height: number,
  ridgeX: number
): number {
  const u = x / (wx * 0.5);
  const v = z / (wz * 0.5);
  const rxNorm = ridgeX / Math.max(wx, 0.01);
  const dxRidge = Math.max(0, Math.abs(u) - rxNorm) / Math.max(1 - rxNorm, 0.01);
  const s = Math.min(1, Math.max(dxRidge, Math.abs(v)));
  const cornerLift = 0.92 * Math.pow(Math.abs(u), 3.1) * Math.pow(Math.abs(v), 3.1);
  return height * Math.pow(1 - s, 1.38) + cornerLift;
}

// Raised tubular-tile (筒瓦) profile matching makeImperialTilePbr (0..0.44 concave pan, 0.44..1.0 raised tube peaking at 0.72)
function tileRibOffset(coord: number, pitch: number, depth = 0.085): number {
  const frac = (((coord / pitch) % 1) + 1) % 1;
  if (frac < 0.44) {
    return -depth * 0.18 * Math.sin((frac / 0.44) * Math.PI);
  }
  const t = (frac - 0.44) / 0.56;
  return depth * Math.pow(Math.sin(t * Math.PI), 0.75);
}

// Custom 4-Slope Corrugated Chinese Hip Roof Group (四坡顺水铺瓦 + 实体3D瓦垄起伏 + 垂脊 + 檐口瓦当)
function createCurvedHipRoofGroup(
  wx: number,
  wz: number,
  height: number,
  ridgeX: number,
  roofMat: THREE.MeshStandardMaterial,
  ridgeMat: THREE.MeshStandardMaterial,
  tilePitch = 0.56
): THREE.Group {
  const group = new THREE.Group();
  const halfW = wx * 0.5;
  const halfD = wz * 0.5;
  const halfR = ridgeX * 0.5;
  const tileLen = 0.56;
  const slopeLenFB = Math.hypot(halfD, height);
  const slopeLenLR = Math.hypot(halfW - halfR, height);

  // Helper to build one trapezoidal/triangular slope mesh with downhill-aligned UVs & 3D tile ribs
  const buildSlopeMesh = (
    segAlong: number,
    segDown: number,
    evalXZ: (a: number, s: number) => { x: number; z: number; tileCoord: number; slopeDist: number; edgeDist: number }
  ) => {
    const verts: number[] = [];
    const uvs: number[] = [];
    const indices: number[] = [];

    for (let j = 0; j <= segDown; j++) {
      const s = j / segDown; // 0 = ridge, 1 = eave
      for (let i = 0; i <= segAlong; i++) {
        const a = i / segAlong; // 0..1 across slope
        const { x, z, tileCoord, slopeDist, edgeDist } = evalXZ(a, s);
        const edgeFade = Math.min(1, edgeDist / 0.55) * Math.min(1, s / 0.08);
        const ribY = tileRibOffset(tileCoord, tilePitch, 0.09) * edgeFade;
        // Subtle horizontal tile-course stair step along slope
        const stepFrac = (((slopeDist / tileLen) % 1) + 1) % 1;
        const stepY = (1 - stepFrac) * 0.022 * edgeFade;
        const y = evalHipRoofY(x, z, wx, wz, height, ridgeX) + ribY + stepY;

        verts.push(x, y, z);
        // 16 tiles across UV=1 and 16 courses down UV=1 in makeImperialTilePbr
        uvs.push(tileCoord / (tilePitch * 16), slopeDist / (tileLen * 16));
      }
    }

    const rowStride = segAlong + 1;
    for (let j = 0; j < segDown; j++) {
      for (let i = 0; i < segAlong; i++) {
        const a = j * rowStride + i;
        const b = a + 1;
        const c = a + rowStride;
        const d = c + 1;
        indices.push(a, c, b, b, c, d);
      }
    }

    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
    geom.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
    geom.setIndex(indices);
    geom.computeVertexNormals();

    const mesh = new THREE.Mesh(geom, roofMat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  };

  const segFB = Math.min(260, Math.max(96, Math.round((wx / tilePitch) * 3.5)));
  const segLR = Math.min(160, Math.max(64, Math.round((wz / tilePitch) * 3.5)));
  const segDown = 14;

  // Front (+Z) & Back (-Z) slopes
  for (const sz of [1, -1]) {
    const mesh = buildSlopeMesh(segFB, segDown, (a, s) => {
      const spanX = halfR + (halfW - halfR) * s;
      const x = sz > 0 ? -spanX + a * 2 * spanX : spanX - a * 2 * spanX;
      const z = sz * halfD * s;
      const edgeDist = spanX - Math.abs(x);
      return { x, z, tileCoord: x, slopeDist: s * slopeLenFB, edgeDist };
    });
    group.add(mesh);
  }

  // Right (+X) & Left (-X) slopes
  for (const sx of [1, -1]) {
    const mesh = buildSlopeMesh(segLR, segDown, (a, s) => {
      const spanZ = Math.max(0.02, halfD * s);
      const z = sx > 0 ? spanZ - a * 2 * spanZ : -spanZ + a * 2 * spanZ;
      const x = sx * (halfR + (halfW - halfR) * s);
      const edgeDist = spanZ - Math.abs(z);
      return { x, z, tileCoord: z, slopeDist: s * slopeLenLR, edgeDist };
    });
    group.add(mesh);
  }

  // 4 Physical Curved Diagonal Hip Ridges (实体垂脊 / 戗脊)
  for (const sx of [-1, 1]) {
    for (const sz of [-1, 1]) {
      const pts: THREE.Vector3[] = [];
      for (let k = 0; k <= 16; k++) {
        const s = k / 16;
        const x = sx * (halfR + (halfW - halfR) * s);
        const z = sz * halfD * s;
        const y = evalHipRoofY(x, z, wx, wz, height, ridgeX) + 0.14;
        pts.push(new THREE.Vector3(x, y, z));
      }
      const curve = new THREE.CatmullRomCurve3(pts);
      const hipMesh = new THREE.Mesh(new THREE.TubeGeometry(curve, 18, 0.17, 7, false), ridgeMat);
      hipMesh.castShadow = true;
      group.add(hipMesh);
    }
  }

  // Instanced 3D Glazed Round Eave-End Tile Caps (檐口筒瓦勾头瓦当) around all 4 eaves
  const capData: Array<{ x: number; y: number; z: number; rotY: number }> = [];
  const startX = Math.floor((-halfW + 0.45) / tilePitch) * tilePitch + 0.72 * tilePitch;
  for (let x = startX; x <= halfW - 0.45; x += tilePitch) {
    for (const sz of [1, -1]) {
      const y = evalHipRoofY(x, sz * halfD, wx, wz, height, ridgeX) + 0.04;
      capData.push({ x, y, z: sz * (halfD + 0.04), rotY: sz > 0 ? 0 : Math.PI });
    }
  }
  const startZ = Math.floor((-halfD + 0.45) / tilePitch) * tilePitch + 0.72 * tilePitch;
  for (let z = startZ; z <= halfD - 0.45; z += tilePitch) {
    for (const sx of [1, -1]) {
      const y = evalHipRoofY(sx * halfW, z, wx, wz, height, ridgeX) + 0.04;
      capData.push({ x: sx * (halfW + 0.04), y, z, rotY: sx > 0 ? Math.PI / 2 : -Math.PI / 2 });
    }
  }

  const capGeom = new THREE.CylinderGeometry(0.145, 0.145, 0.22, 10);
  capGeom.rotateX(Math.PI / 2);
  const instCaps = new THREE.InstancedMesh(capGeom, ridgeMat, capData.length);
  const dummy = new THREE.Object3D();
  capData.forEach((c, i) => {
    dummy.position.set(c.x, c.y, c.z);
    dummy.rotation.set(0.28, c.rotY, 0);
    dummy.updateMatrix();
    instCaps.setMatrixAt(i, dummy.matrix);
  });
  group.add(instCaps);

  return group;
}

// Custom Curved Conical Corrugated Roof Group for Temple of Heaven (实体瓦垄攒尖顶 + 圆形檐口瓦当)
function createCurvedConeRoofGroup(
  rBot: number,
  rTop: number,
  height: number,
  roofMat: THREE.MeshStandardMaterial,
  ridgeMat: THREE.MeshStandardMaterial,
  numRibs = 96
): THREE.Group {
  const group = new THREE.Group();
  const segR = numRibs * 4;
  const segH = 14;
  const geom = new THREE.CylinderGeometry(rTop, rBot, height, segR, segH, true);
  geom.translate(0, height * 0.5, 0);
  const pos = geom.attributes.position;
  const uv = geom.attributes.uv;
  const slopeLen = Math.hypot(rBot - rTop, height);
  const tileRepeatsX = numRibs / 16;
  const tileRepeatsY = Math.max(0.5, slopeLen / (0.56 * 16));

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const t = y / Math.max(height, 0.01);
    const rOrig = Math.hypot(x, z);
    const curve = 1.0 - 0.17 * Math.sin(t * Math.PI);
    const eaveFlare = (1 - t) * (1 - t) * 0.48;
    const uOrig = uv.getX(i);
    const rib = tileRibOffset(uOrig * numRibs, 1.0, 0.085) * (0.4 + 0.6 * (1 - t));

    if (rOrig > 1e-4) {
      const rNew = rOrig * curve + rib * 0.65;
      pos.setX(i, (x / rOrig) * rNew);
      pos.setZ(i, (z / rOrig) * rNew);
    }
    pos.setY(i, y + eaveFlare + rib * 0.72);
    uv.setXY(i, uOrig * tileRepeatsX, (1 - t) * tileRepeatsY);
  }
  geom.computeVertexNormals();

  const coneMesh = new THREE.Mesh(geom, roofMat);
  coneMesh.castShadow = true;
  coneMesh.receiveShadow = true;
  group.add(coneMesh);

  // Instanced 3D Round Eave-End Tile Caps (圆形檐口瓦当)
  const capGeom = new THREE.CylinderGeometry(0.13, 0.13, 0.22, 10);
  capGeom.rotateX(Math.PI / 2);
  const instCaps = new THREE.InstancedMesh(capGeom, ridgeMat, numRibs);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < numRibs; i++) {
    // Match cylinder UV theta convention
    const u = (i + 0.72) / numRibs;
    const theta = u * Math.PI * 2;
    const rCap = rBot + 0.06;
    const cx = Math.sin(theta) * rCap;
    const cz = Math.cos(theta) * rCap;
    dummy.position.set(cx, 0.48, cz);
    dummy.rotation.set(0.26, theta, 0);
    dummy.updateMatrix();
    instCaps.setMatrixAt(i, dummy.matrix);
  }
  group.add(instCaps);

  return group;
}

// Handcrafted Multi-Part Hexagonal Imperial Silk Palace Lantern (精细六角红木宫灯 + 绢纱透光 + 流苏摆动 + 光晕)
function createDetailedPalaceLantern(
  silkMat: THREE.MeshStandardMaterial,
  woodMat: THREE.MeshStandardMaterial,
  goldMat: THREE.MeshStandardMaterial,
  tasselMat: THREE.MeshStandardMaterial,
  haloMat: THREE.SpriteMaterial,
  scale = 1.0
): { group: THREE.Group; tasselPivot: THREE.Group; halo: THREE.Sprite } {
  const group = new THREE.Group();

  // 1. Hanging silk cord & brass hook from the eave beam
  const cord = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.72, 6), tasselMat);
  cord.position.y = 0.88;
  group.add(cord);

  const hookRing = new THREE.Mesh(new THREE.TorusGeometry(0.08, 0.022, 8, 16), goldMat);
  hookRing.position.y = 0.56;
  group.add(hookRing);

  // 2. Carved Rosewood & Gold Hexagonal Upper Canopy with 6 Mini Upturned Eaves (六角灯盖翘檐)
  const topCap = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.54, 0.24, 6), woodMat);
  topCap.position.y = 0.42;
  group.add(topCap);

  const topTrim = new THREE.Mesh(new THREE.CylinderGeometry(0.56, 0.58, 0.055, 6), goldMat);
  topTrim.position.y = 0.31;
  group.add(topTrim);

  // 6 tiny decorative golden dragon-head eave tips around the canopy
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + Math.PI / 6;
    const tip = new THREE.Mesh(new THREE.ConeGeometry(0.045, 0.14, 5), goldMat);
    tip.position.set(Math.cos(a) * 0.57, 0.34, Math.sin(a) * 0.57);
    tip.rotation.z = -Math.cos(a) * 0.7;
    tip.rotation.x = Math.sin(a) * 0.7;
    group.add(tip);
  }

  // 3. Translucent Painted Silk Hexagonal Lantern Body (透光彩绘绢纱灯身)
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.39, 0.74, 6, 1, false), silkMat);
  body.position.y = -0.07;
  group.add(body);

  // 4. Lower Carved Rosewood Base & Gilded Collar (灯底雕座)
  const botTrim = new THREE.Mesh(new THREE.CylinderGeometry(0.43, 0.36, 0.08, 6), goldMat);
  botTrim.position.y = -0.46;
  group.add(botTrim);

  const botBowl = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.16, 0.15, 6), woodMat);
  botBowl.position.y = -0.56;
  group.add(botBowl);

  // 5. Swaying Crimson-Gold Silk Tassel Pivot (随风轻摆流苏穗子)
  const tasselPivot = new THREE.Group();
  tasselPivot.position.y = -0.63;
  const knot = new THREE.Mesh(new THREE.SphereGeometry(0.065, 10, 8), goldMat);
  tasselPivot.add(knot);
  const fringe = new THREE.Mesh(new THREE.ConeGeometry(0.095, 0.58, 10), tasselMat);
  fringe.position.y = -0.32;
  fringe.rotation.x = Math.PI;
  tasselPivot.add(fringe);
  group.add(tasselPivot);

  // 6. Soft Warm Volumetric Halo Sprite
  const halo = new THREE.Sprite(haloMat);
  halo.position.y = -0.06;
  halo.scale.set(2.9, 2.9, 1);
  group.add(halo);

  group.scale.setScalar(scale);
  return { group, tasselPivot, halo };
}

// Ornate Standing Palace Courtyard Lamp Post (汉白玉须弥座雕龙宫廷灯柱)
function createCourtyardLampPost(
  marbleMat: THREE.MeshStandardMaterial,
  woodMat: THREE.MeshStandardMaterial,
  goldMat: THREE.MeshStandardMaterial,
  silkMat: THREE.MeshStandardMaterial,
  tasselMat: THREE.MeshStandardMaterial,
  haloMat: THREE.SpriteMaterial
): { group: THREE.Group; tasselPivot: THREE.Group; halo: THREE.Sprite } {
  const g = new THREE.Group();
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.48, 0.62, 0.72, 8), marbleMat);
  base.position.y = 0.36;
  base.castShadow = true;
  g.add(base);

  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.18, 3.4, 12), woodMat);
  shaft.position.y = 2.4;
  shaft.castShadow = true;
  g.add(shaft);

  const arm = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.12, 1.05), goldMat);
  arm.position.set(0, 4.05, 0.42);
  g.add(arm);

  const lan = createDetailedPalaceLantern(silkMat, woodMat, goldMat, tasselMat, haloMat, 0.78);
  lan.group.position.set(0, 3.25, 0.88);
  g.add(lan.group);
  return { group: g, tasselPivot: lan.tasselPivot, halo: lan.halo };
}

// Create a BoxGeometry whose side-face UVs repeat uniformly at real-world scale (no stretched carved relief!)
function createCarvedRailingBox(
  w: number,
  h: number,
  d: number,
  mat: THREE.MeshStandardMaterial,
  baySpan = 3.6
): THREE.Mesh {
  const geom = new THREE.BoxGeometry(w, h, d);
  const uv = geom.attributes.uv;
  const pos = geom.attributes.position;
  const norm = geom.attributes.normal;
  for (let i = 0; i < pos.count; i++) {
    const nx = Math.abs(norm.getX(i));
    const ny = Math.abs(norm.getY(i));
    const uOrig = uv.getX(i);
    const vOrig = uv.getY(i);
    if (ny > 0.5) {
      // Top / bottom handrail cap
      uv.setXY(i, uOrig * Math.max(1, w / baySpan), vOrig * Math.max(1, d / baySpan));
    } else if (nx > 0.5) {
      // Left / right face (+X / -X): span is d
      uv.setXY(i, uOrig * Math.max(0.5, d / baySpan), vOrig);
    } else {
      // Front / back face (+Z / -Z): span is w
      uv.setXY(i, uOrig * Math.max(0.5, w / baySpan), vOrig);
    }
  }
  uv.needsUpdate = true;
  const mesh = new THREE.Mesh(geom, mat);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

interface PalaceMaterials {
  marble: THREE.MeshStandardMaterial;
  balustradePanel: THREE.MeshStandardMaterial;
  balustradePost: THREE.MeshStandardMaterial;
  stairStep: THREE.MeshStandardMaterial;
  dragonRamp: THREE.MeshStandardMaterial;
  vermilionPillar: THREE.MeshStandardMaterial;
  palaceWall: THREE.MeshStandardMaterial;
  darkWood: THREE.MeshStandardMaterial;
  goldRoof: THREE.MeshStandardMaterial;
  goldRidge: THREE.MeshStandardMaterial;
  azureRoof: THREE.MeshStandardMaterial;
  azureRidge: THREE.MeshStandardMaterial;
  hexi: THREE.MeshStandardMaterial;
  door: THREE.MeshStandardMaterial;
  goldMetal: THREE.MeshStandardMaterial;
  bronzeMat: THREE.MeshStandardMaterial;
  courtyard: THREE.MeshStandardMaterial;
  lanternSilk: THREE.MeshStandardMaterial;
  tasselMat: THREE.MeshStandardMaterial;
  haloMat: THREE.SpriteMaterial;
  smokeTex: THREE.CanvasTexture;
  pineMat: THREE.MeshStandardMaterial;
  barkMat: THREE.MeshStandardMaterial;
  plaqueTaihe: THREE.MeshStandardMaterial;
  plaqueQinian: THREE.MeshStandardMaterial;
}

interface SmokeWisp {
  sprite: THREE.Sprite;
  side: number;
  age: number;
  lifeSpeed: number;
  rotSpeed: number;
  swayPhase: number;
  baseScale: number;
  driftX: number;
  driftZ: number;
}

interface AnimatedRefs {
  tassels: THREE.Group[];
  halos: THREE.Sprite[];
  lanternLights: THREE.PointLight[];
  smokeWisps: SmokeWisp[];
}

function buildTaiheHallScene(root: THREE.Group, mats: PalaceMaterials, anim: AnimatedRefs) {
  const dummy = new THREE.Object3D();

  // 1. Grand 1024px Weathered Flagstone Courtyard
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(175, 175), mats.courtyard);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  root.add(ground);

  // Colored Imperial Ochre-Stone Avenue leading to the Staircase
  const axisWay = new THREE.Mesh(new THREE.BoxGeometry(7.2, 0.16, 60), mats.stairStep);
  axisWay.position.set(0, 0.08, 43);
  axisWay.receiveShadow = true;
  root.add(axisWay);

  // 2. Three-Tier White Marble Sumeru Terrace (三层汉白玉须弥座 + 栏板 + 莲花望柱 + 千龙吐水螭首)
  const tiers = [
    { w: 46, d: 28, h: 1.75, y: 0.875 },
    { w: 42, d: 24.4, h: 1.65, y: 2.575 },
    { w: 38, d: 20.8, h: 1.6, y: 4.2 },
  ];
  const postPositions: THREE.Vector3[] = [];
  const spoutPositions: Array<{ pos: THREE.Vector3; rotY: number }> = [];

  for (const t of tiers) {
    const base = new THREE.Mesh(new THREE.BoxGeometry(t.w, t.h, t.d), mats.marble);
    base.position.set(0, t.y, 0);
    base.castShadow = true;
    base.receiveShadow = true;
    root.add(base);

    // Carved stone cornice molding lip at top of each terrace
    const lip = new THREE.Mesh(new THREE.BoxGeometry(t.w + 0.45, 0.18, t.d + 0.45), mats.marble);
    lip.position.set(0, t.y + t.h * 0.5 - 0.05, 0);
    root.add(lip);

    const topY = t.y + t.h * 0.5;
    const hw = t.w * 0.5 - 0.32;
    const hd = t.d * 0.5 - 0.32;

    // Rough Carved Ancient Pattern Balustrade Panels (粗凿古代回纹祥云莲花雕花栏板)
    const panelH = 0.82;
    const panelBack = createCarvedRailingBox(t.w - 0.7, panelH, 0.16, mats.balustradePanel, 3.6);
    panelBack.position.set(0, topY + panelH * 0.5, -hd);
    root.add(panelBack);
    for (const side of [-1, 1]) {
      const panelS = createCarvedRailingBox(0.16, panelH, t.d - 0.7, mats.balustradePanel, 3.6);
      panelS.position.set(side * hw, topY + panelH * 0.5, 0);
      root.add(panelS);

      const frontW = hw - 4.45;
      const panelF = createCarvedRailingBox(frontW, panelH, 0.16, mats.balustradePanel, 3.6);
      panelF.position.set(side * (4.45 + frontW * 0.5), topY + panelH * 0.5, hd);
      root.add(panelF);
    }

    // Lotus-Head Balustrade Posts (望柱) + Protruding Dragon Waterspouts (螭首排水龙头)
    for (let x = -hw; x <= hw + 0.01; x += 2.15) {
      if (Math.abs(x) > 4.25) {
        postPositions.push(new THREE.Vector3(x, topY + 0.56, hd));
        spoutPositions.push({ pos: new THREE.Vector3(x, topY - 0.14, hd + 0.48), rotY: 0 });
      }
      postPositions.push(new THREE.Vector3(x, topY + 0.56, -hd));
      spoutPositions.push({ pos: new THREE.Vector3(x, topY - 0.14, -hd - 0.48), rotY: Math.PI });
    }
    for (let z = -hd + 2.15; z <= hd - 2.15; z += 2.15) {
      postPositions.push(new THREE.Vector3(-hw, topY + 0.56, z));
      spoutPositions.push({ pos: new THREE.Vector3(-hw - 0.48, topY - 0.14, z), rotY: -Math.PI / 2 });
      postPositions.push(new THREE.Vector3(hw, topY + 0.56, z));
      spoutPositions.push({ pos: new THREE.Vector3(hw + 0.48, topY - 0.14, z), rotY: Math.PI / 2 });
    }
  }

  const instPosts = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.28, 1.12, 0.28),
    mats.balustradePost,
    postPositions.length
  );
  const instFinials = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.17, 10, 8),
    mats.balustradePost,
    postPositions.length
  );
  postPositions.forEach((p, idx) => {
    dummy.position.copy(p);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    instPosts.setMatrixAt(idx, dummy.matrix);
    dummy.position.set(p.x, p.y + 0.62, p.z);
    dummy.scale.set(0.95, 1.3, 0.95);
    dummy.updateMatrix();
    instFinials.setMatrixAt(idx, dummy.matrix);
  });
  instPosts.castShadow = true;
  root.add(instPosts, instFinials);

  // Protruding carved marble dragon-head waterspouts (千龙吐水螭首)
  const instSpouts = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.2, 0.2, 0.65),
    mats.balustradePost,
    spoutPositions.length
  );
  spoutPositions.forEach((sp, i) => {
    dummy.position.copy(sp.pos);
    dummy.rotation.set(0, sp.rotY, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    instSpouts.setMatrixAt(i, dummy.matrix);
  });
  root.add(instSpouts);

  // Colored Walkable Imperial Staircase + 1024px Carved Ochre Nine-Dragon Ramp (上色御阶 + 丹陛御路)
  const numSteps = 24;
  for (let i = 0; i < numSteps; i++) {
    const frac = (i + 1) / numSteps;
    const sy = frac * 5.0;
    const sz = 21.6 - frac * 11.2;
    const step = new THREE.Mesh(new THREE.BoxGeometry(8.8, sy, 0.52), mats.stairStep);
    step.position.set(0, sy * 0.5, sz);
    step.receiveShadow = true;
    step.castShadow = true;
    root.add(step);
  }
  const ramp = new THREE.Mesh(new THREE.BoxGeometry(3.0, 0.24, 12.35), mats.dragonRamp);
  ramp.position.set(0, 2.66, 16.0);
  ramp.rotation.x = Math.atan2(5.0, 11.2);
  ramp.receiveShadow = true;
  root.add(ramp);

  // Flanking rough carved ancient-pattern stair balustrades
  for (const sx of [-4.45, -1.65, 1.65, 4.45]) {
    const banister = createCarvedRailingBox(0.32, 0.88, 12.4, mats.balustradePanel, 3.2);
    banister.position.set(sx, 2.96, 16.0);
    banister.rotation.x = Math.atan2(5.0, 11.2);
    root.add(banister);
  }

  // 3. Palace Main Body (1024px Glowing Carved Lattice Doors) + 36 Vermilion Colonnade Pillars
  const floorY = 5.0;
  const coreWall = new THREE.Mesh(new THREE.BoxGeometry(30.5, 7.6, 13.8), mats.door);
  coreWall.position.set(0, floorY + 3.8, 0);
  coreWall.castShadow = true;
  coreWall.receiveShadow = true;
  root.add(coreWall);

  const colGeom = new THREE.CylinderGeometry(0.42, 0.46, 7.85, 20);
  const plinthGeom = new THREE.CylinderGeometry(0.6, 0.68, 0.38, 18);
  const colPositions: THREE.Vector3[] = [];
  for (let x = -15.6; x <= 15.7; x += 3.12) {
    colPositions.push(new THREE.Vector3(x, floorY + 3.92, 7.65));
    colPositions.push(new THREE.Vector3(x, floorY + 3.92, -7.65));
  }
  for (let z = -4.6; z <= 4.7; z += 3.1) {
    colPositions.push(new THREE.Vector3(-15.6, floorY + 3.92, z));
    colPositions.push(new THREE.Vector3(15.6, floorY + 3.92, z));
  }
  const instCols = new THREE.InstancedMesh(colGeom, mats.vermilionPillar, colPositions.length);
  const instPlinths = new THREE.InstancedMesh(plinthGeom, mats.marble, colPositions.length);
  colPositions.forEach((p, i) => {
    dummy.position.copy(p);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    instCols.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, floorY + 0.19, p.z);
    dummy.updateMatrix();
    instPlinths.setMatrixAt(i, dummy.matrix);
  });
  instCols.castShadow = true;
  root.add(instCols, instPlinths);

  // 4. 1024px Golden Dragon Hexi Architrave + Multi-Tier Interlocking Dougong Brackets (多层斗拱)
  const archLower = new THREE.Mesh(new THREE.BoxGeometry(32.8, 1.45, 16.5), mats.hexi);
  archLower.position.set(0, floorY + 8.18, 0);
  archLower.castShadow = true;
  root.add(archLower);

  // Lower & Upper stepped Dougong bracket tiers
  const dgPos: THREE.Vector3[] = [];
  for (let x = -16.4; x <= 16.4; x += 1.2) {
    dgPos.push(new THREE.Vector3(x, floorY + 9.05, 8.45));
    dgPos.push(new THREE.Vector3(x, floorY + 9.05, -8.45));
  }
  for (let z = -7.6; z <= 7.6; z += 1.2) {
    dgPos.push(new THREE.Vector3(-16.65, floorY + 9.05, z));
    dgPos.push(new THREE.Vector3(16.65, floorY + 9.05, z));
  }
  const instDgBase = new THREE.InstancedMesh(new THREE.BoxGeometry(0.46, 0.45, 0.72), mats.hexi, dgPos.length);
  const instDgTop = new THREE.InstancedMesh(new THREE.BoxGeometry(0.84, 0.34, 1.22), mats.goldMetal, dgPos.length);
  dgPos.forEach((p, i) => {
    dummy.position.set(p.x, p.y - 0.12, p.z);
    dummy.rotation.set(0, 0, 0);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    instDgBase.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, p.y + 0.24, p.z);
    dummy.updateMatrix();
    instDgTop.setMatrixAt(i, dummy.matrix);
  });
  root.add(instDgBase, instDgTop);

  // 5. Lower & Upper Sweeping Corrugated Glazed Golden Hip Roofs (重檐庑殿顶 + 实体瓦垄 + 垂脊 + 瓦当)
  const lowerRoof = createCurvedHipRoofGroup(39.6, 23.0, 3.85, 22.2, mats.goldRoof, mats.goldRidge, 0.56);
  lowerRoof.position.set(0, floorY + 9.3, 0);
  root.add(lowerRoof);

  // Upper Clerestory (Matte Imperial Red Plaster Wall) + "太和殿" Imperial Royal Plaque
  const upperBody = new THREE.Mesh(new THREE.BoxGeometry(25.8, 2.85, 11.4), mats.palaceWall);
  upperBody.position.set(0, floorY + 13.15, 0);
  root.add(upperBody);

  const plaque = new THREE.Mesh(new THREE.BoxGeometry(4.4, 2.1, 0.24), mats.plaqueTaihe);
  plaque.position.set(0, floorY + 13.5, 5.9);
  plaque.rotation.x = 0.12;
  root.add(plaque);

  const archUpper = new THREE.Mesh(new THREE.BoxGeometry(26.8, 1.12, 12.2), mats.hexi);
  archUpper.position.set(0, floorY + 14.85, 0);
  root.add(archUpper);

  const upperRoof = createCurvedHipRoofGroup(33.8, 18.8, 5.5, 17.6, mats.goldRoof, mats.goldRidge, 0.54);
  upperRoof.position.set(0, floorY + 15.15, 0);
  root.add(upperRoof);

  // Main Glazed Ridge + Sculpted Chiwen Dragon Heads (正脊 + 琉璃大吻)
  const ridge = new THREE.Mesh(new THREE.BoxGeometry(17.8, 0.78, 0.68), mats.goldRidge);
  ridge.position.set(0, floorY + 20.75, 0);
  root.add(ridge);
  for (const s of [-1, 1]) {
    const cwBody = new THREE.Mesh(new THREE.BoxGeometry(0.95, 1.75, 0.76), mats.goldRidge);
    cwBody.position.set(s * 8.85, floorY + 21.45, 0);
    root.add(cwBody);
    const cwTail = new THREE.Mesh(new THREE.ConeGeometry(0.45, 1.15, 6), mats.goldRidge);
    cwTail.position.set(s * 9.3, floorY + 22.35, 0);
    cwTail.rotation.z = -s * 0.45;
    root.add(cwTail);
  }

  // 6. Handcrafted Multi-Part Hexagonal Imperial Silk Palace Lanterns (16 盏精雕红木绢纱六角宫灯!)
  const hangingXs = [-14.0, -10.9, -7.8, -4.7, -1.55, 1.55, 4.7, 7.8, 10.9, 14.0];
  for (const lx of hangingXs) {
    const lan = createDetailedPalaceLantern(
      mats.lanternSilk,
      mats.darkWood,
      mats.goldMetal,
      mats.tasselMat,
      mats.haloMat,
      0.92
    );
    lan.group.position.set(lx, floorY + 6.95, 8.25);
    root.add(lan.group);
    anim.tassels.push(lan.tasselPivot);
    anim.halos.push(lan.halo);
  }
  // Real warm amber PointLights illuminating the front colonnade, stairs & courtyard!
  for (const lx of [-11, 0, 11]) {
    const pl = new THREE.PointLight(0xff932e, 14, 34, 1.6);
    pl.position.set(lx, floorY + 6.4, 9.2);
    root.add(pl);
    anim.lanternLights.push(pl);
  }

  // 8 Standing Marble & Bronze Courtyard Palace Lamp Posts lining the Imperial Avenue
  for (const lz of [25, 34, 43, 52]) {
    for (const sx of [-1, 1]) {
      const post = createCourtyardLampPost(
        mats.marble,
        mats.darkWood,
        mats.goldMetal,
        mats.lanternSilk,
        mats.tasselMat,
        mats.haloMat
      );
      post.group.position.set(sx * 5.2, 0, lz);
      post.group.rotation.y = sx > 0 ? -Math.PI / 2 : Math.PI / 2;
      root.add(post.group);
      anim.tassels.push(post.tasselPivot);
      anim.halos.push(post.halo);
    }
  }
  for (const lz of [29, 47]) {
    const pl = new THREE.PointLight(0xff8e2b, 10, 26, 1.7);
    pl.position.set(0, 3.8, lz);
    root.add(pl);
    anim.lanternLights.push(pl);
  }

  // 7. Imperial Bronze Treasures (鎏金太平铜缸、日晷、铜鹤与焚香青烟)
  for (const s of [-1, 1]) {
    const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.92, 0.9, 12), mats.marble);
    ped.position.set(s * 9.8, 5.45, 9.6);
    ped.castShadow = true;
    root.add(ped);
    const vat = new THREE.Mesh(new THREE.SphereGeometry(0.74, 20, 14), mats.goldMetal);
    vat.scale.set(1.0, 0.82, 1.0);
    vat.position.set(s * 9.8, 6.28, 9.6);
    vat.castShadow = true;
    root.add(vat);
    const rim = new THREE.Mesh(new THREE.TorusGeometry(0.62, 0.08, 10, 24), mats.goldMetal);
    rim.rotation.x = Math.PI / 2;
    rim.position.set(s * 9.8, 6.82, 9.6);
    root.add(rim);
  }
  // Imperial Sundial (汉白玉日晷) on East Wing
  const sdBase = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.72, 1.15, 8), mats.marble);
  sdBase.position.set(14.5, 5.58, 9.4);
  root.add(sdBase);
  const sdDial = new THREE.Mesh(new THREE.CylinderGeometry(0.85, 0.85, 0.14, 24), mats.marble);
  sdDial.position.set(14.5, 6.45, 9.4);
  sdDial.rotation.x = 0.72;
  root.add(sdDial);
  const sdNeedle = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 1.25, 8), mats.bronzeMat);
  sdNeedle.position.set(14.5, 6.45, 9.4);
  sdNeedle.rotation.x = 0.72;
  root.add(sdNeedle);

  // Realistic Billowing Incense Smoke Wisps (柔边卷曲青烟精灵，逐层上升、旋转舒展并自然消散)
  const wispPerCauldron = 28;
  for (const side of [-1, 1]) {
    for (let i = 0; i < wispPerCauldron; i++) {
      const mat = new THREE.SpriteMaterial({
        map: mats.smokeTex,
        color: 0xf0e4d0,
        transparent: true,
        opacity: 0.0,
        depthWrite: false,
      });
      mat.rotation = Math.random() * Math.PI * 2;
      const sprite = new THREE.Sprite(mat);
      const age = i / wispPerCauldron;
      sprite.position.set(side * 9.8, 6.95 + age * 6.8, 9.6);
      root.add(sprite);
      anim.smokeWisps.push({
        sprite,
        side,
        age,
        lifeSpeed: 0.11 + Math.random() * 0.045,
        rotSpeed: (Math.random() - 0.5) * 0.55,
        swayPhase: Math.random() * Math.PI * 2,
        baseScale: 0.44 + Math.random() * 0.22,
        driftX: (Math.random() - 0.35) * 0.9,
        driftZ: (Math.random() - 0.5) * 0.65,
      });
    }
  }

  // 8. Distant Matte Crimson Palace Enclosure Walls (哑光红土宫墙 + 琉璃瓦墙顶)
  const wallBack = new THREE.Mesh(new THREE.BoxGeometry(122, 6.8, 2.4), mats.palaceWall);
  wallBack.position.set(0, 3.4, -44);
  root.add(wallBack);
  const wallCapBack = new THREE.Mesh(new THREE.BoxGeometry(124, 1.0, 3.0), mats.goldRidge);
  wallCapBack.position.set(0, 7.15, -44);
  root.add(wallCapBack);
  for (const s of [-1, 1]) {
    const wallSide = new THREE.Mesh(new THREE.BoxGeometry(2.4, 6.8, 108), mats.palaceWall);
    wallSide.position.set(s * 60, 3.4, 10);
    root.add(wallSide);
    const capSide = new THREE.Mesh(new THREE.BoxGeometry(3.0, 1.0, 110), mats.goldRidge);
    capSide.position.set(s * 60, 7.15, 10);
    root.add(capSide);
  }
}

function buildQinianHallScene(root: THREE.Group, mats: PalaceMaterials, anim: AnimatedRefs) {
  const dummy = new THREE.Object3D();

  const ground = new THREE.Mesh(new THREE.PlaneGeometry(175, 175), mats.courtyard);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  root.add(ground);

  // 3-Tier Concentric Circular White Marble Qigu Altar + Solid Curved Railings + Lotus Posts + Waterspouts
  const tiers = [
    { r: 22.5, h: 1.65, y: 0.825 },
    { r: 18.6, h: 1.65, y: 2.475 },
    { r: 14.8, h: 1.65, y: 4.125 },
  ];
  const postPos: THREE.Vector3[] = [];
  for (const t of tiers) {
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(t.r, t.r + 0.32, t.h, 72), mats.marble);
    cyl.position.set(0, t.y, 0);
    cyl.castShadow = true;
    cyl.receiveShadow = true;
    root.add(cyl);

    // Circular rough carved ancient-pattern balustrade ring (open at south staircase)
    const ringGeom = new THREE.CylinderGeometry(t.r - 0.34, t.r - 0.34, 0.78, 72, 1, true, 0.18, Math.PI * 2 - 0.36);
    const ringUv = ringGeom.attributes.uv;
    const ringRepeats = Math.max(8, Math.round((2 * Math.PI * t.r) / 3.4));
    for (let k = 0; k < ringUv.count; k++) {
      ringUv.setX(k, ringUv.getX(k) * ringRepeats);
    }
    ringUv.needsUpdate = true;
    const ringMat = mats.balustradePanel.clone();
    ringMat.side = THREE.DoubleSide;
    const railRing = new THREE.Mesh(ringGeom, ringMat);
    railRing.position.set(0, t.y + t.h * 0.5 + 0.39, 0);
    railRing.castShadow = true;
    railRing.receiveShadow = true;
    root.add(railRing);

    const nPosts = Math.round(t.r * 3.1);
    const topY = t.y + t.h * 0.5 + 0.54;
    for (let i = 0; i < nPosts; i++) {
      const a = (i / nPosts) * Math.PI * 2;
      const z = Math.sin(a) * (t.r - 0.35);
      const x = Math.cos(a) * (t.r - 0.35);
      if (z > 0 && Math.abs(x) < 3.7) continue;
      postPos.push(new THREE.Vector3(x, topY, z));
    }
  }
  const instPosts = new THREE.InstancedMesh(
    new THREE.BoxGeometry(0.26, 1.08, 0.26),
    mats.balustradePost,
    postPos.length
  );
  const instCaps = new THREE.InstancedMesh(
    new THREE.SphereGeometry(0.16, 8, 8),
    mats.balustradePost,
    postPos.length
  );
  postPos.forEach((p, i) => {
    dummy.position.copy(p);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    instPosts.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, p.y + 0.6, p.z);
    dummy.updateMatrix();
    instCaps.setMatrixAt(i, dummy.matrix);
  });
  root.add(instPosts, instCaps);

  // Colored Walkable South Staircase + Carved Ochre Marble Dragon Ramp + Sloped Banisters
  for (let i = 0; i < 22; i++) {
    const frac = (i + 1) / 22;
    const sy = frac * 4.95;
    const sz = 26.2 - frac * 11.8;
    const step = new THREE.Mesh(new THREE.BoxGeometry(7.0, sy, 0.58), mats.stairStep);
    step.position.set(0, sy * 0.5, sz);
    step.receiveShadow = true;
    root.add(step);
  }
  const ramp = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.22, 12.6), mats.dragonRamp);
  ramp.position.set(0, 2.65, 20.3);
  ramp.rotation.x = Math.atan2(4.95, 11.8);
  root.add(ramp);
  for (const sx of [-3.55, -1.3, 1.3, 3.55]) {
    const banister = createCarvedRailingBox(0.28, 0.84, 12.6, mats.balustradePanel, 3.2);
    banister.position.set(sx, 2.92, 20.3);
    banister.rotation.x = Math.atan2(4.95, 11.8);
    root.add(banister);
  }

  // Circular Vermilion Hall + 24 Pillars + 1024px Glowing Lattice Doors
  const floorY = 4.95;
  const hallCore = new THREE.Mesh(new THREE.CylinderGeometry(9.4, 9.4, 6.9, 44), mats.door);
  hallCore.position.set(0, floorY + 3.45, 0);
  hallCore.castShadow = true;
  root.add(hallCore);

  const instCols = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.36, 0.39, 7.1, 16), mats.vermilionPillar, 24);
  const instPlinths = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.52, 0.58, 0.34, 14), mats.marble, 24);
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    dummy.position.set(Math.cos(a) * 10.35, floorY + 3.55, Math.sin(a) * 10.35);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    instCols.setMatrixAt(i, dummy.matrix);
    dummy.position.set(Math.cos(a) * 10.35, floorY + 0.17, Math.sin(a) * 10.35);
    dummy.updateMatrix();
    instPlinths.setMatrixAt(i, dummy.matrix);
  }
  instCols.castShadow = true;
  root.add(instCols, instPlinths);

  // 1024px Hexi Dougong Frieze Ring + "祈年殿" Royal Plaque
  const frieze1 = new THREE.Mesh(new THREE.CylinderGeometry(10.85, 10.65, 1.35, 48), mats.hexi);
  frieze1.position.set(0, floorY + 7.25, 0);
  root.add(frieze1);

  const plaque = new THREE.Mesh(new THREE.BoxGeometry(3.8, 1.85, 0.22), mats.plaqueQinian);
  plaque.position.set(0, floorY + 12.7, 8.25);
  plaque.rotation.x = 0.12;
  root.add(plaque);

  // Triple-Eave Corrugated Royal Azure Conical Roofs (三重檐实体瓦垄攒尖顶 + 瓦当)
  const roof1 = createCurvedConeRoofGroup(13.4, 8.6, 4.45, mats.azureRoof, mats.azureRidge, 96);
  roof1.position.set(0, floorY + 7.72, 0);
  root.add(roof1);

  const midWall = new THREE.Mesh(new THREE.CylinderGeometry(7.95, 7.95, 2.25, 36), mats.palaceWall);
  midWall.position.set(0, floorY + 12.65, 0);
  root.add(midWall);

  const frieze2 = new THREE.Mesh(new THREE.CylinderGeometry(8.35, 8.25, 0.95, 36), mats.hexi);
  frieze2.position.set(0, floorY + 13.85, 0);
  root.add(frieze2);

  const roof2 = createCurvedConeRoofGroup(10.45, 5.8, 4.25, mats.azureRoof, mats.azureRidge, 80);
  roof2.position.set(0, floorY + 14.15, 0);
  root.add(roof2);

  const topDrum = new THREE.Mesh(new THREE.CylinderGeometry(5.25, 5.25, 1.65, 32), mats.hexi);
  topDrum.position.set(0, floorY + 18.65, 0);
  root.add(topDrum);

  const roof3 = createCurvedConeRoofGroup(7.45, 0.45, 5.25, mats.azureRoof, mats.azureRidge, 64);
  roof3.position.set(0, floorY + 19.25, 0);
  root.add(roof3);

  // Gilded Finial Spire (鎏金宝顶)
  const finial = new THREE.Mesh(new THREE.SphereGeometry(0.98, 24, 18), mats.goldMetal);
  finial.scale.set(0.92, 1.72, 0.92);
  finial.position.set(0, floorY + 25.15, 0);
  root.add(finial);

  // 12 Ringing Hexagonal Silk Palace Lanterns under Lower Eave + Standing Courtyard Lamp Posts
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2 + Math.PI / 12;
    const lan = createDetailedPalaceLantern(
      mats.lanternSilk,
      mats.darkWood,
      mats.goldMetal,
      mats.tasselMat,
      mats.haloMat,
      0.86
    );
    lan.group.position.set(Math.cos(a) * 11.4, floorY + 6.4, Math.sin(a) * 11.4);
    root.add(lan.group);
    anim.tassels.push(lan.tasselPivot);
    anim.halos.push(lan.halo);
  }
  for (let i = 0; i < 4; i++) {
    const a = (i / 4) * Math.PI * 2 + Math.PI / 4;
    const pl = new THREE.PointLight(0xff932e, 14, 30, 1.6);
    pl.position.set(Math.cos(a) * 12.5, floorY + 5.8, Math.sin(a) * 12.5);
    root.add(pl);
    anim.lanternLights.push(pl);
  }
  for (const lz of [30, 39, 48]) {
    for (const sx of [-1, 1]) {
      const post = createCourtyardLampPost(
        mats.marble,
        mats.darkWood,
        mats.goldMetal,
        mats.lanternSilk,
        mats.tasselMat,
        mats.haloMat
      );
      post.group.position.set(sx * 4.8, 0, lz);
      post.group.rotation.y = sx > 0 ? -Math.PI / 2 : Math.PI / 2;
      root.add(post.group);
      anim.tassels.push(post.tasselPivot);
      anim.halos.push(post.halo);
    }
  }

  // Surrounding Ancient Ming Cypress Forest (Multi-tier layered pine crowns!)
  const nTrees = 48;
  const trunkInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.32, 0.5, 3.6, 8), mats.barkMat, nTrees);
  const crownLow = new THREE.InstancedMesh(new THREE.ConeGeometry(2.7, 5.2, 10), mats.pineMat, nTrees);
  const crownTop = new THREE.InstancedMesh(new THREE.ConeGeometry(2.0, 5.0, 10), mats.pineMat, nTrees);
  for (let i = 0; i < nTrees; i++) {
    const a = (i / nTrees) * Math.PI * 2;
    const rad = 34 + (i % 3) * 7.8;
    const x = Math.cos(a) * rad;
    const z = Math.sin(a) * rad;
    if (z > 24 && Math.abs(x) < 7.5) continue;
    const sc = 0.85 + (i % 4) * 0.14;
    dummy.position.set(x, 1.8, z);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    trunkInst.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 4.8, z);
    dummy.scale.set(sc, sc, sc);
    dummy.updateMatrix();
    crownLow.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 7.6, z);
    dummy.scale.set(sc * 0.95, sc * 1.05, sc * 0.95);
    dummy.updateMatrix();
    crownTop.setMatrixAt(i, dummy.matrix);
  }
  crownLow.castShadow = true;
  crownTop.castShadow = true;
  root.add(trunkInst, crownLow, crownTop);
}

// Procedural Sky Dome with smooth Zenith-to-Horizon Gradient + Glowing Sun/Moon Disc
function createSkyDome(weather: WeatherMood): THREE.Mesh {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 512;
  const ctx = c.getContext("2d")!;
  const g = ctx.createLinearGradient(0, 0, 0, 512);
  if (weather === "dawn") {
    g.addColorStop(0.0, "#121633");
    g.addColorStop(0.35, "#3b2848");
    g.addColorStop(0.55, "#b4533c");
    g.addColorStop(0.7, "#f5a552");
    g.addColorStop(1.0, "#4a2c24");
  } else if (weather === "noon") {
    g.addColorStop(0.0, "#1d4ed8");
    g.addColorStop(0.45, "#60a5fa");
    g.addColorStop(0.68, "#bae6fd");
    g.addColorStop(1.0, "#94a3b8");
  } else if (weather === "snow") {
    g.addColorStop(0.0, "#334155");
    g.addColorStop(0.5, "#64748b");
    g.addColorStop(0.72, "#94a3b8");
    g.addColorStop(1.0, "#475569");
  } else {
    g.addColorStop(0.0, "#020512");
    g.addColorStop(0.45, "#0a122e");
    g.addColorStop(0.68, "#1e1b38");
    g.addColorStop(1.0, "#09080f");
  }
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 512);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return new THREE.Mesh(
    new THREE.SphereGeometry(240, 32, 24),
    new THREE.MeshBasicMaterial({ map: tex, side: THREE.BackSide, depthWrite: false })
  );
}

export const GamePalaceView: React.FC<GamePalaceViewProps> = ({ onPerf }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [monument, setMonument] = useState<GameMonument>("taihe");
  const [weather, setWeather] = useState<WeatherMood>("lantern");
  const [ultraRes, setUltraRes] = useState(true);
  const [fpMode, setFpMode] = useState(false);
  const [camPosText, setCamPosText] = useState("X: 0.0  Y: 7.0  Z: 34.0");

  const fpModeRef = useRef(fpMode);
  fpModeRef.current = fpMode;
  const monumentRef = useRef(monument);
  monumentRef.current = monument;

  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const fpAnglesRef = useRef({ yaw: 0, pitch: -0.05 });

  const getGroundY = (x: number, z: number, mon: GameMonument): number => {
    if (mon === "taihe") {
      if (Math.abs(x) <= 4.35 && z >= 10.2 && z <= 21.8) {
        const frac = Math.min(1, Math.max(0, (21.8 - z) / 11.6));
        return frac * 5.0;
      }
      if (Math.abs(x) <= 19.0 && Math.abs(z) <= 10.4) return 5.0;
      if (Math.abs(x) <= 21.0 && Math.abs(z) <= 12.2) return 3.4;
      if (Math.abs(x) <= 23.0 && Math.abs(z) <= 14.0) return 1.75;
      return 0.0;
    } else {
      const r = Math.hypot(x, z);
      if (Math.abs(x) <= 3.55 && z >= 14.2 && z <= 26.4) {
        const frac = Math.min(1, Math.max(0, (26.4 - z) / 12.2));
        return frac * 4.95;
      }
      if (r <= 14.8) return 4.95;
      if (r <= 18.6) return 3.3;
      if (r <= 22.5) return 1.65;
      return 0.0;
    }
  };

  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    const maxDpr = ultraRes ? 2.5 : 1.5;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, maxDpr));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.18;
    el.appendChild(renderer.domElement);

    const aniso = Math.min(16, renderer.capabilities.getMaxAnisotropy());

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(54, el.clientWidth / el.clientHeight, 0.18, 480);
    camera.position.set(16, 10.5, 32);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.target.set(0, 8.2, 0);
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 4.5;
    controls.maxDistance = 95;
    controlsRef.current = controls;

    // Sky Dome + PMREM Environment Reflection Map for Realistic Glazed Ceramic Roofs & Gold
    const skyDome = createSkyDome(weather);
    scene.add(skyDome);
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    envScene.add(createSkyDome(weather));
    const envRT = pmrem.fromScene(envScene, 0.04);
    scene.environment = envRT.texture;
    pmrem.dispose();

    // Starfield for Lantern Night (Soft Circular Glowing Star Points)
    const starTex = makeStarDotTexture();
    if (weather === "lantern") {
      const starCnt = 900;
      const starPos = new Float32Array(starCnt * 3);
      for (let i = 0; i < starCnt; i++) {
        const th = Math.random() * Math.PI * 2;
        const ph = Math.acos(0.15 + Math.random() * 0.85);
        const rad = 210;
        starPos[i * 3] = rad * Math.sin(ph) * Math.cos(th);
        starPos[i * 3 + 1] = rad * Math.cos(ph);
        starPos[i * 3 + 2] = rad * Math.sin(ph) * Math.sin(th);
      }
      const sg = new THREE.BufferGeometry();
      sg.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
      scene.add(
        new THREE.Points(
          sg,
          new THREE.PointsMaterial({
            map: starTex,
            color: 0xfef9c3,
            size: 2.2,
            transparent: true,
            opacity: 0.92,
            depthWrite: false,
            blending: THREE.AdditiveBlending,
            sizeAttenuation: true,
          })
        )
      );
    }

    // Main Lighting
    const hemiLight = new THREE.HemisphereLight(0xffeacc, 0x3b2f2a, 1.15);
    scene.add(hemiLight);
    const sunLight = new THREE.DirectionalLight(0xfff0d4, 2.3);
    sunLight.position.set(36, 48, 34);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(ultraRes ? 4096 : 2048, ultraRes ? 4096 : 2048);
    sunLight.shadow.bias = -0.0004;
    sunLight.shadow.camera.near = 5;
    sunLight.shadow.camera.far = 165;
    const sc = 56;
    sunLight.shadow.camera.left = -sc;
    sunLight.shadow.camera.right = sc;
    sunLight.shadow.camera.top = sc;
    sunLight.shadow.camera.bottom = -sc;
    scene.add(sunLight);

    // 1024px Weathered Matte Procedural PBR Textures (Color + Tangent NormalMap + RoughnessMap + Emissive + 16x AF)
    const goldTilePbr = makeImperialTilePbr("gold", aniso, 1, 1);
    const azureTilePbr = makeImperialTilePbr("azure", aniso, 1, 1);
    const pillarPbr = makeVermilionTimberPbr(aniso, 2, 2);
    const wallPbr = makePalaceWallPbr(aniso, 5, 1);
    const darkWoodPbr = makeDarkWoodPbr(aniso);
    const hexiPbr = makeHexiPolychromePbr(aniso);
    const doorPbr = makeLatticeDoorPbr(aniso, 6);
    const marblePbr = makeCarvedMarblePbr(aniso, 6, 3);
    const balustradePbr = makeCarvedBalustradePbr(aniso, 1, 1);
    const postPbr = makeCarvedPostPbr(aniso);
    const stairPbr = makeImperialStairPbr(aniso, 4, 1);
    const rampPbr = makeDragonRampPbr(aniso);
    const courtyardPbr = makeCourtyardFlagstonePbr(aniso);
    const lanternSilkPbr = makePalaceLanternSilkPbr(aniso);
    const haloTex = makeLanternHaloTexture();
    const smokeTex = makeSmokeWispTexture();
    const snowflakeTex = makeSnowflakeTexture();
    const snowFlurryTex = makeSnowFlurryTexture();

    const isNight = weather === "lantern";
    const isDawnOrSnow = weather === "dawn" || weather === "snow";

    const mats: PalaceMaterials = {
      marble: new THREE.MeshStandardMaterial({
        map: marblePbr.map,
        normalMap: marblePbr.normalMap,
        normalScale: new THREE.Vector2(0.95, 0.95),
        roughness: 0.86,
        metalness: 0.0,
        envMapIntensity: 0.14,
      }),
      balustradePanel: new THREE.MeshStandardMaterial({
        map: balustradePbr.map,
        normalMap: balustradePbr.normalMap,
        normalScale: new THREE.Vector2(1.65, 1.65),
        roughnessMap: balustradePbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.0,
        envMapIntensity: 0.08,
      }),
      balustradePost: new THREE.MeshStandardMaterial({
        map: postPbr.map,
        normalMap: postPbr.normalMap,
        normalScale: new THREE.Vector2(1.5, 1.5),
        roughnessMap: postPbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.0,
        envMapIntensity: 0.08,
      }),
      stairStep: new THREE.MeshStandardMaterial({
        map: stairPbr.map,
        normalMap: stairPbr.normalMap,
        normalScale: new THREE.Vector2(1.4, 1.4),
        roughnessMap: stairPbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.0,
        envMapIntensity: 0.1,
      }),
      dragonRamp: new THREE.MeshStandardMaterial({
        map: rampPbr.map,
        normalMap: rampPbr.normalMap,
        normalScale: new THREE.Vector2(1.55, 1.55),
        roughnessMap: rampPbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.0,
        envMapIntensity: 0.12,
      }),
      vermilionPillar: new THREE.MeshStandardMaterial({
        map: pillarPbr.map,
        normalMap: pillarPbr.normalMap,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughnessMap: pillarPbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.0,
        envMapIntensity: 0.14,
      }),
      palaceWall: new THREE.MeshStandardMaterial({
        map: wallPbr.map,
        normalMap: wallPbr.normalMap,
        normalScale: new THREE.Vector2(1.15, 1.15),
        roughnessMap: wallPbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.0,
        envMapIntensity: 0.1,
      }),
      darkWood: new THREE.MeshStandardMaterial({
        map: darkWoodPbr.map,
        normalMap: darkWoodPbr.normalMap,
        normalScale: new THREE.Vector2(0.8, 0.8),
        roughness: 0.86,
        metalness: 0.0,
        envMapIntensity: 0.16,
      }),
      goldRoof: new THREE.MeshStandardMaterial({
        map: goldTilePbr.map,
        normalMap: goldTilePbr.normalMap,
        normalScale: new THREE.Vector2(1.5, 1.5),
        roughnessMap: goldTilePbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.04,
        envMapIntensity: 0.28,
        side: THREE.DoubleSide,
      }),
      goldRidge: new THREE.MeshStandardMaterial({
        color: 0xc28a18,
        roughness: 0.68,
        metalness: 0.06,
        envMapIntensity: 0.28,
      }),
      azureRoof: new THREE.MeshStandardMaterial({
        map: azureTilePbr.map,
        normalMap: azureTilePbr.normalMap,
        normalScale: new THREE.Vector2(1.5, 1.5),
        roughnessMap: azureTilePbr.roughnessMap,
        roughness: 1.0,
        metalness: 0.04,
        envMapIntensity: 0.28,
        side: THREE.DoubleSide,
      }),
      azureRidge: new THREE.MeshStandardMaterial({
        color: 0x1e3f87,
        roughness: 0.66,
        metalness: 0.06,
        envMapIntensity: 0.28,
      }),
      hexi: new THREE.MeshStandardMaterial({
        map: hexiPbr.map,
        normalMap: hexiPbr.normalMap,
        normalScale: new THREE.Vector2(0.85, 0.85),
        roughness: 0.8,
        metalness: 0.05,
        envMapIntensity: 0.18,
      }),
      door: new THREE.MeshStandardMaterial({
        map: doorPbr.map,
        normalMap: doorPbr.normalMap,
        normalScale: new THREE.Vector2(1.0, 1.0),
        emissive: new THREE.Color(0xff9c38),
        emissiveMap: doorPbr.emissiveMap,
        emissiveIntensity: isNight ? 1.55 : isDawnOrSnow ? 0.65 : 0.12,
        roughness: 0.82,
        metalness: 0.02,
        envMapIntensity: 0.16,
      }),
      goldMetal: new THREE.MeshStandardMaterial({
        color: 0xdca822,
        roughness: 0.44,
        metalness: 0.72,
        envMapIntensity: 0.52,
      }),
      bronzeMat: new THREE.MeshStandardMaterial({
        color: 0x735022,
        roughness: 0.52,
        metalness: 0.68,
        envMapIntensity: 0.48,
      }),
      courtyard: new THREE.MeshStandardMaterial({
        map: courtyardPbr.map,
        normalMap: courtyardPbr.normalMap,
        normalScale: new THREE.Vector2(1.0, 1.0),
        roughness: 0.94,
        metalness: 0.0,
        envMapIntensity: 0.12,
      }),
      lanternSilk: new THREE.MeshStandardMaterial({
        map: lanternSilkPbr.map,
        emissive: new THREE.Color(0xff7b1c),
        emissiveMap: lanternSilkPbr.emissiveMap,
        emissiveIntensity: isNight ? 2.8 : isDawnOrSnow ? 1.45 : 0.45,
        roughness: 0.78,
        metalness: 0.0,
        envMapIntensity: 0.15,
      }),
      tasselMat: new THREE.MeshStandardMaterial({
        color: 0xc22222,
        roughness: 0.88,
        metalness: 0.0,
        envMapIntensity: 0.12,
      }),
      haloMat: new THREE.SpriteMaterial({
        map: haloTex,
        color: 0xffb347,
        transparent: true,
        opacity: isNight ? 0.78 : isDawnOrSnow ? 0.38 : 0.08,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
      smokeTex,
      pineMat: new THREE.MeshStandardMaterial({ color: 0x185230, roughness: 0.94, envMapIntensity: 0.12 }),
      barkMat: new THREE.MeshStandardMaterial({ color: 0x452f22, roughness: 0.96, envMapIntensity: 0.1 }),
      plaqueTaihe: new THREE.MeshStandardMaterial({
        map: makeImperialPlaqueTexture("太和殿", aniso),
        roughness: 0.62,
        metalness: 0.16,
        envMapIntensity: 0.25,
      }),
      plaqueQinian: new THREE.MeshStandardMaterial({
        map: makeImperialPlaqueTexture("祈年殿", aniso),
        roughness: 0.62,
        metalness: 0.16,
        envMapIntensity: 0.25,
      }),
    };

    const animRefs: AnimatedRefs = { tassels: [], halos: [], lanternLights: [], smokeWisps: [] };
    const monumentGroup = new THREE.Group();
    scene.add(monumentGroup);
    if (monument === "taihe") {
      buildTaiheHallScene(monumentGroup, mats, animRefs);
    } else {
      buildQinianHallScene(monumentGroup, mats, animRefs);
    }

    // Realistic Multi-Layer Crystalline & Flurry Snowfall (六角冰晶雪花 + 远景柔边细雪，双层随风飘旋)
    const makeSnowLayer = (cnt: number, tex: THREE.CanvasTexture, size: number, opacity: number) => {
      const pos = new Float32Array(cnt * 3);
      const speeds = new Float32Array(cnt);
      const phases = new Float32Array(cnt);
      for (let i = 0; i < cnt; i++) {
        pos[i * 3] = (Math.random() - 0.5) * 128;
        pos[i * 3 + 1] = Math.random() * 48;
        pos[i * 3 + 2] = (Math.random() - 0.5) * 128;
        speeds[i] = 0.72 + Math.random() * 0.65;
        phases[i] = Math.random() * Math.PI * 2;
      }
      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      const pts = new THREE.Points(
        geom,
        new THREE.PointsMaterial({
          map: tex,
          color: 0xffffff,
          size,
          transparent: true,
          opacity,
          depthWrite: false,
          alphaTest: 0.02,
          sizeAttenuation: true,
        })
      );
      pts.visible = weather === "snow";
      scene.add(pts);
      return { pts, geom, pos, speeds, phases, cnt };
    };
    const snowCrystal = makeSnowLayer(1100, snowflakeTex, 0.58, 0.92);
    const snowFlurry = makeSnowLayer(1400, snowFlurryTex, 0.28, 0.74);

    // Apply Atmosphere Lighting & Fog
    if (weather === "dawn") {
      scene.fog = new THREE.FogExp2(0x3a2531, 0.0055);
      sunLight.color.setHex(0xffc982);
      sunLight.intensity = 2.4;
      sunLight.position.set(42, 26, 36);
      hemiLight.color.setHex(0xffd7a8);
      hemiLight.intensity = 1.05;
      animRefs.lanternLights.forEach((l) => (l.intensity = 10));
    } else if (weather === "noon") {
      scene.fog = new THREE.FogExp2(0x8bbde6, 0.0036);
      sunLight.color.setHex(0xfffaf0);
      sunLight.intensity = 2.75;
      sunLight.position.set(22, 60, 28);
      hemiLight.color.setHex(0xdbeafe);
      hemiLight.intensity = 1.3;
      animRefs.lanternLights.forEach((l) => (l.intensity = 1.5));
    } else if (weather === "snow") {
      scene.fog = new THREE.FogExp2(0x4b5a6e, 0.0092);
      sunLight.color.setHex(0xe2e8f0);
      sunLight.intensity = 1.65;
      sunLight.position.set(-20, 44, 30);
      hemiLight.color.setHex(0xcbd5e1);
      hemiLight.intensity = 1.35;
      animRefs.lanternLights.forEach((l) => (l.intensity = 14));
    } else {
      // Lantern Night (元宵灯夜)
      scene.fog = new THREE.FogExp2(0x0a0e22, 0.0068);
      sunLight.color.setHex(0x8bb4ff);
      sunLight.intensity = 0.65;
      sunLight.position.set(-30, 46, -24);
      hemiLight.color.setHex(0x283660);
      hemiLight.intensity = 0.58;
      animRefs.lanternLights.forEach((l) => (l.intensity = 24));
    }

    // First-Person Controls
    const keys = new Set<string>();
    let draggingFp = false;
    let lastMx = 0;
    let lastMy = 0;

    const onKeyDown = (e: KeyboardEvent) => keys.add(e.code);
    const onKeyUp = (e: KeyboardEvent) => keys.delete(e.code);
    const onMouseDown = (e: MouseEvent) => {
      if (fpModeRef.current && e.button === 0) {
        draggingFp = true;
        lastMx = e.clientX;
        lastMy = e.clientY;
      }
    };
    const onMouseUp = () => {
      draggingFp = false;
    };
    const onMouseMove = (e: MouseEvent) => {
      if (!fpModeRef.current) return;
      if (document.pointerLockElement === renderer.domElement) {
        fpAnglesRef.current.yaw -= e.movementX * 0.0022;
        fpAnglesRef.current.pitch = Math.max(-1.15, Math.min(1.15, fpAnglesRef.current.pitch - e.movementY * 0.0022));
      } else if (draggingFp) {
        const dx = e.clientX - lastMx;
        const dy = e.clientY - lastMy;
        lastMx = e.clientX;
        lastMy = e.clientY;
        fpAnglesRef.current.yaw -= dx * 0.004;
        fpAnglesRef.current.pitch = Math.max(-1.15, Math.min(1.15, fpAnglesRef.current.pitch - dy * 0.004));
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    renderer.domElement.addEventListener("mousedown", onMouseDown);
    window.addEventListener("mouseup", onMouseUp);
    window.addEventListener("mousemove", onMouseMove);

    const onResize = () => {
      if (!el) return;
      camera.aspect = el.clientWidth / el.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(el.clientWidth, el.clientHeight);
    };
    window.addEventListener("resize", onResize);

    const FRAME_INTERVAL_MS = 1000 / 24; // 24 FPS cinema cap to save CPU/GPU resources
    let rafId = 0;
    let lastFrame = performance.now();
    let fpsFrames = 0;
    let fpsClock = lastFrame;

    const animate = (now: number) => {
      rafId = requestAnimationFrame(animate);
      if (document.hidden) return;
      const elapsed = now - lastFrame;
      if (elapsed < FRAME_INTERVAL_MS - 1) return;
      const dt = Math.min(0.08, elapsed / 1000);
      lastFrame = now - (elapsed % FRAME_INTERVAL_MS);
      const tSec = now * 0.001;

      // Gentle breeze swaying all palace lantern silk tassels + subtle warm candlelight flicker!
      for (let i = 0; i < animRefs.tassels.length; i++) {
        animRefs.tassels[i].rotation.z = Math.sin(tSec * 2.1 + i * 0.7) * 0.14;
        animRefs.tassels[i].rotation.x = Math.cos(tSec * 1.6 + i * 0.9) * 0.08;
      }
      if (isNight || isDawnOrSnow) {
        const baseI = isNight ? 24 : isDawnOrSnow ? 12 : 1.5;
        for (let i = 0; i < animRefs.lanternLights.length; i++) {
          animRefs.lanternLights[i].intensity = baseI * (0.94 + 0.08 * Math.sin(tSec * 5.2 + i * 1.9));
        }
      }

      // Billowing, rotating, expanding & softly dissolving incense smoke wisps
      const smokePeakOpacity = isNight ? 0.22 : isDawnOrSnow ? 0.3 : 0.34;
      for (let i = 0; i < animRefs.smokeWisps.length; i++) {
        const w = animRefs.smokeWisps[i];
        w.age += dt * w.lifeSpeed;
        if (w.age >= 1.0) w.age -= 1.0;

        const rise = w.age * 7.4;
        const spread = Math.pow(w.age, 1.25);
        const swayX = Math.sin(tSec * 0.95 + w.swayPhase + w.age * 3.8) * (0.28 + spread * 0.85);
        const swayZ = Math.cos(tSec * 0.8 + w.swayPhase + w.age * 3.2) * (0.2 + spread * 0.65);

        w.sprite.position.set(
          w.side * 9.8 + w.driftX * spread + swayX,
          6.92 + rise,
          9.6 + w.driftZ * spread + swayZ
        );

        const sc = w.baseScale * (0.75 + w.age * 4.4);
        w.sprite.scale.set(sc, sc * 1.08, 1);

        const mat = w.sprite.material as THREE.SpriteMaterial;
        mat.rotation += w.rotSpeed * dt;
        // Smooth fade-in at cauldron mouth and silky dissolve at top
        const fadeIn = Math.min(1, w.age / 0.14);
        const fadeOut = Math.pow(Math.max(0, 1 - w.age), 1.35);
        mat.opacity = smokePeakOpacity * fadeIn * fadeOut;
      }

      // Swirling realistic crystalline + flurry snowfall
      if (snowCrystal.pts.visible) {
        for (const [layer, fallRate, windAmp] of [
          [snowCrystal, 2.85, 0.95] as const,
          [snowFlurry, 3.6, 1.35] as const,
        ]) {
          const arr = layer.pos;
          for (let i = 0; i < layer.cnt; i++) {
            const ph = layer.phases[i];
            const sp = layer.speeds[i];
            arr[i * 3 + 1] -= dt * fallRate * sp;
            arr[i * 3] += (Math.sin(tSec * 0.9 + ph) * windAmp + 0.35) * dt;
            arr[i * 3 + 2] += Math.cos(tSec * 0.75 + ph * 1.3) * windAmp * 0.65 * dt;
            if (arr[i * 3 + 1] < 0) {
              arr[i * 3 + 1] = 46 + Math.random() * 2;
              arr[i * 3] = (Math.random() - 0.5) * 128;
              arr[i * 3 + 2] = (Math.random() - 0.5) * 128;
            }
          }
          layer.geom.attributes.position.needsUpdate = true;
        }
      }

      if (fpModeRef.current) {
        controls.enabled = false;
        const speed = (keys.has("ShiftLeft") || keys.has("ShiftRight") ? 18 : 9.0) * dt;
        const { yaw, pitch } = fpAnglesRef.current;
        const fwd = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
        const right = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));

        if (keys.has("KeyW") || keys.has("ArrowUp")) camera.position.addScaledVector(fwd, speed);
        if (keys.has("KeyS") || keys.has("ArrowDown")) camera.position.addScaledVector(fwd, -speed);
        if (keys.has("KeyD") || keys.has("ArrowRight")) camera.position.addScaledVector(right, speed);
        if (keys.has("KeyA") || keys.has("ArrowLeft")) camera.position.addScaledVector(right, -speed);

        camera.position.x = Math.max(-56, Math.min(56, camera.position.x));
        camera.position.z = Math.max(-40, Math.min(64, camera.position.z));

        const groundY = getGroundY(camera.position.x, camera.position.z, monumentRef.current) + 1.85;
        if (keys.has("KeyE") || keys.has("Space")) {
          camera.position.y += speed * 0.9;
        } else if (keys.has("KeyQ")) {
          camera.position.y = Math.max(groundY, camera.position.y - speed * 0.9);
        } else {
          camera.position.y += (groundY - camera.position.y) * Math.min(1, dt * 8);
        }

        const euler = new THREE.Euler(pitch, yaw, 0, "YXZ");
        camera.quaternion.setFromEuler(euler);
      } else {
        controls.enabled = true;
        controls.update();
      }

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
          vramNote: `1024px PBR + ${aniso}×AF · 0 云端算力`,
        });
        setCamPosText(
          `X:${camera.position.x.toFixed(1)}  Y:${camera.position.y.toFixed(1)}  Z:${camera.position.z.toFixed(1)}`
        );
      }
    };
    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      renderer.domElement.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("mouseup", onMouseUp);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("resize", onResize);
      envRT.dispose();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, [monument, weather, ultraRes, onPerf]);

  const jumpView = (pos: [number, number, number], target: [number, number, number], enterFp = false) => {
    setFpMode(enterFp);
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam) return;
    cam.position.set(pos[0], pos[1], pos[2]);
    if (enterFp) {
      const dx = target[0] - pos[0];
      const dy = target[1] - pos[1];
      const dz = target[2] - pos[2];
      fpAnglesRef.current.yaw = Math.atan2(-dx, -dz);
      fpAnglesRef.current.pitch = Math.atan2(dy, Math.hypot(dx, dz));
    } else if (ctrl) {
      ctrl.target.set(target[0], target[1], target[2]);
      ctrl.update();
    }
  };

  return (
    <div className="viewport-full">
      <div ref={mountRef} className="viewport-full" />

      {/* Left Control Panel */}
      <aside className="side-panel side-left glass-hud">
        <div className="panel-header">
          <span style={{ color: "#fef08a", display: "flex", alignItems: "center", gap: 6 }}>
            <Footprints size={15} /> 路线一 · 超清 3D 游戏漫游
          </span>
          <span className="mono" style={{ fontSize: 10, color: "#34d399" }}>
            1024px PBR
          </span>
        </div>
        <div className="panel-body">
          <div>
            <div className="sec-title">
              <span>选择《营造法式》古建场景</span>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <button
                className={`card-btn ${monument === "taihe" ? "selected" : ""}`}
                onClick={() => setMonument("taihe")}
              >
                <div className="serif" style={{ fontSize: 14, fontWeight: 700, color: "#fef08a" }}>
                  太和殿 · 紫禁城重檐庑殿
                </div>
                <div style={{ fontSize: 10.5, color: "#94a3b8", marginTop: 2 }}>
                  六角红木宫灯 · 九龙丹陛 · 螭首栏板 · 和玺金龙彩画 · 铜缸焚香
                </div>
              </button>
              <button
                className={`card-btn ${monument === "qinian" ? "selected" : ""}`}
                onClick={() => setMonument("qinian")}
              >
                <div className="serif" style={{ fontSize: 14, fontWeight: 700, color: "#93c5fd" }}>
                  祈年殿 · 天坛三重檐攒尖
                </div>
                <div style={{ fontSize: 10.5, color: "#94a3b8", marginTop: 2 }}>
                  环廊十二宫灯 · 霁蓝琉璃瓦 · 三层圆形祈谷坛 · 明清古柏
                </div>
              </button>
            </div>
          </div>

          <div>
            <div className="sec-title">
              <span>漫游模式 · Camera Control</span>
            </div>
            <div className="chip-grid">
              <button
                className={`chip-btn ${fpMode ? "on" : ""}`}
                onClick={() => jumpView([0, 1.85, 29], [0, 8, 0], true)}
              >
                <Footprints size={13} /> 第一人称漫游
              </button>
              <button
                className={`chip-btn ${!fpMode ? "on" : ""}`}
                onClick={() => jumpView([16, 10.5, 32], [0, 8.2, 0], false)}
              >
                <Eye size={13} /> 自由轨道环视
              </button>
            </div>
          </div>

          <div>
            <div className="sec-title">
              <span>精选特写机位 · Close-Up Views</span>
            </div>
            <div className="chip-grid">
              <button className="chip-btn" onClick={() => jumpView([2.6, 6.85, 11.2], [1.5, 11.2, 8.2], true)}>
                <Sparkles size={12} /> 宫灯与牌匾特写
              </button>
              <button className="chip-btn" onClick={() => jumpView([0, 1.85, 24.5], [0, 7.5, 6], true)}>
                <Compass size={12} /> 登九龙丹陛御路
              </button>
              <button className="chip-btn" onClick={() => jumpView([9.5, 6.85, 12.8], [5, 14.5, 6], true)}>
                <Eye size={12} /> 仰视斗拱飞檐
              </button>
              <button className="chip-btn" onClick={() => jumpView([26, 20, 32], [0, 9, 0], false)}>
                <Mountain size={12} /> 殿顶鸟瞰全景
              </button>
            </div>
          </div>

          <div>
            <div className="sec-title">
              <span>实时昼夜与天气 · Atmosphere</span>
            </div>
            <div className="chip-grid">
              <button className={`chip-btn ${weather === "lantern" ? "on" : ""}`} onClick={() => setWeather("lantern")}>
                <Sparkles size={13} /> 元宵灯夜
              </button>
              <button className={`chip-btn ${weather === "dawn" ? "on" : ""}`} onClick={() => setWeather("dawn")}>
                <Sunrise size={13} /> 晨曦金阳
              </button>
              <button className={`chip-btn ${weather === "noon" ? "on" : ""}`} onClick={() => setWeather("noon")}>
                <Sun size={13} /> 正午晴空
              </button>
              <button className={`chip-btn ${weather === "snow" ? "on" : ""}`} onClick={() => setWeather("snow")}>
                <Snowflake size={13} /> 紫禁落雪
              </button>
            </div>
          </div>

          <div className="info-box" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <label style={{ display: "flex", justifyContent: "space-between", fontSize: 11, cursor: "pointer" }}>
              <span style={{ color: "#fde047", fontWeight: 700 }}>超清像素画质 (HiDPI + 4K 阴影)</span>
              <input type="checkbox" checked={ultraRes} onChange={(e) => setUltraRes(e.target.checked)} />
            </label>
            <div style={{ fontSize: 10.5, color: "#cbd5e1", lineHeight: 1.5 }}>
              • <strong>实体瓦片屋顶：</strong>四坡顺水 3D 瓦垄起伏 + 垂脊 + 檐口瓦当 + 哑光法线与积灰粗糙度贴图
              <br />• <strong>哑光柱墙质感：</strong>老漆木柱木纹龟裂贴图 + 红土灰泥宫墙肌理，彻底去除塑料高光
              <br />• <strong>精雕宫灯细部：</strong>六角红木雕框绢纱宫灯、流苏微风摆动、九龙丹陛、螭首栏板与铜缸青烟
            </div>
            <div className="mono" style={{ fontSize: 10, color: "#94a3b8" }}>
              {camPosText}
            </div>
          </div>
        </div>
      </aside>

      <div className="bottom-hint glass-hud">
        {fpMode ? (
          <>
            <span><span className="keycap">W A S D</span> 漫游登阶</span>
            <span><span className="keycap">拖拽鼠标</span> 环顾宫灯与斗拱</span>
            <span><span className="keycap">Shift</span> 疾行</span>
            <span><span className="keycap">E / Q</span> 凌空俯瞰</span>
          </>
        ) : (
          <>
            <span><span className="keycap">左键拖拽</span> 360° 环视</span>
            <span><span className="keycap">滚轮</span> 贴近观察宫灯与和玺彩画</span>
            <span>点击「宫灯与牌匾特写」近距离赏灯</span>
          </>
        )}
      </div>
    </div>
  );
};
