import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Compass, Eye, Footprints, Mountain, Snowflake, Sparkles, Sun, Sunrise } from "lucide-react";
import type { GameMonument, LivePerfStats, WeatherMood } from "../types";

interface GamePalaceViewProps {
  onPerf: (stats: LivePerfStats) => void;
}

// Procedural Canvas PBR Textures (0 network requests, crisp Chinese architectural craft)
function makeTileTexture(baseHex: string, hiHex: string, darkHex: string): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, 256, 256);
  // Tubular glazed roof tiles (筒瓦)
  for (let x = 0; x < 256; x += 16) {
    const g = ctx.createLinearGradient(x, 0, x + 16, 0);
    g.addColorStop(0, darkHex);
    g.addColorStop(0.35, hiHex);
    g.addColorStop(0.65, baseHex);
    g.addColorStop(1, darkHex);
    ctx.fillStyle = g;
    ctx.fillRect(x, 0, 16, 256);
  }
  // Horizontal overlapping tile joints
  ctx.fillStyle = "rgba(0,0,0,0.22)";
  for (let y = 0; y < 256; y += 24) {
    ctx.fillRect(0, y, 256, 2);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(10, 5);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeHexiDougongTexture(): THREE.CanvasTexture {
  // Authentic Qing Imperial Hexi Polychrome Architrave Painting (青绿和玺金龙彩画)
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 128;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#0b4f4a";
  ctx.fillRect(0, 0, 512, 128);
  // Royal cobalt blue central band
  ctx.fillStyle = "#163b7a";
  ctx.fillRect(0, 22, 512, 84);
  // Gold borders & cloud scroll motifs
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = 4;
  ctx.strokeRect(4, 10, 504, 108);
  ctx.strokeRect(12, 24, 488, 80);
  for (let x = 32; x < 500; x += 64) {
    ctx.fillStyle = "#10b981";
    ctx.beginPath();
    ctx.arc(x, 64, 22, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#fde047";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.arc(x, 64, 15, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(x, 64, 5, 0, Math.PI * 2);
    ctx.fill();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(5, 1);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeLatticeDoorTexture(): THREE.CanvasTexture {
  // Carved Golden-Red Imperial Lattice Doors (三交六椀菱花隔扇门)
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#8a1616";
  ctx.fillRect(0, 0, 256, 256);
  // Warm golden paper-screen upper window grid
  ctx.fillStyle = "#d99b43";
  ctx.fillRect(20, 18, 216, 146);
  ctx.strokeStyle = "#991b1b";
  ctx.lineWidth = 5;
  for (let x = 20; x <= 236; x += 27) {
    ctx.beginPath();
    ctx.moveTo(x, 18);
    ctx.lineTo(x, 164);
    ctx.stroke();
  }
  for (let y = 18; y <= 164; y += 24) {
    ctx.beginPath();
    ctx.moveTo(20, y);
    ctx.lineTo(236, y);
    ctx.stroke();
  }
  // Golden floral carvings on lower skirt panel
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = 3;
  ctx.strokeRect(18, 176, 220, 64);
  ctx.strokeRect(30, 186, 196, 44);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 1);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeMarbleTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#eceae4";
  ctx.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 180; i++) {
    ctx.strokeStyle = i % 2 === 0 ? "rgba(180,178,172,0.22)" : "rgba(255,255,255,0.35)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    const x0 = Math.random() * 256;
    const y0 = Math.random() * 256;
    ctx.moveTo(x0, y0);
    ctx.bezierCurveTo(x0 + 25, y0 + 12, x0 + 50, y0 - 15, x0 + 80, y0 + 18);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(148,142,132,0.28)";
  ctx.lineWidth = 2;
  for (let y = 0; y < 256; y += 64) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(256, y);
    ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(6, 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeCourtyardStoneTexture(): THREE.CanvasTexture {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#9c8d77";
  ctx.fillRect(0, 0, 256, 256);
  for (let y = 0; y < 256; y += 32) {
    for (let x = 0; x < 256; x += 32) {
      const v = 142 + ((x * 7 + y * 13) % 24);
      ctx.fillStyle = `rgb(${v}, ${v - 14}, ${v - 32})`;
      ctx.fillRect(x + 1, y + 1, 30, 30);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(28, 28);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// Custom Curved Chinese Hip Roof Geometry (凹曲重檐庑殿顶 + 飞檐翘角!)
function createCurvedHipRoofGeometry(
  wx: number,
  wz: number,
  height: number,
  ridgeX: number,
  segX = 36,
  segZ = 24
): THREE.BufferGeometry {
  const geom = new THREE.PlaneGeometry(wx, wz, segX, segZ);
  geom.rotateX(-Math.PI / 2);
  const pos = geom.attributes.position;
  const rxNorm = ridgeX / Math.max(wx, 0.01);

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const u = x / (wx * 0.5); // -1..1
    const v = z / (wz * 0.5); // -1..1
    const dxRidge = Math.max(0, Math.abs(u) - rxNorm) / Math.max(1 - rxNorm, 0.01);
    const s = Math.max(dxRidge, Math.abs(v)); // 0 at ridge, 1 at eave
    // Concave downward sweep (举折) + dramatic upturned corner eaves (飞檐翘角)
    const cornerLift = 0.85 * Math.pow(Math.abs(u), 3.2) * Math.pow(Math.abs(v), 3.2);
    const y = height * Math.pow(1 - s, 1.38) + cornerLift;
    pos.setY(i, y);
  }
  geom.computeVertexNormals();
  return geom;
}

// Custom Curved Conical Roof Geometry for Temple of Heaven (凹曲攒尖顶)
function createCurvedConeRoofGeometry(
  rBot: number,
  rTop: number,
  height: number,
  segR = 48,
  segH = 14
): THREE.BufferGeometry {
  const geom = new THREE.CylinderGeometry(rTop, rBot, height, segR, segH, true);
  geom.translate(0, height * 0.5, 0);
  const pos = geom.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const t = y / Math.max(height, 0.01); // 0 at eave, 1 at top
    const rOrig = Math.hypot(x, z);
    // Concave curve pulling mid-slope slightly inward & flaring outer eaves up
    const curve = 1.0 - 0.16 * Math.sin(t * Math.PI);
    const eaveFlare = (1 - t) * (1 - t) * 0.42;
    if (rOrig > 1e-4) {
      pos.setX(i, x * curve);
      pos.setZ(i, z * curve);
    }
    pos.setY(i, y + eaveFlare);
  }
  geom.computeVertexNormals();
  return geom;
}

function buildTaiheHallScene(
  root: THREE.Group,
  mats: {
    marble: THREE.MeshStandardMaterial;
    vermilion: THREE.MeshStandardMaterial;
    goldRoof: THREE.MeshStandardMaterial;
    hexi: THREE.MeshStandardMaterial;
    door: THREE.MeshStandardMaterial;
    goldMetal: THREE.MeshStandardMaterial;
    courtyard: THREE.MeshStandardMaterial;
    lanternMat: THREE.MeshStandardMaterial;
  }
) {
  // 1. Grand Courtyard Ground
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(160, 160), mats.courtyard);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  root.add(ground);

  // Imperial Marble Way leading to Taihe Hall
  const axisWay = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.14, 58), mats.marble);
  axisWay.position.set(0, 0.07, 42);
  axisWay.receiveShadow = true;
  root.add(axisWay);

  // 2. Three-Tier White Marble Sumeru Terrace (三层汉白玉须弥座丹陛)
  const tiers = [
    { w: 46, d: 28, h: 1.75, y: 0.875 },
    { w: 42, d: 24.4, h: 1.65, y: 2.575 },
    { w: 38, d: 20.8, h: 1.6, y: 4.2 },
  ];
  const postGeom = new THREE.BoxGeometry(0.28, 1.05, 0.28);
  const postPositions: THREE.Vector3[] = [];

  for (const t of tiers) {
    const base = new THREE.Mesh(new THREE.BoxGeometry(t.w, t.h, t.d), mats.marble);
    base.position.set(0, t.y, 0);
    base.castShadow = true;
    base.receiveShadow = true;
    root.add(base);

    // Marble balustrade posts (望柱) along all 4 edges
    const topY = t.y + t.h * 0.5 + 0.52;
    const hw = t.w * 0.5 - 0.35;
    const hd = t.d * 0.5 - 0.35;
    for (let x = -hw; x <= hw; x += 2.2) {
      if (Math.abs(x) > 4.2) postPositions.push(new THREE.Vector3(x, topY, hd));
      postPositions.push(new THREE.Vector3(x, topY, -hd));
    }
    for (let z = -hd + 2.2; z <= hd - 2.2; z += 2.2) {
      postPositions.push(new THREE.Vector3(-hw, topY, z));
      postPositions.push(new THREE.Vector3(hw, topY, z));
    }
    // Horizontal railing rails
    const railBack = new THREE.Mesh(new THREE.BoxGeometry(t.w - 0.5, 0.16, 0.14), mats.marble);
    railBack.position.set(0, topY + 0.15, -hd);
    root.add(railBack);
    for (const side of [-1, 1]) {
      const railS = new THREE.Mesh(new THREE.BoxGeometry(0.14, 0.16, t.d - 0.5), mats.marble);
      railS.position.set(side * hw, topY + 0.15, 0);
      root.add(railS);
      const railFrontPart = new THREE.Mesh(
        new THREE.BoxGeometry(hw - 4.4, 0.16, 0.14),
        mats.marble
      );
      railFrontPart.position.set(side * (4.4 + (hw - 4.4) * 0.5), topY + 0.15, hd);
      root.add(railFrontPart);
    }
  }

  const instPosts = new THREE.InstancedMesh(postGeom, mats.marble, postPositions.length);
  const dummy = new THREE.Object3D();
  postPositions.forEach((p, idx) => {
    dummy.position.copy(p);
    dummy.updateMatrix();
    instPosts.setMatrixAt(idx, dummy.matrix);
  });
  instPosts.castShadow = true;
  root.add(instPosts);

  // Central Walkable Imperial Staircase + Carved Dragon Carpet Ramp (丹陛御路)
  const numSteps = 22;
  for (let i = 0; i < numSteps; i++) {
    const frac = (i + 1) / numSteps;
    const sy = frac * 5.0;
    const sz = 21.5 - frac * 11.1;
    const step = new THREE.Mesh(new THREE.BoxGeometry(8.6, sy, 0.56), mats.marble);
    step.position.set(0, sy * 0.5, sz);
    step.receiveShadow = true;
    step.castShadow = true;
    root.add(step);
  }
  // Carved central Dragon Ramp slab
  const ramp = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.25, 12.2), mats.marble);
  ramp.position.set(0, 2.65, 16.0);
  ramp.rotation.x = Math.atan2(5.0, 11.1);
  root.add(ramp);

  // 3. Palace Main Body + Lattice Doors + 36 Vermilion Colonnade Pillars (朱红金柱)
  const floorY = 5.0;
  const coreWall = new THREE.Mesh(new THREE.BoxGeometry(30.5, 7.6, 13.8), mats.door);
  coreWall.position.set(0, floorY + 3.8, 0);
  coreWall.castShadow = true;
  coreWall.receiveShadow = true;
  root.add(coreWall);

  const colGeom = new THREE.CylinderGeometry(0.42, 0.45, 7.8, 16);
  const plinthGeom = new THREE.CylinderGeometry(0.58, 0.64, 0.35, 16);
  const colPositions: THREE.Vector3[] = [];
  for (let x = -15.6; x <= 15.7; x += 3.12) {
    colPositions.push(new THREE.Vector3(x, floorY + 3.9, 7.6));
    colPositions.push(new THREE.Vector3(x, floorY + 3.9, -7.6));
  }
  for (let z = -4.6; z <= 4.7; z += 3.1) {
    colPositions.push(new THREE.Vector3(-15.6, floorY + 3.9, z));
    colPositions.push(new THREE.Vector3(15.6, floorY + 3.9, z));
  }
  const instCols = new THREE.InstancedMesh(colGeom, mats.vermilion, colPositions.length);
  const instPlinths = new THREE.InstancedMesh(plinthGeom, mats.marble, colPositions.length);
  colPositions.forEach((p, i) => {
    dummy.position.copy(p);
    dummy.updateMatrix();
    instCols.setMatrixAt(i, dummy.matrix);
    dummy.position.set(p.x, floorY + 0.18, p.z);
    dummy.updateMatrix();
    instPlinths.setMatrixAt(i, dummy.matrix);
  });
  instCols.castShadow = true;
  root.add(instCols, instPlinths);

  // 4. Painted Hexi Architrave + Instanced Dougong Bracket Sets (青绿和玺彩画额枋与斗拱)
  const archLower = new THREE.Mesh(new THREE.BoxGeometry(32.8, 1.35, 16.4), mats.hexi);
  archLower.position.set(0, floorY + 8.15, 0);
  archLower.castShadow = true;
  root.add(archLower);

  const dgGeom = new THREE.BoxGeometry(0.62, 0.68, 0.95);
  const dgPos: THREE.Vector3[] = [];
  for (let x = -16.2; x <= 16.2; x += 1.35) {
    dgPos.push(new THREE.Vector3(x, floorY + 9.05, 8.35));
    dgPos.push(new THREE.Vector3(x, floorY + 9.05, -8.35));
  }
  for (let z = -7.6; z <= 7.6; z += 1.35) {
    dgPos.push(new THREE.Vector3(-16.5, floorY + 9.05, z));
    dgPos.push(new THREE.Vector3(16.5, floorY + 9.05, z));
  }
  const instDg = new THREE.InstancedMesh(dgGeom, mats.hexi, dgPos.length);
  dgPos.forEach((p, i) => {
    dummy.position.copy(p);
    dummy.updateMatrix();
    instDg.setMatrixAt(i, dummy.matrix);
  });
  root.add(instDg);

  // 5. Lower Sweeping Golden Glazed Hip Roof (下层重檐鎏金琉璃瓦)
  const lowerRoof = new THREE.Mesh(createCurvedHipRoofGeometry(39.2, 22.8, 3.8, 22.0), mats.goldRoof);
  lowerRoof.position.set(0, floorY + 9.25, 0);
  lowerRoof.castShadow = true;
  lowerRoof.receiveShadow = true;
  root.add(lowerRoof);

  // Upper Clerestory + Second Hexi Dougong Band
  const upperBody = new THREE.Mesh(new THREE.BoxGeometry(25.8, 2.8, 11.4), mats.vermilion);
  upperBody.position.set(0, floorY + 13.1, 0);
  root.add(upperBody);

  const archUpper = new THREE.Mesh(new THREE.BoxGeometry(26.8, 1.05, 12.2), mats.hexi);
  archUpper.position.set(0, floorY + 14.8, 0);
  root.add(archUpper);

  // Upper Grand Double-Eave Hip Roof (上层重檐庑殿顶)
  const upperRoof = new THREE.Mesh(createCurvedHipRoofGeometry(33.4, 18.6, 5.4, 17.5), mats.goldRoof);
  upperRoof.position.set(0, floorY + 15.1, 0);
  upperRoof.castShadow = true;
  root.add(upperRoof);

  // Main Golden Ridge + Chiwen Dragon Ornaments (正脊与琉璃吻兽)
  const ridge = new THREE.Mesh(new THREE.BoxGeometry(17.8, 0.72, 0.65), mats.goldMetal);
  ridge.position.set(0, floorY + 20.65, 0);
  root.add(ridge);
  for (const s of [-1, 1]) {
    const chiwen = new THREE.Mesh(new THREE.BoxGeometry(0.95, 1.65, 0.8), mats.goldMetal);
    chiwen.position.set(s * 8.8, floorY + 21.35, 0);
    root.add(chiwen);
  }

  // 6. Imperial Courtyard Props: Bronze Incense Cauldron, Sundial, Glowing Palace Lanterns, Crimson Precinct Wall
  for (const s of [-1, 1]) {
    // Gilded bronze cauldron on marble plinth
    const ped = new THREE.Mesh(new THREE.CylinderGeometry(0.7, 0.85, 0.9, 12), mats.marble);
    ped.position.set(s * 9.5, 5.45, 9.8);
    root.add(ped);
    const urn = new THREE.Mesh(new THREE.SphereGeometry(0.65, 16, 12), mats.goldMetal);
    urn.position.set(s * 9.5, 6.25, 9.8);
    root.add(urn);

    // Palace lanterns hanging under front colonnade eaves
    for (const lx of [-12, -6, 6, 12]) {
      const lan = new THREE.Mesh(new THREE.SphereGeometry(0.38, 12, 10), mats.lanternMat);
      lan.scale.set(0.9, 1.25, 0.9);
      lan.position.set(lx, floorY + 7.2, 8.2);
      root.add(lan);
    }
  }

  // Distant Crimson Palace Enclosure Walls (朱红宫墙)
  const wallBack = new THREE.Mesh(new THREE.BoxGeometry(118, 6.5, 2.2), mats.vermilion);
  wallBack.position.set(0, 3.25, -42);
  root.add(wallBack);
  const wallCapBack = new THREE.Mesh(new THREE.BoxGeometry(120, 0.9, 2.8), mats.goldRoof);
  wallCapBack.position.set(0, 6.85, -42);
  root.add(wallCapBack);
  for (const s of [-1, 1]) {
    const wallSide = new THREE.Mesh(new THREE.BoxGeometry(2.2, 6.5, 100), mats.vermilion);
    wallSide.position.set(s * 58, 3.25, 8);
    root.add(wallSide);
    const capSide = new THREE.Mesh(new THREE.BoxGeometry(2.8, 0.9, 102), mats.goldRoof);
    capSide.position.set(s * 58, 6.85, 8);
    root.add(capSide);
  }
}

function buildQinianHallScene(
  root: THREE.Group,
  mats: {
    marble: THREE.MeshStandardMaterial;
    vermilion: THREE.MeshStandardMaterial;
    azureRoof: THREE.MeshStandardMaterial;
    hexi: THREE.MeshStandardMaterial;
    door: THREE.MeshStandardMaterial;
    goldMetal: THREE.MeshStandardMaterial;
    courtyard: THREE.MeshStandardMaterial;
    lanternMat: THREE.MeshStandardMaterial;
    pineMat: THREE.MeshStandardMaterial;
    barkMat: THREE.MeshStandardMaterial;
  }
) {
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(160, 160), mats.courtyard);
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  root.add(ground);

  // 3-Tier Concentric Circular White Marble Qigu Altar (三层汉白玉祈谷坛)
  const tiers = [
    { r: 22.5, h: 1.65, y: 0.825 },
    { r: 18.6, h: 1.65, y: 2.475 },
    { r: 14.8, h: 1.65, y: 4.125 },
  ];
  const postGeom = new THREE.BoxGeometry(0.26, 1.0, 0.26);
  const postPos: THREE.Vector3[] = [];
  for (const t of tiers) {
    const cyl = new THREE.Mesh(new THREE.CylinderGeometry(t.r, t.r + 0.3, t.h, 64), mats.marble);
    cyl.position.set(0, t.y, 0);
    cyl.castShadow = true;
    cyl.receiveShadow = true;
    root.add(cyl);

    const nPosts = Math.round(t.r * 3.0);
    const topY = t.y + t.h * 0.5 + 0.5;
    for (let i = 0; i < nPosts; i++) {
      const a = (i / nPosts) * Math.PI * 2;
      // Leave south staircase opening around a = PI/2 (+Z)
      const z = Math.sin(a) * (t.r - 0.35);
      const x = Math.cos(a) * (t.r - 0.35);
      if (z > 0 && Math.abs(x) < 3.6) continue;
      postPos.push(new THREE.Vector3(x, topY, z));
    }
  }
  const instPosts = new THREE.InstancedMesh(postGeom, mats.marble, postPos.length);
  const dummy = new THREE.Object3D();
  postPos.forEach((p, i) => {
    dummy.position.copy(p);
    dummy.updateMatrix();
    instPosts.setMatrixAt(i, dummy.matrix);
  });
  root.add(instPosts);

  // Walkable South Staircase onto Qigu Altar
  for (let i = 0; i < 20; i++) {
    const frac = (i + 1) / 20;
    const sy = frac * 4.95;
    const sz = 26.2 - frac * 11.8;
    const step = new THREE.Mesh(new THREE.BoxGeometry(6.8, sy, 0.62), mats.marble);
    step.position.set(0, sy * 0.5, sz);
    step.receiveShadow = true;
    root.add(step);
  }

  // Circular Vermilion Hall + 24 Outer Pillars + Carved Doors
  const floorY = 4.95;
  const hallCore = new THREE.Mesh(new THREE.CylinderGeometry(9.4, 9.4, 6.8, 36), mats.door);
  hallCore.position.set(0, floorY + 3.4, 0);
  hallCore.castShadow = true;
  root.add(hallCore);

  const colGeom = new THREE.CylinderGeometry(0.36, 0.38, 7.0, 14);
  const instCols = new THREE.InstancedMesh(colGeom, mats.vermilion, 24);
  for (let i = 0; i < 24; i++) {
    const a = (i / 24) * Math.PI * 2;
    dummy.position.set(Math.cos(a) * 10.3, floorY + 3.5, Math.sin(a) * 10.3);
    dummy.updateMatrix();
    instCols.setMatrixAt(i, dummy.matrix);
  }
  instCols.castShadow = true;
  root.add(instCols);

  // Hexi Dougong Frieze Ring
  const frieze1 = new THREE.Mesh(new THREE.CylinderGeometry(10.8, 10.6, 1.3, 40), mats.hexi);
  frieze1.position.set(0, floorY + 7.2, 0);
  root.add(frieze1);

  // Triple-Eave Royal Azure Conical Roofs (三重檐霁蓝琉璃瓦)
  const roof1 = new THREE.Mesh(createCurvedConeRoofGeometry(13.2, 8.6, 4.4), mats.azureRoof);
  roof1.position.set(0, floorY + 7.7, 0);
  roof1.castShadow = true;
  root.add(roof1);

  const midWall = new THREE.Mesh(new THREE.CylinderGeometry(7.9, 7.9, 2.2, 32), mats.vermilion);
  midWall.position.set(0, floorY + 12.6, 0);
  root.add(midWall);

  const frieze2 = new THREE.Mesh(new THREE.CylinderGeometry(8.3, 8.2, 0.9, 32), mats.hexi);
  frieze2.position.set(0, floorY + 13.8, 0);
  root.add(frieze2);

  const roof2 = new THREE.Mesh(createCurvedConeRoofGeometry(10.3, 5.8, 4.2), mats.azureRoof);
  roof2.position.set(0, floorY + 14.1, 0);
  roof2.castShadow = true;
  root.add(roof2);

  const topDrum = new THREE.Mesh(new THREE.CylinderGeometry(5.2, 5.2, 1.6, 28), mats.hexi);
  topDrum.position.set(0, floorY + 18.6, 0);
  root.add(topDrum);

  const roof3 = new THREE.Mesh(createCurvedConeRoofGeometry(7.3, 0.45, 5.2), mats.azureRoof);
  roof3.position.set(0, floorY + 19.2, 0);
  roof3.castShadow = true;
  root.add(roof3);

  // Gilded Finial Spire (鎏金宝顶)
  const finial = new THREE.Mesh(new THREE.SphereGeometry(0.95, 20, 16), mats.goldMetal);
  finial.scale.set(0.9, 1.65, 0.9);
  finial.position.set(0, floorY + 25.1, 0);
  root.add(finial);

  // Surrounding Ancient Ming Cypress Forest (明清古柏林海)
  const nTrees = 44;
  const trunkInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.32, 0.48, 3.4, 8), mats.barkMat, nTrees);
  const crownInst = new THREE.InstancedMesh(new THREE.ConeGeometry(2.4, 7.5, 10), mats.pineMat, nTrees);
  for (let i = 0; i < nTrees; i++) {
    const a = (i / nTrees) * Math.PI * 2;
    const rad = 34 + (i % 3) * 7.5;
    const x = Math.cos(a) * rad;
    const z = Math.sin(a) * rad;
    if (z > 24 && Math.abs(x) < 7) continue;
    dummy.position.set(x, 1.7, z);
    dummy.scale.set(1, 1, 1);
    dummy.updateMatrix();
    trunkInst.setMatrixAt(i, dummy.matrix);
    dummy.position.set(x, 6.2, z);
    dummy.scale.set(0.85 + (i % 3) * 0.2, 0.9 + (i % 4) * 0.14, 0.85 + (i % 3) * 0.2);
    dummy.updateMatrix();
    crownInst.setMatrixAt(i, dummy.matrix);
  }
  crownInst.castShadow = true;
  root.add(trunkInst, crownInst);
}

export const GamePalaceView: React.FC<GamePalaceViewProps> = ({ onPerf }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [monument, setMonument] = useState<GameMonument>("taihe");
  const [weather, setWeather] = useState<WeatherMood>("dawn");
  const [fpMode, setFpMode] = useState(false);
  const [camPosText, setCamPosText] = useState("X: 0.0  Y: 7.0  Z: 34.0");

  const fpModeRef = useRef(fpMode);
  fpModeRef.current = fpMode;
  const monumentRef = useRef(monument);
  monumentRef.current = monument;

  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const fpAnglesRef = useRef({ yaw: 0, pitch: -0.05 });

  // Ground elevation collision function so player walks smoothly UP the 3-tier marble stairs!
  const getGroundY = (x: number, z: number, mon: GameMonument): number => {
    if (mon === "taihe") {
      if (Math.abs(x) <= 4.3 && z >= 10.2 && z <= 21.8) {
        const frac = Math.min(1, Math.max(0, (21.8 - z) / 11.6));
        return frac * 5.0;
      }
      if (Math.abs(x) <= 19.0 && Math.abs(z) <= 10.4) return 5.0;
      if (Math.abs(x) <= 21.0 && Math.abs(z) <= 12.2) return 3.4;
      if (Math.abs(x) <= 23.0 && Math.abs(z) <= 14.0) return 1.75;
      return 0.0;
    } else {
      const r = Math.hypot(x, z);
      if (Math.abs(x) <= 3.5 && z >= 14.2 && z <= 26.4) {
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
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(el.clientWidth, el.clientHeight);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    el.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(56, el.clientWidth / el.clientHeight, 0.2, 420);
    camera.position.set(22, 13, 38);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.07;
    controls.target.set(0, 8, 0);
    controls.maxPolarAngle = Math.PI * 0.495;
    controls.minDistance = 6;
    controls.maxDistance = 95;
    controlsRef.current = controls;

    // Lights
    const hemiLight = new THREE.HemisphereLight(0xffeacc, 0x3b2f2a, 1.15);
    scene.add(hemiLight);
    const sunLight = new THREE.DirectionalLight(0xfff0d4, 2.3);
    sunLight.position.set(36, 48, 34);
    sunLight.castShadow = true;
    sunLight.shadow.mapSize.set(2048, 2048);
    sunLight.shadow.camera.near = 5;
    sunLight.shadow.camera.far = 160;
    const sc = 56;
    sunLight.shadow.camera.left = -sc;
    sunLight.shadow.camera.right = sc;
    sunLight.shadow.camera.top = sc;
    sunLight.shadow.camera.bottom = -sc;
    scene.add(sunLight);

    const lanternGlow = new THREE.PointLight(0xff8c24, 0, 52, 1.4);
    lanternGlow.position.set(0, 12, 12);
    scene.add(lanternGlow);

    // Materials with Procedural PBR Textures
    const mats = {
      marble: new THREE.MeshStandardMaterial({ map: makeMarbleTexture(), roughness: 0.48, metalness: 0.05 }),
      vermilion: new THREE.MeshStandardMaterial({ color: 0xa81c1c, roughness: 0.55, metalness: 0.06 }),
      goldRoof: new THREE.MeshStandardMaterial({
        map: makeTileTexture("#dfa010", "#fde047", "#9a6306"),
        roughness: 0.28,
        metalness: 0.35,
      }),
      azureRoof: new THREE.MeshStandardMaterial({
        map: makeTileTexture("#1d4ed8", "#60a5fa", "#1e3a8a"),
        roughness: 0.25,
        metalness: 0.32,
      }),
      hexi: new THREE.MeshStandardMaterial({ map: makeHexiDougongTexture(), roughness: 0.48, metalness: 0.14 }),
      door: new THREE.MeshStandardMaterial({ map: makeLatticeDoorTexture(), roughness: 0.52, metalness: 0.1 }),
      goldMetal: new THREE.MeshStandardMaterial({ color: 0xfacc15, roughness: 0.22, metalness: 0.85 }),
      courtyard: new THREE.MeshStandardMaterial({ map: makeCourtyardStoneTexture(), roughness: 0.88, metalness: 0.02 }),
      lanternMat: new THREE.MeshStandardMaterial({
        color: 0xdc2626,
        emissive: 0xff6b1a,
        emissiveIntensity: 0.3,
        roughness: 0.4,
      }),
      pineMat: new THREE.MeshStandardMaterial({ color: 0x165e33, roughness: 0.88 }),
      barkMat: new THREE.MeshStandardMaterial({ color: 0x4b3324, roughness: 0.95 }),
    };

    const monumentGroup = new THREE.Group();
    scene.add(monumentGroup);
    if (monument === "taihe") {
      buildTaiheHallScene(monumentGroup, mats);
    } else {
      buildQinianHallScene(monumentGroup, mats);
    }

    // Animated Snowfall Particles (for Snow Mood)
    const snowCnt = 1800;
    const snowPos = new Float32Array(snowCnt * 3);
    for (let i = 0; i < snowCnt; i++) {
      snowPos[i * 3] = (Math.random() - 0.5) * 120;
      snowPos[i * 3 + 1] = Math.random() * 48;
      snowPos[i * 3 + 2] = (Math.random() - 0.5) * 120;
    }
    const snowGeom = new THREE.BufferGeometry();
    snowGeom.setAttribute("position", new THREE.BufferAttribute(snowPos, 3));
    const snowPts = new THREE.Points(
      snowGeom,
      new THREE.PointsMaterial({ color: 0xffffff, size: 0.35, transparent: true, opacity: 0.85 })
    );
    snowPts.visible = weather === "snow";
    scene.add(snowPts);

    // Apply Atmosphere & Lighting Preset
    if (weather === "dawn") {
      scene.background = new THREE.Color(0x2d1e2f);
      scene.fog = new THREE.FogExp2(0x3a2531, 0.0065);
      sunLight.color.setHex(0xffc77d);
      sunLight.intensity = 2.4;
      sunLight.position.set(42, 26, 36);
      hemiLight.color.setHex(0xffd7a8);
      hemiLight.intensity = 1.1;
      lanternGlow.intensity = 6;
      mats.lanternMat.emissiveIntensity = 0.8;
    } else if (weather === "noon") {
      scene.background = new THREE.Color(0x5b9bd5);
      scene.fog = new THREE.FogExp2(0x7eb2df, 0.0042);
      sunLight.color.setHex(0xfffaf0);
      sunLight.intensity = 2.6;
      sunLight.position.set(22, 60, 28);
      hemiLight.color.setHex(0xdbeafe);
      hemiLight.intensity = 1.3;
      lanternGlow.intensity = 0;
      mats.lanternMat.emissiveIntensity = 0.1;
    } else if (weather === "snow") {
      scene.background = new THREE.Color(0x3b4859);
      scene.fog = new THREE.FogExp2(0x4b5a6e, 0.011);
      sunLight.color.setHex(0xe2e8f0);
      sunLight.intensity = 1.65;
      sunLight.position.set(-20, 44, 30);
      hemiLight.color.setHex(0xcbd5e1);
      hemiLight.intensity = 1.35;
      lanternGlow.intensity = 10;
      mats.lanternMat.emissiveIntensity = 1.2;
    } else {
      // Lantern Night (元宵灯夜)
      scene.background = new THREE.Color(0x090b18);
      scene.fog = new THREE.FogExp2(0x0c1024, 0.0085);
      sunLight.color.setHex(0x8bb4ff);
      sunLight.intensity = 0.72;
      sunLight.position.set(-30, 46, -24);
      hemiLight.color.setHex(0x2c3c6b);
      hemiLight.intensity = 0.65;
      lanternGlow.intensity = 38;
      mats.lanternMat.emissiveIntensity = 3.2;
    }

    // Keyboard + Mouse-Drag First-Person Game Controls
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

    let rafId = 0;
    let prev = performance.now();
    let fpsFrames = 0;
    let fpsClock = prev;

    const animate = (now: number) => {
      const dt = Math.min(0.06, (now - prev) / 1000);
      prev = now;

      if (snowPts.visible) {
        const arr = snowGeom.attributes.position.array as Float32Array;
        for (let i = 0; i < snowCnt; i++) {
          arr[i * 3 + 1] -= dt * 4.2;
          arr[i * 3] += Math.sin(now * 0.001 + i) * dt * 0.6;
          if (arr[i * 3 + 1] < 0) arr[i * 3 + 1] = 46;
        }
        snowGeom.attributes.position.needsUpdate = true;
      }

      if (fpModeRef.current) {
        controls.enabled = false;
        const speed = (keys.has("ShiftLeft") || keys.has("ShiftRight") ? 18 : 9.5) * dt;
        const { yaw, pitch } = fpAnglesRef.current;
        const fwd = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
        const right = new THREE.Vector3(Math.cos(yaw), 0, -Math.sin(yaw));

        if (keys.has("KeyW") || keys.has("ArrowUp")) camera.position.addScaledVector(fwd, speed);
        if (keys.has("KeyS") || keys.has("ArrowDown")) camera.position.addScaledVector(fwd, -speed);
        if (keys.has("KeyD") || keys.has("ArrowRight")) camera.position.addScaledVector(right, speed);
        if (keys.has("KeyA") || keys.has("ArrowLeft")) camera.position.addScaledVector(right, -speed);

        camera.position.x = Math.max(-54, Math.min(54, camera.position.x));
        camera.position.z = Math.max(-38, Math.min(62, camera.position.z));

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
          vramNote: "云端 GPU 0 算力 (纯前端 WebGL)",
        });
        setCamPosText(
          `X:${camera.position.x.toFixed(1)}  Y:${camera.position.y.toFixed(1)}  Z:${camera.position.z.toFixed(1)}`
        );
      }

      rafId = requestAnimationFrame(animate);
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
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === el) el.removeChild(renderer.domElement);
    };
  }, [monument, weather, onPerf]);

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
            <Footprints size={15} /> 路线一 · 3D 游戏引擎漫游
          </span>
          <span className="mono" style={{ fontSize: 10, color: "#34d399" }}>
            0 云端算力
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
                  三层汉白玉须弥座 · 36 朱红金柱 · 青绿和玺斗拱 · 飞檐翘角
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
                  三层圆形汉白玉祈谷坛 · 霁蓝琉璃瓦 · 古柏林海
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
                onClick={() => jumpView([22, 13, 38], [0, 8, 0], false)}
              >
                <Eye size={13} /> 自由轨道环视
              </button>
            </div>
          </div>

          <div>
            <div className="sec-title">
              <span>一键机位传送 · Viewpoints</span>
            </div>
            <div className="chip-grid">
              <button className="chip-btn" onClick={() => jumpView([0, 1.85, 24], [0, 9, 0], true)}>
                <Compass size={12} /> 步入丹陛台阶
              </button>
              <button className="chip-btn" onClick={() => jumpView([8, 6.85, 11.5], [0, 13, 2], true)}>
                <Sparkles size={12} /> 仰视斗拱飞檐
              </button>
              <button className="chip-btn" onClick={() => jumpView([28, 22, 34], [0, 8, 0], false)}>
                <Mountain size={12} /> 殿顶鸟瞰全景
              </button>
              <button className="chip-btn" onClick={() => jumpView([-20, 7, 26], [0, 10, 0], false)}>
                <Eye size={12} /> 侧翼翘角特写
              </button>
            </div>
          </div>

          <div>
            <div className="sec-title">
              <span>实时昼夜与天气 · Atmosphere</span>
            </div>
            <div className="chip-grid">
              <button className={`chip-btn ${weather === "dawn" ? "on" : ""}`} onClick={() => setWeather("dawn")}>
                <Sunrise size={13} /> 晨曦金阳
              </button>
              <button className={`chip-btn ${weather === "noon" ? "on" : ""}`} onClick={() => setWeather("noon")}>
                <Sun size={13} /> 正午晴空
              </button>
              <button className={`chip-btn ${weather === "snow" ? "on" : ""}`} onClick={() => setWeather("snow")}>
                <Snowflake size={13} /> 紫禁落雪
              </button>
              <button className={`chip-btn ${weather === "lantern" ? "on" : ""}`} onClick={() => setWeather("lantern")}>
                <Sparkles size={13} /> 元宵灯夜
              </button>
            </div>
          </div>

          <div className="info-box">
            <div style={{ fontWeight: 700, color: "#fde047", marginBottom: 4 }}>技术特点（路线一）</div>
            <div>• <strong>引擎：</strong>Three.js PBR + Canvas 彩画纹样 + InstancedMesh 斗拱</div>
            <div>• <strong>碰撞：</strong>支持真实拾级而上登三层汉白玉丹陛</div>
            <div>• <strong>云端算力：</strong><span style={{ color: "#34d399" }}>0 GPU（Cloudflare 纯静态托管）</span></div>
            <div className="mono" style={{ marginTop: 5, fontSize: 10, color: "#94a3b8" }}>
              {camPosText}
            </div>
          </div>
        </div>
      </aside>

      <div className="bottom-hint glass-hud">
        {fpMode ? (
          <>
            <span><span className="keycap">W A S D</span> 漫游登阶</span>
            <span><span className="keycap">拖拽鼠标</span> 环顾四周</span>
            <span><span className="keycap">Shift</span> 疾行</span>
            <span><span className="keycap">E / Q</span> 凌空俯瞰</span>
          </>
        ) : (
          <>
            <span><span className="keycap">左键拖拽</span> 360° 环视</span>
            <span><span className="keycap">滚轮</span> 缩放细节</span>
            <span>点击左侧「第一人称漫游」像 3D 游戏一样走上太和殿丹陛</span>
          </>
        )}
      </div>
    </div>
  );
};
