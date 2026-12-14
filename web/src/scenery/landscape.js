import * as THREE from 'three';
import { Rng } from '../sim/rng.js';
import { rightOf } from '../sim/track.js';
import { asphaltTexture, grassTexture, gravelTexture, signTexture } from './textures.js';

const UP = new THREE.Vector3(0, 1, 0);
let sharedMaterials = null;

function materials(cfg) {
  if (sharedMaterials) return sharedMaterials;
  const grass = grassTexture();
  grass.repeat.set(700, 700);
  const offset = (factor) => ({ polygonOffset: true, polygonOffsetFactor: factor, polygonOffsetUnits: factor });
  const signMaterial = (texture) => new THREE.MeshStandardMaterial({ map: texture, emissiveMap: texture, emissive: 0xffffff, emissiveIntensity: 0.25, roughness: 0.5 });
  sharedMaterials = {
    asphalt: new THREE.MeshStandardMaterial({ map: asphaltTexture(), roughness: 0.92, ...offset(-2) }),
    gravel: new THREE.MeshStandardMaterial({ map: gravelTexture(), roughness: 1, ...offset(-1) }),
    paint: new THREE.MeshStandardMaterial({ color: 0xf2f2ee, roughness: 0.55, ...offset(-4) }),
    meadow: new THREE.MeshStandardMaterial({ map: grass, vertexColors: true, roughness: 1 }),
    trunk: new THREE.MeshStandardMaterial({ color: 0x5b3f2a, roughness: 1, flatShading: true }),
    foliage: new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.85, flatShading: true }),
    rock: new THREE.MeshStandardMaterial({ color: 0x8d8a83, roughness: 0.95, flatShading: true }),
    mountain: new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 1, flatShading: true, side: THREE.DoubleSide }),
    post: new THREE.MeshStandardMaterial({ color: 0xf0f0f0, roughness: 0.5 }),
    postBand: new THREE.MeshStandardMaterial({ color: 0x151515, roughness: 0.6 }),
    reflector: new THREE.MeshStandardMaterial({ color: 0xff7a00, emissive: 0xff6a00, emissiveIntensity: 1.2 }),
    metal: new THREE.MeshStandardMaterial({ color: 0x9aa0a6, roughness: 0.35, metalness: 0.9 }),
    sign: {
      '-1': signMaterial(signTexture(cfg.colors.signLeft, -1)),
      1: signMaterial(signTexture(cfg.colors.signRight, 1)),
    },
  };
  return sharedMaterials;
}

function addRibbon(track, from, to, left, right, y, vScale, target) {
  const base = target.positions.length / 3;
  for (let i = from; i <= to; i++) {
    const [rx, rz] = rightOf(track.headings[i]);
    target.positions.push(track.xs[i] + left * rx, y, track.zs[i] + left * rz, track.xs[i] + right * rx, y, track.zs[i] + right * rz);
    target.uvs.push(0, i / vScale, 1, i / vScale);
  }
  for (let k = 0; k < to - from; k++) {
    const a = base + 2 * k;
    target.indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
  }
}

function ribbonMesh(ribbon, material) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(ribbon.positions, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(ribbon.uvs, 2));
  geometry.setIndex(ribbon.indices);
  geometry.computeVertexNormals();
  const mesh = new THREE.Mesh(geometry, material);
  mesh.receiveShadow = true;
  return mesh;
}

const emptyRibbon = () => ({ positions: [], uvs: [], indices: [] });

function bounds(track) {
  let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < track.n; i++) {
    minX = Math.min(minX, track.xs[i]);
    maxX = Math.max(maxX, track.xs[i]);
    minZ = Math.min(minZ, track.zs[i]);
    maxZ = Math.max(maxZ, track.zs[i]);
  }
  return { cx: (minX + maxX) / 2, cz: (minZ + maxZ) / 2, radius: Math.hypot(maxX - minX, maxZ - minZ) / 2 };
}

function clearance(track) {
  const samples = [];
  for (let i = 0; i < track.n; i += 4) samples.push(track.xs[i], track.zs[i]);
  return (x, z, margin) => {
    const limit = margin * margin;
    for (let k = 0; k < samples.length; k += 2) {
      const dx = x - samples[k];
      const dz = z - samples[k + 1];
      if (dx * dx + dz * dz < limit) return false;
    }
    return true;
  };
}

function buildRoad(track, cfg, m) {
  const half = track.width / 2;
  const group = new THREE.Group();
  const gravel = emptyRibbon();
  addRibbon(track, 0, track.n - 1, -half - 1.4, -half + 0.1, 0.015, 6, gravel);
  addRibbon(track, 0, track.n - 1, half - 0.1, half + 1.4, 0.015, 6, gravel);
  const asphalt = emptyRibbon();
  addRibbon(track, 0, track.n - 1, -half, half, 0.03, 10, asphalt);
  const paint = emptyRibbon();
  addRibbon(track, 0, track.n - 1, -half + 0.25, -half + 0.43, 0.045, 10, paint);
  addRibbon(track, 0, track.n - 1, half - 0.43, half - 0.25, 0.045, 10, paint);
  const period = cfg.track.dashLength + cfg.track.dashGap;
  for (let s = 0; s + cfg.track.dashLength < track.n; s += period) {
    addRibbon(track, s, s + cfg.track.dashLength, -0.08, 0.08, 0.045, 10, paint);
  }
  group.add(ribbonMesh(gravel, m.gravel), ribbonMesh(asphalt, m.asphalt), ribbonMesh(paint, m.paint));
  return group;
}

function buildMeadow({ cx, cz }, rng, m) {
  const geometry = new THREE.PlaneGeometry(7000, 7000, 140, 140).rotateX(-Math.PI / 2).translate(cx, 0, cz);
  const position = geometry.attributes.position;
  const dark = new THREE.Color(0x5f7f3a);
  const light = new THREE.Color(0xa9b863);
  const color = new THREE.Color();
  const phase = [rng.range(0, 6), rng.range(0, 6), rng.range(0, 6)];
  const colors = [];
  for (let k = 0; k < position.count; k++) {
    const x = position.getX(k);
    const z = position.getZ(k);
    const n = 0.5
      + 0.22 * Math.sin(x * 0.006 + phase[0]) * Math.cos(z * 0.005 + phase[1])
      + 0.18 * Math.sin((x + z) * 0.017 + phase[2])
      + 0.1 * Math.sin(x * 0.041 - z * 0.033);
    color.copy(dark).lerp(light, THREE.MathUtils.clamp(n, 0, 1));
    colors.push(color.r, color.g, color.b);
  }
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  const meadow = new THREE.Mesh(geometry, m.meadow);
  meadow.receiveShadow = true;
  return meadow;
}

function buildPosts(track, m) {
  const half = track.width / 2;
  const capacity = 2 * Math.ceil(track.n / 25);
  const parts = [
    [new THREE.BoxGeometry(0.12, 1.0, 0.12).translate(0, 0.5, 0), m.post],
    [new THREE.BoxGeometry(0.13, 0.2, 0.13).translate(0, 0.78, 0), m.postBand],
    [new THREE.BoxGeometry(0.03, 0.12, 0.07).translate(-0.07, 0.78, 0), m.reflector],
  ].map(([geometry, material]) => new THREE.InstancedMesh(geometry, material, capacity));
  const matrix = new THREE.Matrix4();
  const rotation = new THREE.Quaternion();
  const scale = new THREE.Vector3(1, 1, 1);
  let count = 0;
  for (let s = 0; s < track.n; s += 25) {
    const [rx, rz] = rightOf(track.headings[s]);
    rotation.setFromAxisAngle(UP, -track.headings[s]);
    for (const side of [-1, 1]) {
      const e = side * (half + 1.6);
      matrix.compose(new THREE.Vector3(track.xs[s] + e * rx, 0, track.zs[s] + e * rz), rotation, scale);
      parts.forEach((part) => part.setMatrixAt(count, matrix));
      count++;
    }
  }
  const group = new THREE.Group();
  for (const part of parts) {
    part.count = count;
    part.castShadow = true;
    group.add(part);
  }
  return group;
}

function buildSigns(track, m) {
  const group = new THREE.Group();
  const half = track.width / 2;
  for (const sign of track.signs) {
    const s = Math.max(0, Math.round(sign.s));
    const h = track.headings[s];
    const [rx, rz] = rightOf(h);
    const x = track.xs[s] + (half + 2) * rx;
    const z = track.zs[s] + (half + 2) * rz;
    const facing = Math.atan2(-Math.cos(h), -Math.sin(h));
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 3.6, 10), m.metal);
    pole.position.set(x, 1.8, z);
    const plate = new THREE.Mesh(new THREE.PlaneGeometry(3, 2), m.sign[sign.direction]);
    plate.position.set(x, 2.6, z);
    plate.rotation.y = facing;
    const back = new THREE.Mesh(new THREE.BoxGeometry(3.04, 2.04, 0.04), m.metal);
    back.position.set(x + 0.03 * Math.cos(h), 2.6, z + 0.03 * Math.sin(h));
    back.rotation.y = facing;
    for (const part of [pole, plate, back]) {
      part.castShadow = true;
      group.add(part);
    }
  }
  return group;
}

function treeSpots(track, area, rng, isClear) {
  const half = track.width / 2;
  const spots = [];
  for (let s = 0; s < track.n; s += 3) {
    const [rx, rz] = rightOf(track.headings[s]);
    const fx = Math.cos(track.headings[s]);
    const fz = Math.sin(track.headings[s]);
    for (const side of [-1, 1]) {
      for (let attempt = 0; attempt < 2; attempt++) {
        if (rng.next() > 0.5) continue;
        const d = half + 5 + 80 * rng.next() ** 2;
        const along = rng.range(-1.5, 1.5);
        const x = track.xs[s] + side * d * rx + along * fx;
        const z = track.zs[s] + side * d * rz + along * fz;
        if (isClear(x, z, half + 4)) spots.push([x, z]);
      }
    }
  }
  for (let k = 0; k < 2600; k++) {
    const angle = rng.range(0, 2 * Math.PI);
    const r = area.radius * Math.sqrt(rng.next()) + rng.range(0, 350);
    const x = area.cx + r * Math.cos(angle);
    const z = area.cz + r * Math.sin(angle);
    if (isClear(x, z, half + 14)) spots.push([x, z]);
  }
  return spots;
}

function plantTrees(spots, geometries, palette, rng, m) {
  const meshes = geometries.map((geometry, i) => new THREE.InstancedMesh(geometry, i === 0 ? m.trunk : m.foliage, spots.length));
  const matrix = new THREE.Matrix4();
  const rotation = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  const color = new THREE.Color();
  spots.forEach(([x, z], k) => {
    const size = rng.range(0.7, 1.6);
    rotation.setFromAxisAngle(UP, rng.range(0, 2 * Math.PI));
    scale.set(size * rng.range(0.85, 1.15), size, size * rng.range(0.85, 1.15));
    matrix.compose(new THREE.Vector3(x, 0, z), rotation, scale);
    color.set(palette[Math.floor(rng.next() * palette.length)]).offsetHSL(0, 0, rng.range(-0.04, 0.04));
    meshes.forEach((mesh, i) => {
      mesh.setMatrixAt(k, matrix);
      if (i > 0) mesh.setColorAt(k, color);
    });
  });
  for (const mesh of meshes) mesh.castShadow = mesh.receiveShadow = true;
  return meshes;
}

function buildTrees(track, area, rng, isClear, m) {
  const pines = [];
  const broadleaves = [];
  for (const spot of treeSpots(track, area, rng, isClear)) (rng.next() < 0.6 ? pines : broadleaves).push(spot);
  const trunk = new THREE.CylinderGeometry(0.18, 0.26, 1.6, 6).translate(0, 0.8, 0);
  const lowerCone = new THREE.ConeGeometry(1.9, 3.6, 7).translate(0, 2.9, 0);
  const upperCone = new THREE.ConeGeometry(1.35, 2.8, 7).translate(0, 4.6, 0);
  const crown = new THREE.IcosahedronGeometry(2.1, 0).translate(0, 3.2, 0);
  const group = new THREE.Group();
  group.add(
    ...plantTrees(pines, [trunk, lowerCone, upperCone], ['#2c5a33', '#356b3a', '#24492b', '#3f7340'], rng, m),
    ...plantTrees(broadleaves, [trunk, crown], ['#4f8a3a', '#65993e', '#7da447', '#5b8f37', '#c08a2e', '#8fae4b'], rng, m),
  );
  return group;
}

function buildRocks(track, rng, isClear, m) {
  const half = track.width / 2;
  const capacity = 260;
  const rocks = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(1, 0), m.rock, capacity);
  const matrix = new THREE.Matrix4();
  const rotation = new THREE.Quaternion();
  const scale = new THREE.Vector3();
  let count = 0;
  for (let attempt = 0; attempt < 4 * capacity && count < capacity; attempt++) {
    const s = rng.int(0, track.n - 1);
    const [rx, rz] = rightOf(track.headings[s]);
    const d = rng.sign() * (half + rng.range(3, 40));
    const x = track.xs[s] + d * rx;
    const z = track.zs[s] + d * rz;
    if (!isClear(x, z, half + 2.5)) continue;
    rotation.setFromEuler(new THREE.Euler(rng.range(0, 3), rng.range(0, 3), rng.range(0, 3)));
    const size = rng.range(0.25, 1.4);
    scale.set(size * rng.range(0.8, 1.6), size * rng.range(0.5, 0.9), size * rng.range(0.8, 1.4));
    matrix.compose(new THREE.Vector3(x, size * 0.25, z), rotation, scale);
    rocks.setMatrixAt(count++, matrix);
  }
  rocks.count = count;
  rocks.castShadow = rocks.receiveShadow = true;
  return rocks;
}

function buildRidge(area, distance, maxHeight, baseColor, rng, m) {
  const steps = 220;
  const radius = area.radius + distance;
  const phase = Array.from({ length: 6 }, () => rng.range(0, 2 * Math.PI));
  const amplitude = [0.32, 0.22, 0.16, 0.12, 0.09, 0.07];
  const frequency = [2, 3, 5, 8, 13, 21];
  const height = (a) => {
    let v = 0.45;
    for (let j = 0; j < 6; j++) v += amplitude[j] * Math.sin(frequency[j] * a + phase[j]);
    return maxHeight * THREE.MathUtils.clamp(v, 0.12, 1.1);
  };
  const base = new THREE.Color(baseColor);
  const rock = new THREE.Color(0x6e6a66);
  const snow = new THREE.Color(0xf3f5f8);
  const positions = [];
  const colors = [];
  const indices = [];
  for (let k = 0; k <= steps; k++) {
    const a = (k / steps) * 2 * Math.PI;
    const crest = height(a);
    const jag = 40 * Math.sin(a * 37 + phase[0]) + 25 * Math.sin(a * 61 + phase[1]);
    const profile = [[radius, -20], [radius + 260, crest * 0.55 + 0.3 * jag], [radius + 420, crest + jag], [radius + 800, -20]];
    for (const [r, y] of profile) {
      positions.push(area.cx + r * Math.cos(a), y, area.cz + r * Math.sin(a));
      const c = y > maxHeight * 0.86 ? snow : y > maxHeight * 0.4 ? rock : base;
      colors.push(c.r, c.g, c.b);
    }
    if (k < steps) {
      const o = 4 * k;
      for (let j = 0; j < 3; j++) indices.push(o + j, o + 4 + j, o + j + 1, o + j + 1, o + 4 + j, o + 5 + j);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  return new THREE.Mesh(geometry, m.mountain);
}

export function buildLandscape(track, cfg, seed) {
  const m = materials(cfg);
  const rng = new Rng((seed ^ 0x5eed1234) | 0);
  const area = bounds(track);
  const isClear = clearance(track);
  const group = new THREE.Group();
  group.add(
    buildRoad(track, cfg, m),
    buildMeadow(area, rng, m),
    buildPosts(track, m),
    buildSigns(track, m),
    buildTrees(track, area, rng, isClear, m),
    buildRocks(track, rng, isClear, m),
    buildRidge(area, 700, 380, 0x3d5a36, rng, m),
    buildRidge(area, 1500, 700, 0x4d5d6e, rng, m),
  );
  return group;
}

export function disposeLandscape(group) {
  group.traverse((child) => child.geometry?.dispose());
}
