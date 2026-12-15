import * as THREE from 'three';
import { rightOf } from '../sim/track.js';

export const rawColor = (hex) => new THREE.Color().setHex(hex, THREE.LinearSRGBColorSpace);

export function createMaterials(cfg) {
  const C = cfg.colors;
  const flat = (hex) => new THREE.MeshBasicMaterial({ color: rawColor(hex), side: THREE.DoubleSide });
  const sign = (hex, direction) => new THREE.MeshBasicMaterial({ map: arrowTexture(hex, C.arrow, direction), side: THREE.DoubleSide });
  return {
    grass: flat(C.grass),
    road: flat(C.road),
    line: flat(C.line),
    post: flat(C.post),
    pole: flat(C.pole),
    sign: { '-1': sign(C.signLeft, -1), 1: sign(C.signRight, 1) },
  };
}

function arrowTexture(background, arrow, direction) {
  const canvas = document.createElement('canvas');
  canvas.width = 96;
  canvas.height = 64;
  const g = canvas.getContext('2d');
  const css = (hex) => `#${hex.toString(16).padStart(6, '0')}`;
  g.fillStyle = css(background);
  g.fillRect(0, 0, 96, 64);
  g.fillStyle = css(arrow);
  g.translate(48, 32);
  g.scale(direction, 1);
  g.beginPath();
  g.moveTo(-30, -8);
  g.lineTo(6, -8);
  g.lineTo(6, -22);
  g.lineTo(32, 0);
  g.lineTo(6, 22);
  g.lineTo(6, 8);
  g.lineTo(-30, 8);
  g.closePath();
  g.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.minFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  return texture;
}

function addStrip(track, from, to, left, right, y, positions, indices) {
  const base = positions.length / 3;
  for (let i = from; i <= to; i++) {
    const [rx, rz] = rightOf(track.headings[i]);
    positions.push(track.xs[i] + left * rx, y, track.zs[i] + left * rz);
    positions.push(track.xs[i] + right * rx, y, track.zs[i] + right * rz);
  }
  for (let k = 0; k < to - from; k++) {
    const a = base + 2 * k;
    indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
  }
}

function stripMesh(positions, indices, material) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  return new THREE.Mesh(geometry, material);
}

export function buildDecor(track, cfg, materials) {
  const T = cfg.track;
  const group = new THREE.Group();
  const half = track.width / 2;

  const road = { positions: [], indices: [] };
  addStrip(track, 0, track.n - 1, -half, half, 0, road.positions, road.indices);
  group.add(stripMesh(road.positions, road.indices, materials.road));

  const dashes = { positions: [], indices: [] };
  const period = T.dashLength + T.dashGap;
  for (let s = 0; s + T.dashLength < track.n; s += period) {
    addStrip(track, s, s + T.dashLength, -0.15, 0.15, 0.02, dashes.positions, dashes.indices);
  }
  group.add(stripMesh(dashes.positions, dashes.indices, materials.line));

  const capacity = 2 * Math.ceil(track.n / T.postSpacing);
  const posts = new THREE.InstancedMesh(new THREE.BoxGeometry(0.3, 0.9, 0.3), materials.post, capacity);
  const matrix = new THREE.Matrix4();
  let count = 0;
  for (let s = 0; s < track.n; s += T.postSpacing) {
    const [rx, rz] = rightOf(track.headings[s]);
    for (const side of [-1, 1]) {
      const e = side * (half + 1);
      matrix.makeTranslation(track.xs[s] + e * rx, 0.45, track.zs[s] + e * rz);
      posts.setMatrixAt(count++, matrix);
    }
  }
  posts.count = count;
  group.add(posts);

  for (const sign of track.signs) {
    const s = Math.max(0, Math.round(sign.s));
    const h = track.headings[s];
    const [rx, rz] = rightOf(h);
    const x = track.xs[s] + (half + 2) * rx;
    const z = track.zs[s] + (half + 2) * rz;
    const pole = new THREE.Mesh(new THREE.BoxGeometry(0.15, 2.2, 0.15), materials.pole);
    pole.position.set(x, 1.1, z);
    const plate = new THREE.Mesh(new THREE.PlaneGeometry(3, 2), materials.sign[sign.direction]);
    plate.position.set(x, 2.6, z);
    plate.rotation.y = Math.atan2(-Math.cos(h), -Math.sin(h));
    group.add(pole, plate);
  }

  return group;
}

export function disposeGeometries(object) {
  object.traverse((child) => child.geometry?.dispose());
}

export class FlatScenery {
  constructor(cfg, materials) {
    this.cfg = cfg;
    this.materials = materials;
    this.scene = new THREE.Scene();
    this.scene.background = rawColor(cfg.colors.sky);
    this.scene.fog = new THREE.Fog(rawColor(cfg.colors.sky), cfg.fog.near, cfg.fog.far);
    this.ground = new THREE.Mesh(new THREE.PlaneGeometry(800, 800), materials.grass);
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.position.y = -0.02;
    this.scene.add(this.ground);
    this.far = cfg.fog.far + 10;
    this.decor = null;
  }

  load(track) {
    if (this.decor) {
      this.scene.remove(this.decor);
      disposeGeometries(this.decor);
    }
    this.decor = buildDecor(track, this.cfg, this.materials);
    this.scene.add(this.decor);
  }

  follow(x, z) {
    this.ground.position.x = x;
    this.ground.position.z = z;
  }
}
