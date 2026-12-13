import * as THREE from 'three';
import { Rng } from '../sim/rng.js';

function canvas(width, height) {
  const c = document.createElement('canvas');
  c.width = width;
  c.height = height;
  return [c, c.getContext('2d')];
}

function toTexture(c, repeat = true) {
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;
  if (repeat) texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  return texture;
}

export function asphaltTexture() {
  const rng = new Rng(101);
  const [c, g] = canvas(512, 512);
  g.fillStyle = '#3c3e42';
  g.fillRect(0, 0, 512, 512);
  for (const lane of [0.17, 0.33, 0.67, 0.83]) {
    const x = lane * 512;
    const wear = g.createLinearGradient(x - 30, 0, x + 30, 0);
    wear.addColorStop(0, 'rgba(20,20,22,0)');
    wear.addColorStop(0.5, 'rgba(20,20,22,0.35)');
    wear.addColorStop(1, 'rgba(20,20,22,0)');
    g.fillStyle = wear;
    g.fillRect(x - 30, 0, 60, 512);
  }
  for (let k = 0; k < 26000; k++) {
    const v = Math.floor(rng.range(30, 110));
    g.fillStyle = `rgba(${v},${v},${v + 4},${rng.range(0.15, 0.5).toFixed(2)})`;
    g.fillRect(rng.range(0, 512), rng.range(0, 512), rng.range(1, 2.5), rng.range(1, 2.5));
  }
  g.strokeStyle = 'rgba(18,18,20,0.3)';
  for (let k = 0; k < 7; k++) {
    g.lineWidth = rng.range(1, 2.5);
    g.beginPath();
    let x = rng.range(40, 472);
    let y = rng.range(0, 512);
    g.moveTo(x, y);
    for (let j = 0; j < 8; j++) {
      x += rng.range(-14, 14);
      y += rng.range(6, 22);
      g.lineTo(x, y);
    }
    g.stroke();
  }
  const texture = toTexture(c);
  texture.wrapS = THREE.ClampToEdgeWrapping;
  return texture;
}

export function grassTexture() {
  const rng = new Rng(202);
  const [c, g] = canvas(256, 256);
  g.fillStyle = '#4b7a30';
  g.fillRect(0, 0, 256, 256);
  const greens = ['#3c6726', '#558a36', '#629a3e', '#6fa547', '#3f6e2b', '#7aa94c', '#4f7f2e'];
  for (let k = 0; k < 9000; k++) {
    g.strokeStyle = greens[Math.floor(rng.next() * greens.length)];
    g.globalAlpha = rng.range(0.3, 0.8);
    g.lineWidth = rng.range(0.6, 1.6);
    const x = rng.range(0, 256);
    const y = rng.range(0, 256);
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(x + rng.range(-2, 2), y - rng.range(2, 6));
    g.stroke();
  }
  g.globalAlpha = 1;
  return toTexture(c);
}

export function gravelTexture() {
  const rng = new Rng(303);
  const [c, g] = canvas(128, 256);
  g.fillStyle = '#8b8172';
  g.fillRect(0, 0, 128, 256);
  for (let k = 0; k < 5000; k++) {
    const v = Math.floor(rng.range(95, 175));
    g.fillStyle = `rgb(${v + 8},${v},${v - 12})`;
    g.fillRect(rng.range(0, 128), rng.range(0, 256), rng.range(1, 3), rng.range(1, 3));
  }
  return toTexture(c);
}

export function signTexture(background, direction) {
  const [c, g] = canvas(192, 128);
  g.fillStyle = '#f4f4f4';
  g.fillRect(0, 0, 192, 128);
  g.fillStyle = `#${background.toString(16).padStart(6, '0')}`;
  g.fillRect(8, 8, 176, 112);
  g.fillStyle = '#111111';
  g.translate(96, 64);
  g.scale(2 * direction, 2);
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
  return toTexture(c, false);
}

export function softDiscTexture(rgb = '255,255,255') {
  const [c, g] = canvas(64, 64);
  const gradient = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, `rgba(${rgb},1)`);
  gradient.addColorStop(0.5, `rgba(${rgb},0.5)`);
  gradient.addColorStop(1, `rgba(${rgb},0)`);
  g.fillStyle = gradient;
  g.fillRect(0, 0, 64, 64);
  const texture = new THREE.CanvasTexture(c);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}
