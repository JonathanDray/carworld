import * as THREE from 'three';
import { bakeSkyEnvironment } from '../scenery/sky.js';
import { createMaterials, FlatScenery } from './decor.js';
import { ScenicScenery } from './scenic.js';

const SUPERSAMPLING = 2;

class Capture {
  constructor(cfg, count) {
    this.cfg = cfg;
    this.size = cfg.imageSize;
    this.columns = Math.ceil(Math.sqrt(count));
    this.rows = Math.ceil(count / this.columns);
    this.width = this.columns * this.size;
    this.height = this.rows * this.size;
    this.pixels = new Uint8Array(this.width * this.height * 4);
    this.imageData = null;
  }

  tile(k) {
    return [(k % this.columns) * this.size, Math.floor(k / this.columns) * this.size];
  }

  copyImage(k, out) {
    const { size, width, pixels } = this;
    const [x0, y0] = this.tile(k);
    let o = 0;
    for (let row = 0; row < size; row++) {
      let p = 4 * ((y0 + size - 1 - row) * width + x0);
      for (let col = 0; col < size; col++, p += 4) {
        out[o++] = pixels[p];
        out[o++] = pixels[p + 1];
        out[o++] = pixels[p + 2];
      }
    }
    return out;
  }

  draw(context) {
    const { width, height, pixels } = this;
    this.imageData ??= context.createImageData(width, height);
    const data = this.imageData.data;
    for (let y = 0; y < height; y++) {
      const src = (height - 1 - y) * width * 4;
      data.set(pixels.subarray(src, src + width * 4), y * width * 4);
    }
    context.putImageData(this.imageData, 0, 0);
  }
}

class FlatCapture extends Capture {
  constructor(renderer, cfg, count) {
    super(cfg, count);
    this.renderer = renderer;
    this.materials = createMaterials(cfg);
    this.target = new THREE.WebGLRenderTarget(this.width, this.height, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      samples: 0,
    });
  }

  createScenery() {
    return new FlatScenery(this.cfg, this.materials);
  }

  render(worlds) {
    const { renderer, target, size } = this;
    target.scissorTest = true;
    worlds.forEach((world, k) => {
      const [x, y] = this.tile(k);
      world.placeCamera();
      target.viewport.set(x, y, size, size);
      target.scissor.set(x, y, size, size);
      renderer.setRenderTarget(target);
      renderer.render(world.scene, world.camera);
    });
    renderer.setRenderTarget(null);
    renderer.readRenderTargetPixels(target, 0, 0, this.width, this.height, this.pixels);
  }
}

class ScenicCapture extends Capture {
  constructor(cfg, count) {
    super(cfg, count);
    const factor = SUPERSAMPLING;
    this.factor = factor;
    this.renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(this.width * factor, this.height * factor, false);
    this.renderer.setScissorTest(true);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 0.8;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.environment = bakeSkyEnvironment(this.renderer);
    this.fine = new Uint8Array(this.width * factor * this.height * factor * 4);
  }

  createScenery() {
    return new ScenicScenery(this.cfg, this.environment);
  }

  render(worlds) {
    const { renderer, factor } = this;
    const side = this.size * factor;
    worlds.forEach((world, k) => {
      const [x, y] = this.tile(k);
      world.placeCamera();
      renderer.setViewport(x * factor, y * factor, side, side);
      renderer.setScissor(x * factor, y * factor, side, side);
      renderer.render(world.scene, world.camera);
    });
    const gl = renderer.getContext();
    gl.readPixels(0, 0, this.width * factor, this.height * factor, gl.RGBA, gl.UNSIGNED_BYTE, this.fine);
    this.downsample();
  }

  downsample() {
    const { factor, width, height, fine, pixels } = this;
    const fineWidth = width * factor;
    const area = factor * factor;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let r = 0;
        let g = 0;
        let b = 0;
        for (let dy = 0; dy < factor; dy++) {
          let p = 4 * ((y * factor + dy) * fineWidth + x * factor);
          for (let dx = 0; dx < factor; dx++, p += 4) {
            r += fine[p];
            g += fine[p + 1];
            b += fine[p + 2];
          }
        }
        const o = 4 * (y * width + x);
        pixels[o] = Math.round(r / area);
        pixels[o + 1] = Math.round(g / area);
        pixels[o + 2] = Math.round(b / area);
        pixels[o + 3] = 255;
      }
    }
  }
}

export function createCapture(renderer, cfg, count) {
  return cfg.view === 'flat' ? new FlatCapture(renderer, cfg, count) : new ScenicCapture(cfg, count);
}
