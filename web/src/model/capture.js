import * as THREE from 'three';

export class Capture {
  constructor(renderer, count, size) {
    this.renderer = renderer;
    this.size = size;
    this.columns = Math.ceil(Math.sqrt(count));
    this.rows = Math.ceil(count / this.columns);
    this.width = this.columns * size;
    this.height = this.rows * size;
    this.target = new THREE.WebGLRenderTarget(this.width, this.height, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      samples: 0,
    });
    this.pixels = new Uint8Array(this.width * this.height * 4);
    this.imageData = null;
  }

  tile(k) {
    return [(k % this.columns) * this.size, Math.floor(k / this.columns) * this.size];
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
