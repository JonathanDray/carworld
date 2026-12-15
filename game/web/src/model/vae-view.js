const SIZE = 64;
const IMAGE_BYTES = SIZE * SIZE * 3;
const MIN_INTERVAL_MS = 50;
const BAR_RANGE = 3;

export class VaeView {
  constructor(image, code) {
    this.image = image;
    this.imageContext = image.getContext('2d');
    this.imageData = this.imageContext.createImageData(SIZE, SIZE);
    this.code = code;
    this.codeContext = code.getContext('2d');
    this.available = false;
    this.busy = false;
    this.lastSent = 0;
    this.milliseconds = 0;
    this.error = 0;
    this.lastError = '';
  }

  update(pixels) {
    const now = performance.now();
    if (!this.available || this.busy || now - this.lastSent < MIN_INTERVAL_MS) return;
    this.busy = true;
    this.lastSent = now;
    const sent = pixels.slice();
    fetch('/vae', { method: 'POST', body: sent })
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.arrayBuffer();
      })
      .then((buffer) => {
        this.milliseconds = performance.now() - now;
        this.show(sent, new Uint8Array(buffer, 0, IMAGE_BYTES), new Float32Array(buffer.slice(IMAGE_BYTES)));
      })
      .catch((error) => {
        this.available = false;
        this.lastError = error.message;
      })
      .finally(() => {
        this.busy = false;
      });
  }

  show(input, reconstruction, code) {
    const data = this.imageData.data;
    let squared = 0;
    for (let i = 0, j = 0; i < IMAGE_BYTES; i += 3, j += 4) {
      for (let c = 0; c < 3; c++) {
        data[j + c] = reconstruction[i + c];
        const difference = reconstruction[i + c] - input[i + c];
        squared += difference * difference;
      }
      data[j + 3] = 255;
    }
    this.error = Math.sqrt(squared / IMAGE_BYTES);
    this.imageContext.putImageData(this.imageData, 0, 0);
    this.drawCode(code);
  }

  drawCode(code) {
    const { width, height } = this.code;
    const context = this.codeContext;
    const middle = height / 2;
    const step = width / code.length;
    context.clearRect(0, 0, width, height);
    context.fillStyle = '#3a424b';
    context.fillRect(0, middle, width, 1);
    code.forEach((value, i) => {
      const length = (Math.max(-BAR_RANGE, Math.min(BAR_RANGE, value)) / BAR_RANGE) * (middle - 2);
      context.fillStyle = value >= 0 ? '#6fa8ff' : '#ff9b6b';
      context.fillRect(i * step + 1, Math.min(middle, middle - length), step - 2, Math.max(1, Math.abs(length)));
    });
  }

  statusLine() {
    if (this.available) return `VAE: ${this.milliseconds.toFixed(0)} ms per image · error ${this.error.toFixed(1)}/255 per channel`;
    if (this.lastError) return `<span class="warn">VAE: stopped (${this.lastError})</span>`;
    return 'VAE: off (start with VAE=path/to/vae.pt game/run.sh)';
  }
}
