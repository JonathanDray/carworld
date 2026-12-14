import { FORMAT_VERSION } from './sim/config.js';
import { STATE_FIELDS } from './sim/car.js';

const round = (values, digits) => {
  const scale = 10 ** digits;
  return Array.from(values, (v) => Math.round(v * scale) / scale);
};

export class EpisodeRecorder {
  constructor(cfg) {
    this.cfg = cfg;
    const capacity = cfg.maxSteps;
    this.imageBytes = cfg.imageSize * cfg.imageSize * 3;
    this.images = new Uint8Array(capacity * this.imageBytes);
    this.actions = new Float32Array(capacity * 3);
    this.states = new Float32Array(capacity * STATE_FIELDS.length);
    this.length = 0;
    this.meta = null;
  }

  begin(meta) {
    this.length = 0;
    this.meta = meta;
  }

  get full() {
    return this.length >= this.cfg.maxSteps;
  }

  add(image, state, action) {
    if (this.full) return;
    const t = this.length++;
    this.images.set(image, t * this.imageBytes);
    this.states.set(state, t * STATE_FIELDS.length);
    this.actions.set(action, t * 3);
  }

  pack(endReason, track) {
    const { cfg, length } = this;
    const header = {
      ...this.meta,
      version: FORMAT_VERSION,
      view: cfg.view,
      length,
      end_reason: endReason,
      image_size: cfg.imageSize,
      dt: cfg.dt,
      state_fields: STATE_FIELDS,
      fog: cfg.fog,
      signs: { enabled: cfg.signs.enabled, distance: cfg.signs.distance, list: track.signs },
      turns: track.segments.filter((s) => s.type === 'turn'),
      track_attempts: track.attempts,
      track_self_approach: track.selfApproach,
      track_x: round(track.xs, 3),
      track_z: round(track.zs, 3),
      track_heading: round(track.headings, 6),
      track_curvature: round(track.curvatures, 7),
    };
    const json = new TextEncoder().encode(JSON.stringify(header));
    const parts = [
      new Uint32Array([json.length]),
      json,
      this.images.subarray(0, length * this.imageBytes),
      this.actions.subarray(0, length * 3),
      this.states.subarray(0, length * STATE_FIELDS.length),
    ];
    const body = new Uint8Array(parts.reduce((total, part) => total + part.byteLength, 0));
    let offset = 0;
    for (const part of parts) {
      body.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), offset);
      offset += part.byteLength;
    }
    return body;
  }
}

export class Uploader {
  constructor(endpoint = '/episode') {
    this.endpoint = endpoint;
    this.pending = 0;
    this.episodes = 0;
    this.frames = 0;
    this.errors = 0;
    this.lastError = '';
  }

  send(blob, frames) {
    if (frames === 0) return;
    this.pending++;
    fetch(this.endpoint, { method: 'POST', body: blob, headers: { 'Content-Type': 'application/octet-stream' } })
      .then(async (response) => {
        if (!response.ok) throw new Error(`${response.status} ${await response.text()}`);
        this.episodes++;
        this.frames += frames;
      })
      .catch((error) => {
        this.errors++;
        this.lastError = String(error.message || error);
      })
      .finally(() => {
        this.pending--;
      });
  }
}
