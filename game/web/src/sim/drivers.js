import { wrapAngle } from './track.js';

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

export class AutoDriver {
  constructor(rng, cfg) {
    this.name = 'auto';
    this.rng = rng;
    this.cfg = cfg;
    this.targetSpeed = rng.range(8, 24);
    this.caution = rng.range(0.55, 0.95);
    this.laneOffset = rng.range(-2, 2);
    this.noiseScale = rng.range(0.05, 0.3);
    this.noise = 0;
    this.swerveSteps = 0;
    this.swerveSteer = 0;
  }

  act(car) {
    const { cfg, rng } = this;
    const track = car.track;
    const visible = Math.floor(cfg.fog.far * 0.8);

    const lookahead = clamp(5 + 0.45 * car.speed, 5, visible);
    const j = Math.min(track.n - 1, car.index + Math.round(lookahead));
    const h = track.headings[j];
    const targetX = track.xs[j] - this.laneOffset * Math.sin(h);
    const targetZ = track.zs[j] + this.laneOffset * Math.cos(h);
    const dx = targetX - car.x;
    const dz = targetZ - car.z;
    const alpha = wrapAngle(Math.atan2(dz, dx) - car.heading);
    const wheelAngle = Math.atan2(2 * cfg.car.wheelbase * Math.sin(alpha), Math.max(Math.hypot(dx, dz), 1));
    let steer = wheelAngle / cfg.car.maxSteer;

    this.noise += -0.15 * this.noise + 0.35 * this.noiseScale * rng.normal();
    steer += this.noise;

    if (this.swerveSteps > 0) {
      this.swerveSteps--;
      steer = this.swerveSteer;
    } else if (rng.next() < 0.004) {
      this.swerveSteps = rng.int(8, 30);
      this.swerveSteer = rng.sign() * rng.range(0.4, 1);
    }

    let maxCurvature = 0;
    const end = Math.min(track.n, car.index + visible);
    for (let m = car.index; m < end; m++) maxCurvature = Math.max(maxCurvature, Math.abs(track.curvatures[m]));
    const cornerSpeed = maxCurvature > 0 ? Math.sqrt((this.caution * cfg.car.grip) / maxCurvature) : Infinity;
    const error = Math.min(this.targetSpeed, cornerSpeed) - car.speed;
    const throttle = clamp(0.35 * error + 0.1, 0, 1);
    const brake = clamp(-0.25 * error, 0, 1);

    if (rng.next() < 0.01) this.targetSpeed = rng.range(6, 26);
    return [clamp(steer, -1, 1), throttle, brake];
  }
}

export class RandomDriver {
  constructor(rng) {
    this.name = 'random';
    this.rng = rng;
    this.holdSteps = 0;
    this.action = [0, 0, 0];
  }

  act() {
    const rng = this.rng;
    if (this.holdSteps-- <= 0) {
      this.holdSteps = rng.int(4, 20);
      this.action = [
        rng.range(-1, 1),
        rng.next() < 0.8 ? rng.range(0.2, 1) : 0,
        rng.next() < 0.1 ? rng.range(0.2, 1) : 0,
      ];
    }
    return this.action.slice();
  }
}

export class KeyboardDriver {
  constructor(keys) {
    this.name = 'keyboard';
    this.keys = keys;
    this.steer = 0;
  }

  reset() {
    this.steer = 0;
  }

  act() {
    const k = this.keys;
    const left = k.has('ArrowLeft') || k.has('KeyA');
    const right = k.has('ArrowRight') || k.has('KeyD');
    const throttle = k.has('ArrowUp') || k.has('KeyW');
    const brake = k.has('ArrowDown') || k.has('KeyS');
    const target = (right ? 1 : 0) - (left ? 1 : 0);
    const rate = target === 0 ? 0.25 : 0.15;
    this.steer += clamp(target - this.steer, -rate, rate);
    return [this.steer, throttle ? 1 : 0, brake ? 1 : 0];
  }
}
