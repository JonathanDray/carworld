import { nearestIndex, lateralOffset, wrapAngle, nextTurn, lastSign } from './track.js';

export const STATE_FIELDS = [
  'x',
  'z',
  'heading',
  'speed',
  's',
  'offset',
  'heading_error',
  'on_road',
  'slipping',
  'track_curvature',
  'next_turn_direction',
  'next_turn_distance',
  'sign_direction',
  'sign_distance',
];

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

export class Car {
  constructor(cfg) {
    this.cfg = cfg;
    this.track = null;
  }

  place(track, s, speed) {
    this.track = track;
    this.index = s;
    this.x = track.xs[s];
    this.z = track.zs[s];
    this.heading = track.headings[s];
    this.speed = speed;
    this.slipping = false;
    this.locate();
    this.savePose();
  }

  savePose() {
    this.prevX = this.x;
    this.prevZ = this.z;
    this.prevHeading = this.heading;
    this.prevSpeed = this.speed;
  }

  locate() {
    this.index = nearestIndex(this.track, this.x, this.z, this.index);
    this.offset = lateralOffset(this.track, this.index, this.x, this.z);
    this.onRoad = Math.abs(this.offset) <= this.track.width / 2;
  }

  step(action) {
    const c = this.cfg.car;
    const dt = this.cfg.dt;
    const steer = clamp(action[0], -1, 1);
    const throttle = clamp(action[1], 0, 1);
    const brake = clamp(action[2], 0, 1);
    this.savePose();

    let yawRate = (this.speed * Math.tan(steer * c.maxSteer)) / c.wheelbase;
    const maxYawRate = c.grip / Math.max(this.speed, 0.5);
    this.slipping = Math.abs(yawRate) > maxYawRate;
    if (this.slipping) yawRate = Math.sign(yawRate) * maxYawRate;

    let accel = c.acceleration * throttle - c.braking * brake - c.rollingResistance * this.speed - c.drag * this.speed * this.speed;
    if (!this.onRoad) accel -= c.grassDrag * this.speed;

    const midHeading = this.heading + 0.5 * yawRate * dt;
    this.heading += yawRate * dt;
    this.speed = clamp(this.speed + accel * dt, 0, c.maxSpeed);
    this.x += this.speed * Math.cos(midHeading) * dt;
    this.z += this.speed * Math.sin(midHeading) * dt;
    this.locate();
  }

  endReason(steps) {
    if (Math.abs(this.offset) > this.track.width / 2 + this.cfg.car.lostDistance) return 'lost';
    if (this.index >= this.track.n - 1 - Math.ceil(this.cfg.fog.far) - 5) return 'track_end';
    if (steps >= this.cfg.maxSteps) return 'timeout';
    return null;
  }

  writeState(out) {
    const track = this.track;
    const turn = nextTurn(track, this.index);
    const sign = lastSign(track, this.index);
    out[0] = this.x;
    out[1] = this.z;
    out[2] = this.heading;
    out[3] = this.speed;
    out[4] = this.index;
    out[5] = this.offset;
    out[6] = wrapAngle(this.heading - track.headings[this.index]);
    out[7] = this.onRoad ? 1 : 0;
    out[8] = this.slipping ? 1 : 0;
    out[9] = track.curvatures[this.index];
    out[10] = turn ? turn.direction : 0;
    out[11] = turn ? turn.distance : -1;
    out[12] = sign ? sign.direction : 0;
    out[13] = sign ? sign.distance : -1;
    return out;
  }
}
