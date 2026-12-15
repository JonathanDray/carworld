export const LEFT = -1;
export const RIGHT = 1;

const MIN_SELF_GAP_ALONG_TRACK = 150;
const MAX_SELF_GAP_DISTANCE = 60;
const CLEARANCE_AHEAD = 400;

export function rightOf(heading) {
  return [-Math.sin(heading), Math.cos(heading)];
}

export function wrapAngle(angle) {
  let a = (angle + Math.PI) % (2 * Math.PI);
  if (a < 0) a += 2 * Math.PI;
  return a - Math.PI;
}

export function generateTrack(rng, cfg) {
  const T = cfg.track;
  const signs = cfg.signs;
  const minGap = Math.min(cfg.fog.far, MAX_SELF_GAP_DISTANCE) + T.width + 5;
  const path = new Path();
  const segments = [];
  const signList = [];
  const signRoom = Math.ceil(signs.distance) + 15;
  let draws = 0;
  let skipped = 0;

  segments.push(path.straight(signs.enabled ? Math.max(60, signRoom + 15) : 60));
  while (path.length < T.length) {
    const start = path.length;
    const shapes = [LEFT, RIGHT].map((direction) => findShape(path, rng, cfg, direction, minGap, signRoom));
    draws += shapes.reduce((total, shape) => total + shape.draws, 0);
    if (shapes.every((shape) => shape.fits)) {
      const direction = rng.sign();
      const shape = shapes[direction === LEFT ? 0 : 1];
      if (signs.enabled) signList.push({ s: start - signs.distance, direction, turn: start });
      segments.push(path.turn(direction, shape.radius, shape.angle), path.straight(shape.length));
      continue;
    }
    const mark = path.mark();
    path.straight(rng.int(T.straightMin, T.straightMax));
    if (path.approachesItself(start, minGap)) {
      path.restore(mark);
      break;
    }
    segments[segments.length - 1].end = path.length;
    skipped++;
  }
  path.advance(0);

  return {
    n: path.length,
    width: T.width,
    xs: Float64Array.from(path.xs),
    zs: Float64Array.from(path.zs),
    headings: Float64Array.from(path.headings),
    curvatures: Float64Array.from(path.curvatures),
    segments,
    signs: signList,
    draws,
    skipped,
    complete: path.length >= T.length,
  };
}

function findShape(path, rng, cfg, direction, minGap, signRoom) {
  const T = cfg.track;
  const start = path.length;
  const mark = path.mark();
  for (let attempt = 1; attempt <= T.maxAttempts; attempt++) {
    const shape = {
      radius: rng.range(T.radiusMin, T.radiusMax),
      angle: (rng.range(T.angleMinDeg, T.angleMaxDeg) * Math.PI) / 180,
      length: Math.max(rng.int(T.straightMin, T.straightMax), cfg.signs.enabled ? signRoom : 0),
    };
    path.turn(direction, shape.radius, shape.angle);
    path.straight(shape.length + CLEARANCE_AHEAD);
    const fits = !path.approachesItself(start, minGap);
    path.restore(mark);
    if (fits) return { ...shape, fits, draws: attempt };
  }
  return { fits: false, draws: T.maxAttempts };
}

class Path {
  constructor() {
    this.xs = [];
    this.zs = [];
    this.headings = [];
    this.curvatures = [];
    this.x = 0;
    this.z = 0;
    this.heading = 0;
  }

  get length() {
    return this.xs.length;
  }

  advance(curvature) {
    this.xs.push(this.x);
    this.zs.push(this.z);
    this.headings.push(this.heading);
    this.curvatures.push(curvature);
    const mid = this.heading + 0.5 * curvature;
    this.x += Math.cos(mid);
    this.z += Math.sin(mid);
    this.heading += curvature;
  }

  straight(length) {
    const start = this.length;
    for (let i = 0; i < length; i++) this.advance(0);
    return { type: 'straight', start, end: this.length, direction: 0, radius: 0 };
  }

  turn(direction, radius, angle) {
    const start = this.length;
    const length = Math.max(2, Math.round(radius * angle));
    for (let i = 0; i < length; i++) this.advance(direction / radius);
    return { type: 'turn', start, end: this.length, direction, radius };
  }

  mark() {
    return { length: this.length, x: this.x, z: this.z, heading: this.heading };
  }

  restore({ length, x, z, heading }) {
    for (const values of [this.xs, this.zs, this.headings, this.curvatures]) values.length = length;
    Object.assign(this, { x, z, heading });
  }

  approachesItself(from, minGap) {
    const limit = minGap * minGap;
    const { xs, zs } = this;
    for (let i = from; i < xs.length; i += 2) {
      for (let j = 0; j < i - MIN_SELF_GAP_ALONG_TRACK; j += 2) {
        const dx = xs[i] - xs[j];
        const dz = zs[i] - zs[j];
        if (dx * dx + dz * dz < limit) return true;
      }
    }
    return false;
  }
}

export function nearestIndex(track, x, z, previous) {
  const from = Math.max(0, previous - 60);
  const to = Math.min(track.n - 1, previous + 60);
  let best = previous;
  let bestDistance = Infinity;
  for (let i = from; i <= to; i++) {
    const dx = x - track.xs[i];
    const dz = z - track.zs[i];
    const d = dx * dx + dz * dz;
    if (d < bestDistance) {
      bestDistance = d;
      best = i;
    }
  }
  return best;
}

export function lateralOffset(track, i, x, z) {
  const [rx, rz] = rightOf(track.headings[i]);
  return (x - track.xs[i]) * rx + (z - track.zs[i]) * rz;
}

export function nextTurn(track, s) {
  const segment = track.segments.find((seg) => seg.type === 'turn' && seg.start > s);
  return segment ? { direction: segment.direction, distance: segment.start - s } : null;
}

export function lastSign(track, s) {
  let last = null;
  for (const sign of track.signs) if (sign.s <= s) last = sign;
  return last ? { direction: last.direction, distance: s - last.s } : null;
}
