export const LEFT = -1;
export const RIGHT = 1;

const MIN_SELF_GAP_ALONG_TRACK = 150;
const MAX_SELF_GAP_DISTANCE = 60;

export function rightOf(heading) {
  return [-Math.sin(heading), Math.cos(heading)];
}

export function wrapAngle(angle) {
  let a = (angle + Math.PI) % (2 * Math.PI);
  if (a < 0) a += 2 * Math.PI;
  return a - Math.PI;
}

export function generateTrack(rng, cfg) {
  const minGap = Math.min(cfg.fog.far, MAX_SELF_GAP_DISTANCE) + cfg.track.width + 5;
  let track = null;
  for (let attempt = 1; attempt <= cfg.track.maxAttempts; attempt++) {
    track = drawTrack(rng, cfg);
    track.attempts = attempt;
    track.selfApproach = approachesItself(track, minGap);
    if (!track.selfApproach) break;
  }
  return track;
}

function drawTrack(rng, cfg) {
  const T = cfg.track;
  const signs = cfg.signs;
  const xs = [];
  const zs = [];
  const headings = [];
  const curvatures = [];
  const segments = [];
  const signList = [];
  let x = 0;
  let z = 0;
  let heading = 0;

  const advance = (curvature) => {
    xs.push(x);
    zs.push(z);
    headings.push(heading);
    curvatures.push(curvature);
    const mid = heading + 0.5 * curvature;
    x += Math.cos(mid);
    z += Math.sin(mid);
    heading += curvature;
  };

  const straight = (length) => {
    segments.push({ type: 'straight', start: xs.length, end: xs.length + length, direction: 0, radius: 0 });
    for (let i = 0; i < length; i++) advance(0);
  };

  const turn = (direction, radius, angle) => {
    const length = Math.max(2, Math.round(radius * angle));
    segments.push({ type: 'turn', start: xs.length, end: xs.length + length, direction, radius });
    for (let i = 0; i < length; i++) advance(direction / radius);
  };

  const signRoom = Math.ceil(signs.distance) + 15;
  straight(signs.enabled ? Math.max(60, signRoom + 15) : 60);

  while (xs.length < T.length) {
    const direction = rng.sign();
    const radius = rng.range(T.radiusMin, T.radiusMax);
    const angle = (rng.range(T.angleMinDeg, T.angleMaxDeg) * Math.PI) / 180;
    if (signs.enabled) signList.push({ s: xs.length - signs.distance, direction, turn: xs.length });
    turn(direction, radius, angle);
    const length = rng.int(T.straightMin, T.straightMax);
    straight(signs.enabled ? Math.max(length, signRoom) : length);
  }
  advance(0);

  return {
    n: xs.length,
    width: T.width,
    xs: Float64Array.from(xs),
    zs: Float64Array.from(zs),
    headings: Float64Array.from(headings),
    curvatures: Float64Array.from(curvatures),
    segments,
    signs: signList,
  };
}

function approachesItself(track, minGap) {
  const limit = minGap * minGap;
  const { xs, zs, n } = track;
  for (let i = 0; i < n; i += 2) {
    for (let j = 0; j < i - MIN_SELF_GAP_ALONG_TRACK; j += 2) {
      const dx = xs[i] - xs[j];
      const dz = zs[i] - zs[j];
      if (dx * dx + dz * dz < limit) return true;
    }
  }
  return false;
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
