import { defaultConfig } from '../web/src/sim/config.js';
import { Rng, episodeSeed } from '../web/src/sim/rng.js';
import { generateTrack } from '../web/src/sim/track.js';
import { Car, STATE_FIELDS } from '../web/src/sim/car.js';
import { AutoDriver, RandomDriver } from '../web/src/sim/drivers.js';

let failures = 0;
const check = (ok, message) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${message}`);
  if (!ok) failures++;
};
const mean = (values) => values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);
const field = Object.fromEntries(STATE_FIELDS.map((name, k) => [name, k]));

function play(cfg, seed, driverName) {
  const rng = new Rng(seed);
  const track = generateTrack(rng, cfg);
  const car = new Car(cfg);
  car.place(track, 5, rng.range(0, cfg.collect.maxStartSpeed));
  const driver = driverName === 'random' ? new RandomDriver(rng) : new AutoDriver(rng, cfg);
  const steps = [];
  let reason = null;
  for (let t = 0; !reason; t++) {
    const state = car.writeState(new Float32Array(STATE_FIELDS.length));
    const action = driver.act(car);
    steps.push({ state, action });
    car.step(action);
    reason = car.endReason(t + 1);
  }
  return { track, steps, reason };
}

{
  const cfg = defaultConfig();
  const start = performance.now();
  const tracks = Array.from({ length: 200 }, (_, k) => generateTrack(new Rng(episodeSeed(7, 0, k + 1)), cfg));
  const ms = (performance.now() - start) / tracks.length;
  const turns = tracks.map((t) => t.segments.filter((s) => s.type === 'turn').length);
  const draws = mean(tracks.map((t, k) => t.draws / turns[k]));
  console.log(`\ntracks: ${ms.toFixed(1)} ms each, ${draws.toFixed(2)} draws per turn on average`);
  const short = tracks.filter((t) => !t.complete).length;
  check(short <= 2, `tracks stopped early because every shape came back close to the road: ${short} / 200`);
  check(tracks.every((t) => t.n >= 1000), 'every track is at least 1000 m long');
  const directions = tracks.flatMap((t) => t.segments.filter((s) => s.type === 'turn').map((s) => s.direction));
  const rightShare = directions.filter((d) => d > 0).length / directions.length;
  check(Math.abs(rightShare - 0.5) < 0.05, `right turns: ${(100 * rightShare).toFixed(1)} % of ${directions.length}`);
}

for (const distance of [null, 160]) {
  const cfg = defaultConfig();
  if (distance !== null) Object.assign(cfg.signs, { enabled: true, distance });
  let pairs = 0;
  let alternations = 0;
  const bySharpness = { gentle: [0, 0], sharp: [0, 0] };
  for (let k = 1; k <= 1000; k++) {
    const turns = generateTrack(new Rng(episodeSeed(13, distance ?? 0, k)), cfg).segments.filter((s) => s.type === 'turn');
    for (let i = 1; i < turns.length; i++) {
      const changed = turns[i].direction !== turns[i - 1].direction;
      pairs++;
      if (changed) alternations++;
      const angle = (turns[i - 1].end - turns[i - 1].start) / turns[i - 1].radius;
      const bin = angle < 1.0 ? bySharpness.gentle : angle > 1.5 ? bySharpness.sharp : null;
      if (bin) {
        bin[0]++;
        if (changed) bin[1]++;
      }
    }
  }
  const share = alternations / pairs;
  const label = distance === null ? 'no signs' : `signs ${distance} m before turns`;
  check(Math.abs(share - 0.5) < 0.03, `the next turn is independent of the previous one (${label}): ${(100 * share).toFixed(1)} % of ${pairs} pairs change direction`);
  for (const [name, [count, changed]] of Object.entries(bySharpness)) {
    check(Math.abs(changed / count - 0.5) < 0.04, `  ... and of how sharp it was (${name}): ${(100 * changed / count).toFixed(1)} % of ${count} pairs change direction`);
  }
}

{
  const cfg = defaultConfig();
  const a = play(cfg, 12345, 'auto');
  const b = play(cfg, 12345, 'auto');
  const same = a.steps.length === b.steps.length && a.steps.every((s, t) => s.state.every((v, k) => v === b.steps[t].state[k]));
  check(same, `same seed, same episode (${a.steps.length} steps)`);
}

for (const driverName of ['auto', 'random']) {
  const cfg = defaultConfig();
  const reasons = {};
  const onRoad = [];
  const speeds = [];
  const lengths = [];
  const slipping = [];
  for (let k = 1; k <= 100; k++) {
    const episode = play(cfg, episodeSeed(3, 1, k), driverName);
    reasons[episode.reason] = (reasons[episode.reason] || 0) + 1;
    lengths.push(episode.steps.length);
    for (const { state } of episode.steps) {
      onRoad.push(state[field.on_road]);
      speeds.push(state[field.speed]);
      slipping.push(state[field.slipping]);
    }
  }
  console.log(`\n${driverName} driver, 100 episodes: end ${JSON.stringify(reasons)}, ${mean(lengths).toFixed(0)} steps on average, ` +
    `on road ${(100 * mean(onRoad)).toFixed(1)} %, mean speed ${mean(speeds).toFixed(1)} m/s, slipping ${(100 * mean(slipping)).toFixed(1)} %`);
  if (driverName === 'auto') {
    check(mean(onRoad) > 0.85, 'auto driver stays on the road more than 85 % of the time');
    check((reasons.lost || 0) < 30, 'auto driver gets lost in fewer than 30 % of episodes');
  } else {
    check(mean(onRoad) < 0.8, 'random driver often leaves the road');
  }
}

for (const distance of [0, 60, 120]) {
  const cfg = defaultConfig();
  cfg.signs.enabled = true;
  cfg.signs.distance = distance;
  const far = cfg.fog.far;
  const hidden = { '-1': [], 1: [] };
  const inTurn = { '-1': [], 1: [] };
  let signs = 0;
  let rightSigns = 0;
  let misplaced = 0;
  for (let k = 1; k <= 150; k++) {
    const episode = play(cfg, episodeSeed(11, distance, k), 'auto');
    for (const sign of episode.track.signs) {
      signs++;
      if (sign.direction > 0) rightSigns++;
      const straight = episode.track.segments.find((s) => s.type === 'straight' && s.start <= sign.s && sign.s <= s.end && s.end === sign.turn);
      if (!straight || sign.s < 0) misplaced++;
    }
    for (const { state, action } of episode.steps) {
      const curvature = state[field.track_curvature];
      if (curvature !== 0) {
        inTurn[Math.sign(curvature)].push(action);
        continue;
      }
      const d = state[field.next_turn_distance];
      const direction = state[field.next_turn_direction];
      if (direction !== 0 && d > far + 5 && d < far + 40) hidden[direction].push(action);
    }
  }
  console.log(`\nsigns ${distance} m before the turn (fog at ${far} m): ${signs} signs, ${(100 * rightSigns / signs).toFixed(1)} % point right`);
  check(misplaced === 0, `every sign stands on the straight before its turn (${misplaced} misplaced)`);
  check(Math.abs(rightSigns / signs - 0.5) < 0.07, 'as many left signs as right signs (within 7 points)');
  const avg = (list, k) => mean(list.map((a) => a[k]));
  ['steer', 'throttle', 'brake'].forEach((name, k) => {
    console.log(`  ${name.padEnd(8)} turn hidden: left ${avg(hidden[-1], k).toFixed(3)}, right ${avg(hidden[1], k).toFixed(3)}` +
      `   |   in the turn: left ${avg(inTurn[-1], k).toFixed(3)}, right ${avg(inTurn[1], k).toFixed(3)}`);
  });
  const hiddenGap = Math.abs(avg(hidden[1], 0) - avg(hidden[-1], 0));
  const turnGap = Math.abs(avg(inTurn[1], 0) - avg(inTurn[-1], 0));
  check(hiddenGap < 0.03, `steering does not reveal a turn hidden by the fog (gap ${hiddenGap.toFixed(3)})`);
  check(turnGap > 0.1, `steering does reveal a visible turn (gap ${turnGap.toFixed(3)}), so the test can see a leak`);
}

console.log(failures === 0 ? '\nAll checks passed.' : `\n${failures} check(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
