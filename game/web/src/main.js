import * as THREE from 'three';
import { defaultConfig, applyQuery } from './sim/config.js';
import { episodeSeed } from './sim/rng.js';
import { STATE_FIELDS } from './sim/car.js';
import { AutoDriver, RandomDriver, KeyboardDriver } from './sim/drivers.js';
import { World } from './model/world.js';
import { createCapture } from './model/capture.js';
import { VaeView } from './model/vae-view.js';
import { EpisodeRecorder, Uploader } from './recording.js';
import { Showcase } from './showcase/showcase.js';

const CAMERA_LABELS = { chase: 'chase', hood: 'hood', model: 'model input (64 × 64)' };
const SIDE_PANEL_WIDTH = 450;

const query = new URLSearchParams(location.search);
const cfg = applyQuery(defaultConfig(), location.search);
cfg.seed ??= (Date.now() ^ Math.floor(Math.random() * 2 ** 31)) | 0;
const verbose = query.has('log');

const $ = (id) => document.getElementById(id);
const dom = {
  view: $('view'),
  modelView: $('model-view'),
  preview: $('preview'),
  previewLabel: $('preview-label'),
  modelCard: $('model-card'),
  vaeImage: $('vae-image'),
  vaeCode: $('vae-code'),
  status: $('status'),
  help: $('help'),
  speed: $('speed'),
  settings: $('settings'),
};
const previewContext = dom.preview.getContext('2d');
const modelViewContext = dom.modelView.getContext('2d');

const renderer = new THREE.WebGLRenderer({ canvas: dom.view, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.8;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;

const showcase = new Showcase(renderer, cfg);
if (query.get('camera') === 'model') showcase.mode = 'model';
const uploader = new Uploader();
const keys = new Set();
const image = new Uint8Array(cfg.imageSize * cfg.imageSize * 3);
const state = new Float32Array(STATE_FIELDS.length);
const kmh = (speed) => Math.round(speed * 3.6);
const vae = new VaeView(dom.vaeImage, dom.vaeCode);
let vaeShown = false;
let recorderStatus = 'recorder: checking…';

function resize() {
  const width = Math.max(320, window.innerWidth - SIDE_PANEL_WIDTH);
  const height = Math.max(240, window.innerHeight - 24);
  renderer.setSize(width, height);
  showcase.resize(width, height);
  const aspect = dom.modelView.width / dom.modelView.height;
  const viewHeight = Math.min(height, width / aspect);
  const viewWidth = viewHeight * aspect;
  Object.assign(dom.modelView.style, {
    width: `${viewWidth}px`,
    height: `${viewHeight}px`,
    left: `${(width - viewWidth) / 2}px`,
    top: `${(height - viewHeight) / 2}px`,
  });
}

function present(world, action, alpha, dt) {
  const modelOnly = showcase.mode === 'model';
  dom.modelView.style.display = modelOnly ? 'block' : 'none';
  dom.view.style.visibility = modelOnly ? 'hidden' : 'visible';
  if (modelOnly) {
    const { width, height } = dom.modelView;
    modelViewContext.imageSmoothingEnabled = false;
    if (vaeShown) {
      modelViewContext.drawImage(dom.preview, 0, 0, height, height);
      modelViewContext.drawImage(dom.vaeImage, height, 0, height, height);
    } else {
      modelViewContext.drawImage(dom.preview, 0, 0, width, height);
    }
  } else {
    showcase.follow(world, action, alpha, dt);
    showcase.render();
  }
}

function setCanvasSizes(width, height) {
  dom.preview.width = dom.modelView.width = width;
  dom.preview.height = dom.modelView.height = height;
}

function syncVaeLayout() {
  if (vae.available === vaeShown) return;
  vaeShown = vae.available;
  dom.modelCard.classList.toggle('with-vae', vaeShown);
  dom.modelView.width = cfg.imageSize * (vaeShown ? 2 : 1);
  resize();
}

function uploadLine() {
  const errors = uploader.errors ? ` · <span class="warn">${uploader.errors} errors: ${uploader.lastError}</span>` : '';
  return `uploaded: ${uploader.episodes} episodes (${uploader.frames} frames, ${uploader.pending} pending)${errors}`;
}

function checkRecorder() {
  fetch('/status')
    .then((response) => response.json())
    .then((status) => {
      recorderStatus = `recorder: ok (${status.series?.[cfg.series] ?? 0} episodes in “${cfg.series}”)`;
      vae.available = cfg.mode === 'drive' && Boolean(status.vae);
    })
    .catch(() => {
      recorderStatus = '<span class="warn">recorder: offline (start game/run.sh), nothing will be saved</span>';
    });
}

function listenKeys() {
  window.addEventListener('keydown', (event) => {
    if (event.target instanceof HTMLInputElement) return;
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(event.code)) event.preventDefault();
    keys.add(event.code);
    if (event.code === 'KeyC' && !event.repeat) showcase.nextCamera();
  });
  window.addEventListener('keyup', (event) => keys.delete(event.code));
  window.addEventListener('blur', () => keys.clear());
}

function onKey(code, handler) {
  window.addEventListener('keydown', (event) => {
    if (event.code === code && !event.repeat && !(event.target instanceof HTMLInputElement)) handler();
  });
}

function stepWorld(world, driver, capture, slot, recorder) {
  capture.copyImage(slot, image);
  world.car.writeState(state);
  const action = driver.act(world.car);
  recorder?.add(image, state, action);
  world.car.step(action);
  world.steps++;
  return { action, end: world.car.endReason(world.steps) };
}

function runDrive() {
  const capture = createCapture(renderer, cfg, 1);
  const world = new World(cfg, capture.createScenery());
  const recorder = new EpisodeRecorder(cfg);
  const driver = new KeyboardDriver(keys);
  let trackNumber = 0;
  let recording = false;
  let lastAction = [0, 0, 0];
  setCanvasSizes(cfg.imageSize, cfg.imageSize);
  dom.help.innerHTML = 'W/Z or ↑ throttle · S or ↓ brake · A/Q or ← and D or → steer<br>C camera · R record · Enter new track';

  const meta = () => ({
    series: cfg.series,
    driver: driver.name,
    mode: 'drive',
    car: 0,
    seed: world.seed,
    session_seed: cfg.seed,
    start_step: world.steps,
    date: new Date().toISOString(),
  });
  const flush = (reason) => {
    uploader.send(recorder.pack(reason, world.track), recorder.length);
    recorder.length = 0;
  };
  const newTrack = () => {
    world.reset(episodeSeed(cfg.seed, 0, trackNumber++), 0);
    driver.reset();
    if (recording) recorder.begin(meta());
  };

  onKey('KeyR', () => {
    if (recording) flush('stopped');
    recording = !recording;
    if (recording) recorder.begin(meta());
  });
  onKey('Enter', () => {
    if (recording) flush('new_track');
    newTrack();
  });

  const step = () => {
    capture.render([world]);
    const { action, end } = stepWorld(world, driver, capture, 0, recording ? recorder : null);
    lastAction = action;
    if (end) {
      if (recording) flush(end);
      newTrack();
    }
  };

  newTrack();
  let accumulator = 0;
  let previous = performance.now();
  const frame = (now) => {
    const dt = Math.min(0.1, (now - previous) / 1000);
    previous = now;
    accumulator += dt;
    while (accumulator >= cfg.dt) {
      accumulator -= cfg.dt;
      step();
    }
    capture.draw(previewContext);
    syncVaeLayout();
    vae.update(image);
    present(world, lastAction, accumulator / cfg.dt, dt);
    const car = world.car;
    dom.speed.innerHTML = `${kmh(car.speed)}<small> km/h</small>${recording ? '<span class="rec"> ● REC</span>' : ''}`;
    dom.status.innerHTML = [
      `${car.onRoad ? 'on the road' : '<span class="warn">on the grass</span>'}${car.slipping ? ' · slipping' : ''}`,
      `camera: ${CAMERA_LABELS[showcase.mode]}${showcase.mode === 'model' && vaeShown ? ' · right: VAE' : ''}`,
      vae.statusLine(),
      recording ? `<span class="rec">● recording</span> (${recorder.length} steps)` : 'press R to record episodes',
      uploadLine(),
      recorderStatus,
      `track ${trackNumber} · step ${world.steps} / ${cfg.maxSteps}`,
    ].join('<br>');
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function runCollect() {
  const count = cfg.collectCars;
  const capture = createCapture(renderer, cfg, count);
  const worlds = Array.from({ length: count }, () => new World(cfg, capture.createScenery()));
  const recorders = worlds.map(() => new EpisodeRecorder(cfg));
  const drivers = new Array(count);
  const episodes = new Array(count).fill(0);
  let running = true;
  let totalFrames = 0;
  let windowFrames = 0;
  let windowStart = performance.now();
  let framesPerSecond = 0;
  let leaderAction = [0, 0, 0];
  setCanvasSizes(capture.width, capture.height);
  dom.previewLabel.textContent = `Model input of the ${count} cars (64 × 64 each)`;
  dom.help.innerHTML = 'Showing car 1. C camera · Space pause.<br>Episodes in progress are lost if the tab is closed.';

  const start = (k) => {
    const seed = episodeSeed(cfg.seed, k, episodes[k]++);
    const rng = worlds[k].reset(seed);
    drivers[k] = rng.next() < cfg.collect.randomDriverShare ? new RandomDriver(rng) : new AutoDriver(rng, cfg);
    recorders[k].begin({
      series: cfg.series,
      driver: drivers[k].name,
      mode: 'collect',
      car: k,
      seed,
      session_seed: cfg.seed,
      start_step: 0,
      date: new Date().toISOString(),
    });
  };
  worlds.forEach((_, k) => start(k));
  onKey('Space', () => {
    running = !running;
  });

  const step = () => {
    capture.render(worlds);
    worlds.forEach((world, k) => {
      const { action, end } = stepWorld(world, drivers[k], capture, k, recorders[k]);
      if (k === 0) leaderAction = action;
      if (end) {
        uploader.send(recorders[k].pack(end, world.track), recorders[k].length);
        start(k);
      }
    });
    totalFrames += count;
    windowFrames += count;
  };

  let previous = performance.now();
  const frame = (now) => {
    const dt = Math.min(0.1, (now - previous) / 1000);
    previous = now;
    const budgetStart = performance.now();
    while (running && uploader.pending < cfg.collect.maxPendingUploads && performance.now() - budgetStart < cfg.collect.frameBudgetMs) step();
    capture.draw(previewContext);
    present(worlds[0], leaderAction, 1, dt);

    const elapsed = performance.now() - windowStart;
    if (elapsed > 1000) {
      framesPerSecond = Math.round((windowFrames * 1000) / elapsed);
      windowFrames = 0;
      windowStart = performance.now();
      if (verbose) console.log(`[collect] ${framesPerSecond} frames/s · ${totalFrames} frames · ${uploader.episodes} episodes uploaded · ${uploader.errors} errors ${uploader.lastError}`);
    }
    const signs = cfg.signs.enabled ? `signs ${cfg.signs.distance} m before turns` : 'no signs';
    dom.speed.innerHTML = `${kmh(worlds[0].car.speed)}<small> km/h · car 1</small>`;
    dom.status.innerHTML = [
      running ? `<b>${framesPerSecond} frames/s</b>` : '<b>PAUSED</b> · Space to resume',
      `camera: ${CAMERA_LABELS[showcase.mode]}`,
      `series “${cfg.series}” · ${count} cars · ${cfg.view} view · ${signs} · fog ${cfg.fog.far} m`,
      `frames produced: ${totalFrames}`,
      uploadLine(),
      recorderStatus,
      'Keep this tab visible: Chrome throttles hidden tabs.',
    ].join('<br>');
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

function bindSettings() {
  const fields = dom.settings.elements;
  fields.mode.value = cfg.mode;
  fields.view.value = cfg.view;
  fields.series.value = cfg.series;
  fields.signs.checked = cfg.signs.enabled;
  fields.distance.value = cfg.signs.distance;
  fields.fog.value = cfg.fog.far;
  fields.cars.value = cfg.collectCars;
  dom.settings.addEventListener('submit', (event) => {
    event.preventDefault();
    const params = new URLSearchParams({
      mode: fields.mode.value,
      view: fields.view.value,
      series: fields.series.value,
      signs: fields.signs.checked ? '1' : '0',
      distance: fields.distance.value,
      fog: fields.fog.value,
      cars: fields.cars.value,
    });
    if (fields.seed.value.trim()) params.set('seed', fields.seed.value.trim());
    if (showcase.mode === 'model') params.set('camera', 'model');
    location.search = params.toString();
  });
}

resize();
window.addEventListener('resize', resize);
listenKeys();
checkRecorder();
bindSettings();
if (cfg.mode === 'collect') runCollect();
else runDrive();
