export const FORMAT_VERSION = 1;

export function defaultConfig() {
  return {
    mode: 'drive',
    view: 'scenic',
    dt: 0.05,
    imageSize: 64,
    collectCars: 16,
    maxSteps: 1000,
    series: 'default',
    seed: null,
    camera: { height: 1.2, fovDeg: 70, pitchDown: 0.08 },
    track: {
      width: 8,
      length: 1600,
      straightMin: 40,
      straightMax: 160,
      radiusMin: 20,
      radiusMax: 70,
      angleMinDeg: 35,
      angleMaxDeg: 110,
      postSpacing: 20,
      dashLength: 3,
      dashGap: 3,
      maxAttempts: 40,
    },
    fog: { near: 5, far: 35 },
    signs: { enabled: false, distance: 60 },
    car: {
      wheelbase: 2.6,
      maxSteer: 0.45,
      grip: 8,
      acceleration: 6,
      braking: 14,
      rollingResistance: 0.05,
      drag: 0.006,
      grassDrag: 0.8,
      maxSpeed: 30,
      lostDistance: 12,
    },
    collect: {
      randomDriverShare: 0.2,
      maxStartSpeed: 15,
      frameBudgetMs: 12,
      maxPendingUploads: 8,
    },
    colors: {
      sky: 0xb9c6cf,
      grass: 0x4f8a3c,
      road: 0x55585c,
      line: 0xf2f2f2,
      post: 0xe8e8e8,
      pole: 0x777777,
      signLeft: 0xff8a00,
      signRight: 0x2f6bff,
      arrow: 0x111111,
    },
  };
}

export const sanitizeSeries = (name) => String(name).replace(/[^a-zA-Z0-9_-]/g, '').slice(0, 40);

export function applyQuery(cfg, search) {
  const query = new URLSearchParams(search);
  const number = (key, fallback) => {
    if (!query.has(key)) return fallback;
    const value = Number(query.get(key));
    return Number.isFinite(value) ? value : fallback;
  };

  if (query.has('mode')) cfg.mode = query.get('mode') === 'collect' ? 'collect' : 'drive';
  if (query.has('view')) cfg.view = query.get('view') === 'flat' ? 'flat' : 'scenic';
  if (query.has('signs')) cfg.signs.enabled = query.get('signs') !== '0';
  if (query.has('seed')) cfg.seed = Math.floor(number('seed', 1));
  if (query.has('series')) cfg.series = sanitizeSeries(query.get('series')) || cfg.series;
  cfg.signs.distance = Math.max(0, number('distance', cfg.signs.distance));
  cfg.fog.far = Math.max(cfg.fog.near + 1, number('fog', cfg.fog.far));
  cfg.collectCars = Math.round(Math.min(16, Math.max(1, number('cars', cfg.collectCars))));
  return cfg;
}
