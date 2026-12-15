import * as THREE from 'three';
import { Rng } from '../sim/rng.js';
import { generateTrack } from '../sim/track.js';
import { Car } from '../sim/car.js';

export class World {
  constructor(cfg, scenery) {
    this.cfg = cfg;
    this.scenery = scenery;
    this.scene = scenery.scene;
    this.camera = new THREE.PerspectiveCamera(cfg.camera.fovDeg, 1, 0.1, scenery.far);
    this.car = new Car(cfg);
    this.track = null;
    this.seed = 0;
    this.steps = 0;
  }

  reset(seed, startSpeed = null) {
    const rng = new Rng(seed);
    this.seed = seed;
    this.track = generateTrack(rng, this.cfg);
    this.scenery.load(this.track, seed);
    this.car.place(this.track, 5, startSpeed ?? rng.range(0, this.cfg.collect.maxStartSpeed));
    this.steps = 0;
    this.placeCamera();
    return rng;
  }

  placeCamera(camera = this.camera) {
    const { height, pitchDown } = this.cfg.camera;
    const { x, z, heading } = this.car;
    const fx = Math.cos(heading);
    const fz = Math.sin(heading);
    camera.position.set(x, height, z);
    camera.lookAt(x + 10 * fx, height - 10 * pitchDown, z + 10 * fz);
    this.scenery.follow(x, z);
  }
}
