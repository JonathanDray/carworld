import * as THREE from 'three';
import { Rng } from '../sim/rng.js';
import { generateTrack } from '../sim/track.js';
import { Car } from '../sim/car.js';
import { buildDecor, disposeGeometries, rawColor } from './decor.js';

export class World {
  constructor(cfg, materials) {
    this.cfg = cfg;
    this.materials = materials;
    this.scene = new THREE.Scene();
    this.scene.background = rawColor(cfg.colors.sky);
    this.scene.fog = new THREE.Fog(rawColor(cfg.colors.sky), cfg.fog.near, cfg.fog.far);

    this.ground = new THREE.Mesh(new THREE.PlaneGeometry(800, 800), materials.grass);
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.position.y = -0.02;
    this.scene.add(this.ground);

    this.camera = new THREE.PerspectiveCamera(cfg.camera.fovDeg, 1, 0.1, cfg.fog.far + 10);
    this.car = new Car(cfg);
    this.decor = null;
    this.track = null;
    this.seed = 0;
    this.steps = 0;
  }

  reset(seed, startSpeed = null) {
    if (this.decor) {
      this.scene.remove(this.decor);
      disposeGeometries(this.decor);
    }
    const rng = new Rng(seed);
    this.seed = seed;
    this.track = generateTrack(rng, this.cfg);
    this.decor = buildDecor(this.track, this.cfg, this.materials);
    this.scene.add(this.decor);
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
    this.ground.position.x = x;
    this.ground.position.z = z;
  }
}
