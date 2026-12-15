import * as THREE from 'three';
import { buildLandscape, disposeLandscape } from '../scenery/landscape.js';
import { createSkyLight, createSunLight, placeSun } from '../scenery/sky.js';

const HAZE = 0xc6d0d9;
const CLEAR_SKY_FOG = 300;
const SHADOW_MAP_SIZE = 1024;
const SHADOW_EXTENT = 30;

export class ScenicScenery {
  constructor(cfg, environment) {
    this.cfg = cfg;
    const clearSky = cfg.fog.far >= CLEAR_SKY_FOG;
    this.scene = new THREE.Scene();
    this.scene.background = clearSky ? environment : new THREE.Color(HAZE);
    this.scene.environment = environment;
    this.scene.environmentIntensity = 0.3;
    this.scene.fog = new THREE.Fog(HAZE, cfg.fog.near, cfg.fog.far);
    this.light = createSunLight(SHADOW_MAP_SIZE, SHADOW_EXTENT);
    this.scene.add(this.light, this.light.target, createSkyLight());
    this.far = clearSky ? 12000 : cfg.fog.far + 10;
    this.landscape = null;
  }

  load(track, seed) {
    if (this.landscape) {
      this.scene.remove(this.landscape);
      disposeLandscape(this.landscape);
    }
    this.landscape = buildLandscape(track, this.cfg, seed);
    this.scene.add(this.landscape);
  }

  follow(x, z) {
    placeSun(this.light, x, z);
  }
}
