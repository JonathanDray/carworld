import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { CarModel } from './car-model.js';
import { buildLandscape, disposeLandscape } from '../scenery/landscape.js';
import { bakeSkyEnvironment, configureSky, createSkyLight, createSunLight, placeSun } from '../scenery/sky.js';
import { softDiscTexture } from '../scenery/textures.js';

export const CAMERA_MODES = ['chase', 'hood', 'model'];

const CHASE_DISTANCE = 6.8;
const CHASE_HEIGHT = 2.5;

class Particles {
  constructor(scene, capacity = 180) {
    const texture = softDiscTexture();
    this.pool = Array.from({ length: capacity }, () => {
      const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false, opacity: 0 }));
      sprite.visible = false;
      scene.add(sprite);
      return { sprite, age: 0, life: 1, velocity: new THREE.Vector3() };
    });
    this.cursor = 0;
  }

  emit(position, color) {
    const p = this.pool[this.cursor];
    this.cursor = (this.cursor + 1) % this.pool.length;
    p.sprite.position.set(position.x + (Math.random() - 0.5) * 0.4, 0.25, position.z + (Math.random() - 0.5) * 0.4);
    p.velocity.set((Math.random() - 0.5) * 1.2, 0.5 + Math.random() * 0.8, (Math.random() - 0.5) * 1.2);
    p.age = 0;
    p.life = 0.7 + Math.random() * 0.9;
    p.sprite.material.color.set(color);
    p.sprite.visible = true;
  }

  update(dt) {
    for (const p of this.pool) {
      if (!p.sprite.visible) continue;
      p.age += dt;
      const t = p.age / p.life;
      if (t >= 1) {
        p.sprite.visible = false;
        continue;
      }
      p.sprite.position.addScaledVector(p.velocity, dt);
      p.sprite.scale.setScalar(0.6 + 2.8 * t);
      p.sprite.material.opacity = 0.42 * (1 - t);
    }
  }
}

export class Showcase {
  constructor(renderer, cfg) {
    this.renderer = renderer;
    this.cfg = cfg;
    this.scene = new THREE.Scene();
    this.sky = new Sky();
    this.sky.scale.setScalar(9000);
    configureSky(this.sky.material.uniforms, 0.35);
    this.scene.add(this.sky);
    this.scene.environment = bakeSkyEnvironment(renderer);
    this.scene.environmentIntensity = 0.3;
    this.scene.fog = new THREE.FogExp2(0xc6d0d9, 0.0006);

    this.light = createSunLight(2048, 45);
    this.scene.add(this.light, this.light.target, createSkyLight());

    this.car = new CarModel();
    this.scene.add(this.car.root);
    this.particles = new Particles(this.scene);
    this.camera = new THREE.PerspectiveCamera(60, 1, 0.3, 12000);
    this.mode = 'chase';
    this.landscape = null;
    this.track = null;
    this.cameraReady = false;
    this.cameraHeading = 0;
    this.time = 0;
  }

  nextCamera() {
    this.mode = CAMERA_MODES[(CAMERA_MODES.indexOf(this.mode) + 1) % CAMERA_MODES.length];
    this.cameraReady = false;
    return this.mode;
  }

  resize(width, height) {
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  load(track, seed) {
    if (this.landscape) {
      this.scene.remove(this.landscape);
      disposeLandscape(this.landscape);
    }
    this.landscape = buildLandscape(track, this.cfg, seed);
    this.scene.add(this.landscape);
    this.track = track;
    this.cameraReady = false;
  }

  follow(world, action, alpha, dt) {
    if (world.track !== this.track) this.load(world.track, world.seed);
    const { car } = world;
    const lerp = (a, b) => a + (b - a) * alpha;
    const pose = { x: lerp(car.prevX, car.x), z: lerp(car.prevZ, car.z), heading: lerp(car.prevHeading, car.heading) };
    const speed = lerp(car.prevSpeed, car.speed);

    this.car.update({
      pose,
      steer: action[0],
      speed,
      lateralAccel: (car.speed * (car.heading - car.prevHeading)) / this.cfg.dt,
      longitudinalAccel: (car.speed - car.prevSpeed) / this.cfg.dt,
      brake: action[2],
      dt,
      maxSteer: this.cfg.car.maxSteer,
    });

    if ((car.slipping && car.speed > 6) || (!car.onRoad && car.speed > 3)) {
      for (const position of this.car.rearWheelPositions()) this.particles.emit(position, car.onRoad ? 0xe6e6e6 : 0x9c8a64);
    }
    this.particles.update(dt);
    this.placeCamera(pose, speed, dt, car.onRoad);

    placeSun(this.light, pose.x, pose.z);
    this.sky.position.copy(this.camera.position);
    this.time += dt;
    if (this.sky.material.uniforms.time) this.sky.material.uniforms.time.value = this.time;
  }

  placeCamera(pose, speed, dt, onRoad) {
    const camera = this.camera;
    const fx = Math.cos(pose.heading);
    const fz = Math.sin(pose.heading);
    if (this.mode === 'hood') {
      const { height, pitchDown, fovDeg } = this.cfg.camera;
      camera.position.set(pose.x + 0.2 * fx, height, pose.z + 0.2 * fz);
      camera.lookAt(pose.x + 10 * fx, height - 10 * pitchDown, pose.z + 10 * fz);
      camera.fov = fovDeg;
    } else {
      if (this.cameraReady) {
        const turn = pose.heading - this.cameraHeading;
        this.cameraHeading += Math.atan2(Math.sin(turn), Math.cos(turn)) * (1 - Math.exp(-dt * 5));
      } else {
        this.cameraHeading = pose.heading;
      }
      const cx = Math.cos(this.cameraHeading);
      const cz = Math.sin(this.cameraHeading);
      camera.position.set(pose.x - CHASE_DISTANCE * cx, CHASE_HEIGHT, pose.z - CHASE_DISTANCE * cz);
      if (!onRoad && speed > 2) camera.position.y += (Math.random() - 0.5) * 0.05 * Math.min(speed, 15) / 15;
      camera.lookAt(pose.x + 3 * fx, 1.0, pose.z + 3 * fz);
      camera.fov = 60 + 0.2 * Math.min(speed, 30);
    }
    camera.updateProjectionMatrix();
    this.cameraReady = true;
  }

  render() {
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.scene, this.camera);
  }
}
