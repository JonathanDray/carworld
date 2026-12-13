import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { CarModel } from './car-model.js';
import { buildLandscape, disposeLandscape } from './landscape.js';
import { softDiscTexture } from './textures.js';

export const CAMERA_MODES = ['chase', 'hood', 'model'];

const SUN_ELEVATION_DEG = 26;
const SUN_AZIMUTH_DEG = 200;
const CHASE_DISTANCE = 6.8;
const CHASE_HEIGHT = 2.5;

function configureSky(uniforms, sun, cloudCoverage) {
  uniforms.turbidity.value = 7;
  uniforms.rayleigh.value = 1.4;
  uniforms.mieCoefficient.value = 0.006;
  uniforms.mieDirectionalG.value = 0.86;
  uniforms.sunPosition.value.copy(sun);
  if (uniforms.cloudCoverage) {
    uniforms.cloudCoverage.value = cloudCoverage;
    uniforms.cloudDensity.value = 0.45;
    uniforms.cloudElevation.value = 0.55;
  }
}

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
    this.sun = new THREE.Vector3().setFromSphericalCoords(
      1,
      THREE.MathUtils.degToRad(90 - SUN_ELEVATION_DEG),
      THREE.MathUtils.degToRad(SUN_AZIMUTH_DEG),
    );

    this.sky = new Sky();
    this.sky.scale.setScalar(9000);
    configureSky(this.sky.material.uniforms, this.sun, 0.35);
    this.scene.add(this.sky);
    this.scene.environment = this.bakeEnvironment();
    this.scene.environmentIntensity = 0.3;
    this.scene.fog = new THREE.FogExp2(0xc6d0d9, 0.0006);

    this.light = new THREE.DirectionalLight(0xffe0bd, 3.2);
    this.light.castShadow = true;
    this.light.shadow.mapSize.set(2048, 2048);
    this.light.shadow.bias = -0.0004;
    this.light.shadow.normalBias = 0.03;
    Object.assign(this.light.shadow.camera, { left: -45, right: 45, top: 45, bottom: -45, near: 1, far: 400 });
    this.light.shadow.camera.updateProjectionMatrix();
    this.scene.add(this.light, this.light.target, new THREE.HemisphereLight(0xc2d8ff, 0x4d5a2c, 0.5));

    this.car = new CarModel();
    this.scene.add(this.car.root);
    this.particles = new Particles(this.scene);
    this.camera = new THREE.PerspectiveCamera(60, 1, 0.3, 12000);
    this.mode = 'chase';
    this.landscape = null;
    this.track = null;
    this.cameraReady = false;
    this.time = 0;
  }

  bakeEnvironment() {
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const scene = new THREE.Scene();
    const sky = new Sky();
    sky.scale.setScalar(50);
    configureSky(sky.material.uniforms, this.sun, 0);
    scene.add(sky);
    const texture = pmrem.fromScene(scene, 0, 0.1, 100).texture;
    pmrem.dispose();
    return texture;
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

    this.light.position.set(pose.x + this.sun.x * 150, this.sun.y * 150, pose.z + this.sun.z * 150);
    this.light.target.position.set(pose.x, 0, pose.z);
    this.light.target.updateMatrixWorld();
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
      const target = new THREE.Vector3(pose.x - CHASE_DISTANCE * fx, CHASE_HEIGHT, pose.z - CHASE_DISTANCE * fz);
      if (this.cameraReady) camera.position.lerp(target, 1 - Math.exp(-dt * 5));
      else camera.position.copy(target);
      if (!onRoad && speed > 2) camera.position.y += (Math.random() - 0.5) * 0.05 * Math.min(speed, 15) / 15;
      camera.lookAt(pose.x + 3 * fx, 1.0, pose.z + 3 * fz);
      camera.fov = 60 + 0.4 * Math.min(speed, 30);
    }
    camera.updateProjectionMatrix();
    this.cameraReady = true;
  }

  render() {
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.scene, this.camera);
  }
}
