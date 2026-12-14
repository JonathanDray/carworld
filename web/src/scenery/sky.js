import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';

const SUN_ELEVATION_DEG = 26;
const SUN_AZIMUTH_DEG = 200;
const SUN_DISTANCE = 150;

export const SUN = new THREE.Vector3().setFromSphericalCoords(
  1,
  THREE.MathUtils.degToRad(90 - SUN_ELEVATION_DEG),
  THREE.MathUtils.degToRad(SUN_AZIMUTH_DEG),
);

export function configureSky(uniforms, cloudCoverage) {
  uniforms.turbidity.value = 7;
  uniforms.rayleigh.value = 1.4;
  uniforms.mieCoefficient.value = 0.006;
  uniforms.mieDirectionalG.value = 0.86;
  uniforms.sunPosition.value.copy(SUN);
  if (uniforms.cloudCoverage) {
    uniforms.cloudCoverage.value = cloudCoverage;
    uniforms.cloudDensity.value = 0.45;
    uniforms.cloudElevation.value = 0.55;
  }
}

export function bakeSkyEnvironment(renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const scene = new THREE.Scene();
  const sky = new Sky();
  sky.scale.setScalar(50);
  configureSky(sky.material.uniforms, 0);
  scene.add(sky);
  const texture = pmrem.fromScene(scene, 0, 0.1, 100).texture;
  pmrem.dispose();
  sky.geometry.dispose();
  sky.material.dispose();
  return texture;
}

export function createSunLight(shadowMapSize, extent) {
  const light = new THREE.DirectionalLight(0xffe0bd, 3.2);
  light.castShadow = true;
  light.shadow.mapSize.set(shadowMapSize, shadowMapSize);
  light.shadow.bias = -0.0004;
  light.shadow.normalBias = 0.03;
  Object.assign(light.shadow.camera, { left: -extent, right: extent, top: extent, bottom: -extent, near: 1, far: 400 });
  light.shadow.camera.updateProjectionMatrix();
  return light;
}

export const createSkyLight = () => new THREE.HemisphereLight(0xc2d8ff, 0x4d5a2c, 0.5);

export function placeSun(light, x, z) {
  light.position.set(x + SUN.x * SUN_DISTANCE, SUN.y * SUN_DISTANCE, z + SUN.z * SUN_DISTANCE);
  light.target.position.set(x, 0, z);
  light.target.updateMatrixWorld();
}
