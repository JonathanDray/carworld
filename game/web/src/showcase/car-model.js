import * as THREE from 'three';
import { softDiscTexture } from '../scenery/textures.js';

const HALF_WHEELBASE = 1.35;
const HALF_TRACK = 0.8;
const WHEEL_RADIUS = 0.33;
const ARCH_RADIUS = 0.48;

function extrudeProfile(points, depth, bevel) {
  const shape = new THREE.Shape();
  shape.moveTo(points[0][0], points[0][1]);
  for (const p of points.slice(1)) {
    if (p.arch) shape.absarc(p.arch, 0.3, ARCH_RADIUS, Math.PI, 0, true);
    else shape.lineTo(p[0], p[1]);
  }
  shape.closePath();
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel * 0.8,
    bevelSegments: 4,
    curveSegments: 18,
  });
  geometry.translate(0, 0, -depth / 2);
  return geometry;
}

function buildWheel(rubber, chrome, black, side) {
  const wheel = new THREE.Group();
  const tire = new THREE.CylinderGeometry(WHEEL_RADIUS, WHEEL_RADIUS, 0.25, 28).rotateX(Math.PI / 2);
  const rim = new THREE.CylinderGeometry(0.22, 0.22, 0.26, 24).rotateX(Math.PI / 2);
  const spoke = new THREE.BoxGeometry(0.05, 0.36, 0.02);
  wheel.add(new THREE.Mesh(tire, rubber), new THREE.Mesh(rim, chrome));
  for (let k = 0; k < 5; k++) {
    const mesh = new THREE.Mesh(spoke, black);
    mesh.position.z = side * 0.135;
    mesh.rotation.z = (k * 2 * Math.PI) / 5;
    wheel.add(mesh);
  }
  return wheel;
}

export class CarModel {
  constructor(color = 0xb5121b) {
    this.root = new THREE.Group();
    this.body = new THREE.Group();
    this.root.add(this.body);

    const paint = new THREE.MeshPhysicalMaterial({ color, metalness: 0.55, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.06, envMapIntensity: 3 });
    const glass = new THREE.MeshPhysicalMaterial({ color: 0x0d1620, metalness: 0.9, roughness: 0.05, clearcoat: 1, envMapIntensity: 3 });
    const black = new THREE.MeshStandardMaterial({ color: 0x111214, roughness: 0.6, metalness: 0.2 });
    const chrome = new THREE.MeshStandardMaterial({ color: 0xd8dde2, roughness: 0.18, metalness: 1 });
    const rubber = new THREE.MeshStandardMaterial({ color: 0x1a1a1a, roughness: 0.95 });
    const plate = new THREE.MeshStandardMaterial({ color: 0xf2f2ea, roughness: 0.4 });
    const headlight = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xfff2d0, emissiveIntensity: 2.2 });
    this.tailLight = new THREE.MeshStandardMaterial({ color: 0x500000, emissive: 0xff1a10, emissiveIntensity: 1.2 });

    const shell = extrudeProfile([
      [-2.06, 0.3],
      { arch: -HALF_WHEELBASE },
      { arch: HALF_WHEELBASE },
      [1.95, 0.3], [2.12, 0.42], [2.1, 0.64], [1.9, 0.84], [0.5, 0.98],
      [-1.55, 1.0], [-2.05, 0.96], [-2.12, 0.78], [-2.12, 0.42],
    ], 1.62, 0.1);
    const cabin = extrudeProfile([[0.62, 0.94], [-0.15, 1.36], [-0.95, 1.36], [-1.78, 0.97], [-1.78, 0.9], [0.62, 0.9]], 1.34, 0.07);
    const roof = extrudeProfile([[-0.08, 1.37], [-0.98, 1.37], [-0.98, 1.41], [-0.08, 1.41]], 1.3, 0.05);
    this.body.add(new THREE.Mesh(shell, paint), new THREE.Mesh(cabin, glass), new THREE.Mesh(roof, paint));

    const box = (size, material, position) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size), material);
      mesh.position.set(...position);
      this.body.add(mesh);
    };
    box([0.32, 0.04, 1.7], paint, [-1.98, 1.17, 0]);
    for (const z of [-0.55, 0.55]) {
      box([0.06, 0.16, 0.05], black, [-1.95, 1.07, z]);
      box([0.06, 0.11, 0.42], headlight, [2.215, 0.7, z]);
      box([0.1, 0.09, 0.14], chrome, [-2.23, 0.3, z]);
    }
    for (const z of [-0.92, 0.92]) box([0.16, 0.1, 0.18], paint, [0.42, 1.03, z]);
    for (const z of [-0.56, 0.56]) box([0.05, 0.11, 0.55], this.tailLight, [-2.225, 0.84, z]);
    box([0.05, 0.03, 0.5], this.tailLight, [-2.225, 0.84, 0]);
    box([0.05, 0.16, 0.9], black, [2.2, 0.5, 0]);
    box([0.14, 0.2, 1.74], black, [-2.17, 0.34, 0]);
    box([0.02, 0.13, 0.46], plate, [-2.245, 0.6, 0]);

    this.wheels = [];
    for (const x of [HALF_WHEELBASE, -HALF_WHEELBASE]) {
      for (const z of [HALF_TRACK, -HALF_TRACK]) {
        const pivot = new THREE.Group();
        pivot.position.set(x, WHEEL_RADIUS, z);
        const wheel = buildWheel(rubber, chrome, black, Math.sign(z));
        pivot.add(wheel);
        this.root.add(pivot);
        this.wheels.push({ pivot, wheel, front: x > 0 });
      }
    }

    this.root.traverse((child) => {
      if (child.isMesh) child.castShadow = child.receiveShadow = true;
    });

    const contactShadow = new THREE.Mesh(
      new THREE.PlaneGeometry(5.2, 2.6),
      new THREE.MeshBasicMaterial({
        map: softDiscTexture('0,0,0'),
        transparent: true,
        opacity: 0.6,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -8,
        polygonOffsetUnits: -8,
      }),
    );
    contactShadow.rotation.x = -Math.PI / 2;
    contactShadow.position.y = 0.06;
    this.root.add(contactShadow);

    this.roll = 0;
    this.pitch = 0;
  }

  update({ pose, steer, speed, lateralAccel, longitudinalAccel, brake, dt, maxSteer }) {
    this.root.position.set(pose.x, 0, pose.z);
    this.root.rotation.y = -pose.heading;
    const smoothing = 1 - Math.exp(-dt * 6);
    this.roll += (THREE.MathUtils.clamp(-lateralAccel * 0.012, -0.09, 0.09) - this.roll) * smoothing;
    this.pitch += (THREE.MathUtils.clamp(longitudinalAccel * 0.006, -0.05, 0.05) - this.pitch) * smoothing;
    this.body.rotation.set(this.roll, 0, this.pitch);
    for (const { pivot, wheel, front } of this.wheels) {
      if (front) pivot.rotation.y = -steer * maxSteer;
      wheel.rotation.z -= (speed * dt) / WHEEL_RADIUS;
    }
    this.tailLight.emissiveIntensity = brake > 0.05 ? 5 : 1.2;
  }

  rearWheelPositions() {
    return this.wheels.filter((w) => !w.front).map((w) => w.pivot.getWorldPosition(new THREE.Vector3()));
  }
}
