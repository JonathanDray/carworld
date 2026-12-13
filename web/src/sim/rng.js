export class Rng {
  constructor(seed) {
    this.state = seed | 0;
  }

  next() {
    this.state = (this.state + 0x6d2b79f5) | 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  range(min, max) {
    return min + (max - min) * this.next();
  }

  int(min, max) {
    return min + Math.floor((max - min + 1) * this.next());
  }

  sign() {
    return this.next() < 0.5 ? -1 : 1;
  }

  normal() {
    let u = 0;
    while (u === 0) u = this.next();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * this.next());
  }
}

export function episodeSeed(sessionSeed, car, episode) {
  let h = (sessionSeed | 0) ^ 0x9e3779b9;
  h = Math.imul(h ^ (car + 0x85ebca6b), 0xc2b2ae35);
  h = Math.imul(h ^ (episode + 0x27d4eb2f), 0x165667b1);
  return (h ^ (h >>> 16)) | 0;
}
