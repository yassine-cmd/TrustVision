import { REAL_DATASET_TEXTURES, TEST_DATASET_PLATES } from './dataset_samples.js';

export const G = Object.freeze({
  beltY: .82, beltWidth: .80, head: 3.10, drumR: .088, beltSkin: .005,
  encoderR: .040, encoderPpr: 4096, pulseDivider: 3, pixels: 4096, fov: .76,
  plateW: .58, plateL: .68, plateH: .006, eyeZ: -.72, scanZ: 0,
  eyeY: .823, sensorX: .49, lensY: 1.514, lightZ: .32, lightAngle: 26 * Math.PI / 180,
  pickX: -1.46, pickZ: -2.52, supplyY: .48, carryY: 1.195, cupR: .034,
  rejectZ: 1.66, paddleRest: -.393, stroke: .965, releaseStroke: .852,
  chuteLip: 1.42, outLip: 3.81, scrapY: .52, outputY: .54,
  scrapStop: 2.17, outputStop: 4.35,
});

export const BAYS = Object.freeze({
  bay1: { id: 'bay1', name: 'Baie 1 : Retouche & Ébavurage', z: 0.95, lane: 'rework', classes: ['Sc', 'Pa'] },
  bay2: { id: 'bay2', name: 'Baie 2 : Alerte Usure Cylindres', z: 1.80, lane: 'tooling', classes: ['PS', 'RS'] },
  bay3: { id: 'bay3', name: 'Baie 3 : Rebut Refusion Four', z: 2.65, lane: 'scrap', classes: ['Cr', 'In'] },
});

const BAY_OF_CLASS = Object.fromEntries(Object.values(BAYS).flatMap((bay) => bay.classes.map((code) => [code, bay])));

// The bay follows the decision, never the true label. A plate without a decision
// stops at the first bay; a rejected plate without a usable class goes to scrap.
export function assignPlateBay(p) {
  if (p.route === 'pass') {
    p.targetBay = null;
    p.divertZ = null;
    p.lane = 'pass';
    return;
  }
  let bay = p.route ? BAY_OF_CLASS[p.result?.predictedClass] ?? BAYS.bay3 : null;
  // The belt cannot go back: a plate under review waits at the first bay that S2 or CLIP chose.
  const clipBay = p.route === 'review' ? BAY_OF_CLASS[p.result?.secondOpinion?.predictedClass] : null;
  if (clipBay && clipBay.z < bay.z) bay = clipBay;
  p.targetBay = bay?.id ?? null;
  p.divertZ = bay?.z ?? BAYS.bay1.z;
  p.lane = bay?.lane ?? null;
}

export const CLASSES = Object.freeze({
  OK: 'Plaque témoin', Cr: 'Faïençage', In: 'Inclusions', Pa: 'Incrustations (Patches)',
  PS: 'Surfaces piquées', RS: 'Calamine incrustée', Sc: 'Rayures de laminage',
});
export const NEU = ['Cr', 'In', 'Pa', 'PS', 'RS', 'Sc'];
export const LINE_PITCH = G.pulseDivider * 2 * Math.PI * G.encoderR / G.encoderPpr;
export const BELT_PERIMETER = 4 * G.head + 2 * Math.PI * G.drumR;
export const STEP = 1 / 120;
export const X_CHAIN = { fixed: -1.59, base: 1.851, radius: .09, travel: 1.59, lead: .11 };
export const Y_CHAIN = { fixed: -.045, base: 0, radius: .048, travel: .76, lead: .065 };
// Telescopic picker: rail ends and runner-block heights. The mast is fixed to the carriage; the
// slide moves half as fast as the cups (2:1 belt); block heights are measured on their own stage.
export const STAGE = Object.freeze({ mastRail: [1.04, 1.72], liftBlocks: [.170, .490], headRail: [.115, .785], headBlocks: [.450, .750] });
export const slideHeight = (cupY) => (cupY + G.carryY) / 2;
export const zCarrierPosition = (cupY) => G.carryY - cupY;
export const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
export const lerp = (a, b, t) => a + (b - a) * t;
export const ease = (t) => t * t * t * (10 + t * (-15 + 6 * t));
export const approach = (now, target, maxDelta) => now + clamp(target - now, -maxDelta, maxDelta);
const mod = (x, n) => ((x % n) + n) % n;

export function beltPose(s) {
  const r = G.drumR, h = G.head, y = G.beltY - r, span = 2 * h, arc = Math.PI * r;
  s = mod(s, BELT_PERIMETER);
  if (s < span) return { y: G.beltY, z: s - h, ny: 1, nz: 0 };
  s -= span;
  if (s < arc) {
    const a = s / r;
    return { y: y + r * Math.cos(a), z: h + r * Math.sin(a), ny: Math.cos(a), nz: Math.sin(a) };
  }
  s -= arc;
  if (s < span) return { y: y - r, z: h - s, ny: -1, nz: 0 };
  const a = (s - span) / r;
  return { y: y - r * Math.cos(a), z: -h - r * Math.sin(a), ny: -Math.cos(a), nz: -Math.sin(a) };
}

export function shaftAngles(distance) {
  return { drum: distance / G.drumR, returnIdler: -distance / .027, encoder: -distance / G.encoderR };
}

export function carrierLength(chain) {
  return chain.travel + 2 * chain.lead + Math.PI * chain.radius;
}

export function carrierPose(chain, moving, s) {
  const { fixed, base, radius } = chain;
  const bend = (carrierLength(chain) + fixed + moving - Math.PI * radius) / 2;
  const lower = bend - fixed;
  if (s <= lower) return { x: fixed + s, y: base, angle: 0 };
  const a = (s - lower) / radius;
  if (a < Math.PI) return { x: bend + radius * Math.sin(a), y: base + radius * (1 - Math.cos(a)), angle: a };
  return { x: bend - radius * (a - Math.PI), y: base + 2 * radius, angle: Math.PI };
}

// The first roller clears the conveyor side rail; a transfer plate bridges the gap.
// The last roller of each guide is the one the plates tip over (chuteLip, outLip).
export const rejectRollerX = Array.from({ length: 11 }, (_, i) => .545 + i * (G.chuteLip - .545) / 10);
// The first roller clears the belt where it wraps around the head drum.
export const outRollerZ = Array.from({ length: 8 }, (_, i) => 3.203 + i * (G.outLip - 3.203) / 7);

// Scissor lift, seen from the side and measured from the table centre. The left pins are
// fixed, the right ends roll, and both arms share a hinge at mid-length, so the deck stays level.
export const LIFT = Object.freeze({ arm: .68, pivotX: -.32, baseY: .065, deckDrop: .070, ramX: .36, ramY: .085,
  barrel: .335, rod: .30 });
export function scissorPose(deckY) {
  const rise = deckY - LIFT.deckDrop - LIFT.baseY, run = Math.sqrt(LIFT.arm ** 2 - rise ** 2);
  const hinge = { x: LIFT.pivotX + run / 2, y: LIFT.baseY + rise / 2 };
  const dx = hinge.x - LIFT.ramX, dy = hinge.y - LIFT.ramY;
  return { rise, run, angle: Math.atan2(rise, run), hinge, ram: Math.hypot(dx, dy), ramAngle: Math.atan2(-dx, dy) };
}

export function support(kind, q) {
  const [flat, tangent, grade] = kind === 'chute' ? [.74, 1.12, .226] : [G.head, 3.41, .167];
  const t = clamp((q - flat) / (tangent - flat), 0, 1);
  const slope = -grade * t;
  const h = G.beltY - grade * (.5 * (tangent - flat) * t * t + Math.max(0, q - tangent));
  return { h, slope, angle: Math.atan(slope) };
}

const half = G.plateH / 2;
const INFEED_CODES = ['Pa', 'OK', 'In', 'PS', 'OK', 'Cr', 'RS', 'OK', 'Sc', 'PS', 'OK', 'Cr', 'OK', 'RS', 'Pa', 'OK', 'In', 'Sc'];
const GRAVITY = 9.81;
const BRAKE = 2.45;
const ROLLING = .02; // resistance of a flat steel plate on free ball-bearing rollers
const FRICTION = .45; // steel sliding on steel, or on the rubber belt

// Free plate on the guides: gravity along the slope, rolling resistance, and the part still on the stopped belt.
function guideAcceleration(kind, q) {
  const { slope } = support(kind, q);
  const dragged = kind === 'chute' ? clamp((G.beltWidth / 2 - q) / G.plateW + .5, 0, 1) : 0;
  return -GRAVITY * (slope + ROLLING + (FRICTION - ROLLING) * dragged) / (1 + slope * slope);
}

function plate(id, code, x, y, z, state) {
  const p = { id, code, x, y, z, angle: 0, vx: 0, vy: 0, vz: 0, state, route: null,
    armed: state === 'belt' && z + G.plateL / 2 >= G.eyeZ, capture: null, result: null };
  p.prev = { x, y, z, angle: 0 };
  return p;
}

export class Machine {
  constructor(onCapture = () => {}) {
    this.onCapture = onCapture;
    this.runId = 0;
    this.targetSpeed = .8;
    this.reset();
  }

  reset() {
    this.runId++;
    this.time = this.distance = this.speed = 0;
    this.job = this.scan = this.lastResult = this.lastSample = null;
    this.head = { x: G.pickX, cupY: G.carryY, phase: 'home', t: 0, plate: null };
    this.actuators = {
      bay1: { id: 'bay1', z: 0.95, phase: 'home', t: 0, stroke: 0, prevStroke: 0, plate: null },
      bay2: { id: 'bay2', z: 1.80, phase: 'home', t: 0, stroke: 0, prevStroke: 0, plate: null },
      bay3: { id: 'bay3', z: 2.65, phase: 'home', t: 0, stroke: 0, prevStroke: 0, plate: null },
    };
    this.actuator = this.actuators.bay2;
    this.rollers = [
      ...rejectRollerX.map((q) => ({ q, z: 0.95, kind: 'chute', angle: 0, prev: 0, velocity: 0 })),
      ...rejectRollerX.map((q) => ({ q, z: 1.80, kind: 'chute', angle: 0, prev: 0, velocity: 0 })),
      ...rejectRollerX.map((q) => ({ q, z: 2.65, kind: 'chute', angle: 0, prev: 0, velocity: 0 })),
      ...outRollerZ.map((q) => ({ q, z: 0, kind: 'runout', angle: 0, prev: 0, velocity: 0 })),
    ];
    this.prev = { x: G.pickX, cupY: G.carryY, stroke: 0, distance: 0 };
    this.output = { pass: [], rework: [], tooling: [], scrap: [], reject: [] };
    this.log = [];
    this.eye = null;
    this.note = '';
    const y = G.beltY + half;
    const p1Sample = TEST_DATASET_PLATES?.[0];
    const p2Sample = TEST_DATASET_PLATES?.[1];
    const p3Sample = TEST_DATASET_PLATES?.[2];

    const reference = plate(1, p1Sample ? p1Sample.gt_code : 'OK', 0, y, 2.43, 'belt');
    reference.route = 'pass';
    reference.armed = false;
    reference.datasetSample = p1Sample;

    const staging = [
      plate(2, p2Sample ? p2Sample.gt_code : 'Sc', 0, y, -.355, 'belt'),
      plate(3, p3Sample ? p3Sample.gt_code : 'OK', 0, y, -1.58, 'belt'),
    ];
    staging[0].datasetSample = p2Sample;
    staging[1].datasetSample = p3Sample;

    const infeedSamples = (TEST_DATASET_PLATES && TEST_DATASET_PLATES.length > 3)
      ? TEST_DATASET_PLATES.slice(3)
      : INFEED_CODES.map(code => ({ gt_code: code }));

    this.inventory = infeedSamples.map((s, i) => {
      const p = plate(i + 4, s.gt_code, G.pickX, G.supplyY + half + G.plateH * (infeedSamples.length - 1 - i), G.pickZ, 'stock');
      p.datasetSample = s;
      return p;
    }).reverse();
    this.stackSize = this.inventory.length;
    this.tableY = G.supplyY;

    this.plates = [reference, ...staging, ...this.inventory.slice().reverse()];
    this.plates.forEach(assignPlateBay);
  }

  queue(code) {
    if (!Object.hasOwn(CLASSES, code)) return false;
    const next = this.inventory.slice().reverse().find((p) => p !== this.head.plate && !p.manual);
    if (!next) return false;
    const samples = REAL_DATASET_TEXTURES[code];
    next.code = code;
    next.datasetSample = samples[next.id % samples.length];
    next.manual = true;
    return true;
  }

  get count() { return Math.floor(this.distance / (LINE_PITCH / G.pulseDivider)); }
  get review() { return this.plates.find((p) => p.state === 'belt' && p.route === 'review' && Math.abs(p.z - (p.divertZ ?? G.rejectZ)) < .001 && this.speed === 0); }
  get ejecting() { return Object.values(this.actuators).some((a) => a.phase !== 'home'); }
  get moving() { return this.plates.some((p) => p.state !== 'settled'); }

  resolve(id, result) {
    const p = this.plates.find((item) => item.capture?.id === id && !item.result);
    if (!p || !['pass', 'reject', 'review'].includes(result.disposition)) return false;
    p.result = result;
    p.route = result.disposition;
    this.lastResult = result;
    assignPlateBay(p);
    this.log.unshift({ item: p, captureId: id, time: this.time });
    return true;
  }

  routeToReject() {
    const p = this.review;
    if (!p) return false;
    p.route = 'reject';
    assignPlateBay(p);
    const bay = Object.values(BAYS).findIndex((b) => b.z === p.divertZ) + 1;
    this.note = `Tôle #${p.id} envoyée en baie ${bay} par l'opérateur`;
    return true;
  }

  // The operator trusts CLIP: its class replaces the one of S2.
  followClip() {
    const p = this.review;
    if (!p?.result?.secondOpinion) return false;
    p.result = { ...p.result, ...p.result.secondOpinion, followedClip: true };
    return this.routeToReject();
  }

  routeToPass() {
    const p = this.review;
    if (!p) return false;
    p.route = 'pass';
    assignPlateBay(p);
    this.note = `Tôle #${p.id} validée par l'opérateur`;
    return true;
  }

  step(dt = STEP) {
    this.time += dt;
    this.prev = { x: this.head.x, cupY: this.head.cupY, stroke: this.actuator.stroke, distance: this.distance };
    this.plates.forEach((p) => {
      if (p.state !== 'stock' && p.state !== 'settled') Object.assign(p.prev, { x: p.x, y: p.y, z: p.z, angle: p.angle });
    });
    this.tickLoader(dt);
    let minRoom = Infinity;
    for (const p of this.plates) {
      if (p.state === 'belt' && p.route !== 'pass' && p.divertZ && p.z <= p.divertZ) {
        const dist = p.divertZ - p.z;
        if (dist < minRoom) minRoom = dist;
      }
    }
    const room = minRoom;
    const interlocked = ['wait', 'place', 'vent'].includes(this.head.phase) ||
      (this.head.phase === 'raise' && this.head.cupY < G.beltY + .05) || this.ejecting;
    const demand = this.moving && !interlocked ? Math.min(this.targetSpeed, Math.sqrt(2 * BRAKE * room)) : 0;
    const vNext = approach(this.speed, demand, dt * (demand < this.speed ? BRAKE : 1.75));
    const d = Math.min(room, (this.speed + vNext) * .5 * dt);
    this.speed = d >= room ? 0 : vNext;
    this.distance += d;
    this.note = interlocked ? (this.ejecting ? 'Verrouillage éjecteur' : 'Verrouillage alimentation') : '';
    this.eye = null;

    for (const p of this.plates) {
      if (p.state === 'belt') {
        const before = p.z;
        p.z += d;
        p.vz = this.speed;
        const nose = p.z + G.plateL / 2;
        if (!p.armed && before + G.plateL / 2 <= G.eyeZ && nose >= G.eyeZ) p.armed = true;
        if (nose >= G.eyeZ && p.z - G.plateL / 2 < G.eyeZ) this.eye = p;
        if (p.armed && !p.route && nose >= G.scanZ && !p.capture?.complete) this.capture(p);
        if (p.z >= G.head) {
          p.state = 'runout';
          this.onSupport(p, 'runout', p.z);
        }
      } else if (p.state === 'chute' || p.state === 'runout') {
        this.tickGuide(p, dt);
      } else if (p.state === 'fall' || p.state === 'landing') {
        this.tickCatch(p, dt);
      }
    }

    for (const bayKey of ['bay1', 'bay2', 'bay3']) {
      const bay = this.actuators[bayKey];
      const p = this.plates.find(item => item.state === 'belt' && item.targetBay === bayKey && Math.abs(item.z - bay.z) < 0.001);
      if (p && this.speed === 0 && bay.phase === 'home') {
        if (p.route === 'reject') {
          p.state = 'indexed';
          bay.phase = 'extend';
          bay.t = 0;
          bay.stroke = 0;
          bay.plate = p;
        } else {
          this.note = p.route === 'review' ? 'Arrêt contrôle opérateur' : 'En attente du modèle';
        }
      }
    }
    this.tickPusher(dt);
    this.tickRollers(dt);
  }

  tickRollers(dt) {
    for (const r of this.rollers) {
      const reject = r.kind === 'chute';
      const p = this.plates.find((p) => reject
        ? ['pushing', 'chute', 'fall'].includes(p.state) && p.lane !== 'pass' && Math.abs(r.z - p.z) < 0.35 && Math.abs(r.q - p.x) < G.plateW * .47
        : (p.state === 'runout' || (p.state === 'fall' && p.lane === 'pass')) && Math.abs(r.q - p.z) < G.plateL * .47);
      r.prev = r.angle;
      r.velocity = p ? (reject ? -p.vx : p.vz) / .026 : r.velocity * Math.exp(-4.5 * dt);
      r.angle += r.velocity * dt;
    }
  }

  capture(p) {
    const f = clamp((p.z + G.plateL / 2 - G.scanZ) / G.plateL, 0, 1);
    if (!p.capture) {
      const travel = this.distance - f * G.plateL;
      const pulseSpacing = LINE_PITCH / G.pulseDivider;
      const startPulse = Math.max(0, Math.ceil(travel / pulseSpacing));
      p.capture = { id: `${this.runId}:${p.id}`, plate: p, f: 0, lines: 0, complete: false,
        triggerPulse: startPulse + (G.pulseDivider - startPulse % G.pulseDivider) % G.pulseDivider };
    }
    const cap = p.capture;
    cap.f = f;
    const exposedDistance = this.distance - Math.max(0, p.z - G.plateL / 2 - G.scanZ);
    const exposedPulses = exposedDistance / (LINE_PITCH / G.pulseDivider);
    cap.lines = Math.max(0, 1 + Math.floor((exposedPulses - cap.triggerPulse) / G.pulseDivider));
    this.scan = cap;
    if (f >= 1) {
      cap.complete = true;
      cap.speed = this.speed;
      cap.encoder = Math.floor(exposedPulses);
      this.lastSample = cap;
      this.onCapture(cap);
    }
  }

  tickLoader(dt) {
    const h = this.head;
    const clear = !this.plates.some((p) => p.state === 'belt' && Math.abs(p.z - G.pickZ) < G.plateL + .18);
    const go = (phase) => { h.phase = phase; h.t = 0; };
    // Once the picker is clear, the lift rises by one plate: every pick happens at the same height.
    const target = G.supplyY + (this.stackSize - this.inventory.length) * G.plateH;
    if (this.tableY !== target && !['lower', 'seal', 'lift'].includes(h.phase)) {
      this.tableY = approach(this.tableY, target, .02 * dt);
      this.inventory.forEach((p, i) => { p.y = p.prev.y = this.tableY + half + i * G.plateH; });
    }
    if (h.phase === 'home') {
      if (this.inventory.length && clear) { h.plate = this.inventory.at(-1); go('lower'); }
      return;
    }
    if (h.phase === 'wait') {
      // An ejection also stops the belt, so the picker can place the next plate meanwhile.
      if (this.speed < 1e-6 && clear) go('place');
      return;
    }
    // Durations keep the plate under 1 g of extra load, so the four cups hold it with margin.
    const phases = { lower: .56, seal: .12, lift: .62, traverse: 1.15, place: .55, vent: .10, raise: .48, return: 1.05 };
    // The gantry crosses faster on a faster line; vertical moves keep their own pace.
    const pace = ['traverse', 'return'].includes(h.phase) ? clamp(this.targetSpeed / .8, .6, 1.2) : 1;
    h.t = Math.min(1, h.t + dt * pace / phases[h.phase]);
    const f = ease(h.t), done = h.t === 1;
    // The crossing starts once the cups are clear of the posts and guides (60 % of the
    // vertical move); the rest of that move finishes on the way.
    const clearOff = h.t >= .6;
    if (h.tail) {
      h.tail.t = Math.min(1, h.tail.t + dt / h.tail.time);
      h.cupY = lerp(h.tail.from, G.carryY, ease(h.tail.t));
      if (h.tail.t === 1) h.tail = null;
    }
    const cross = (phase, from) => { h.tail = { from, t: h.t, time: phases[h.phase] }; go(phase); };
    const contactY = this.tableY + this.inventory.length * G.plateH;
    if (h.phase === 'lower') {
      h.cupY = lerp(G.carryY, contactY, f);
      if (done) go('seal');
    } else if (h.phase === 'seal') {
      if (done) { h.plate.state = 'gripped'; h.sealY = contactY; this.inventory.pop(); go('lift'); }
    } else if (h.phase === 'lift') {
      h.cupY = lerp(h.sealY, G.carryY, f);
      if (clearOff) cross('traverse', h.sealY);
    } else if (h.phase === 'traverse') {
      h.x = lerp(G.pickX, 0, f);
      if (done) go('wait');
    } else if (h.phase === 'place') {
      h.cupY = lerp(G.carryY, G.beltY + G.plateH, f);
      if (done) go('vent');
    } else if (h.phase === 'vent') {
      if (done) { h.plate.state = 'belt'; h.plate = null; go('raise'); }
    } else if (h.phase === 'raise') {
      h.cupY = lerp(G.beltY + G.plateH, G.carryY, f);
      if (clearOff) cross('return', G.beltY + G.plateH);
    } else if (h.phase === 'return') {
      h.x = lerp(0, G.pickX, f);
      if (done) go('home');
    }
    if (h.plate?.state === 'gripped') {
      h.plate.x = h.x;
      h.plate.y = h.cupY - half;
    }
  }

  tickPusher(dt) {
    for (const bayKey of ['bay1', 'bay2', 'bay3']) {
      const a = this.actuators[bayKey];
      a.prevStroke = a.stroke;
      if (a.phase === 'home') continue;
      const duration = a.phase === 'extend' ? 1.3 : a.phase === 'dwell' ? .08 : 1.25;
      a.t = Math.min(1, a.t + dt / duration);
      if (a.phase === 'extend') {
        const before = a.stroke;
        a.stroke = G.stroke * ease(a.t);
        const p = a.plate;
        const face = G.paddleRest + a.stroke;
        if (p && (p.state === 'pushing' || face >= p.x - G.plateW / 2)) {
          // The paddle only pushes. When it brakes harder than friction slows the plate, the plate runs ahead.
          p.state = 'pushing';
          p.z = a.z;
          p.vx = Math.max((a.stroke - before) / dt, p.vx + guideAcceleration('chute', p.x) * dt);
          p.x = Math.max(face + G.plateW / 2, p.x + p.vx * dt);
          this.onSupport(p, 'chute', p.x);
          if (a.stroke >= G.releaseStroke) { p.state = 'chute'; a.plate = null; }
        }
        if (a.t === 1) { a.phase = 'dwell'; a.t = 0; }
      } else if (a.phase === 'dwell') {
        if (a.t === 1) { a.phase = 'retract'; a.t = 0; }
      } else {
        a.stroke = G.stroke * (1 - ease(a.t));
        if (a.t === 1) { a.phase = 'home'; a.t = 0; }
      }
    }
    this.actuator = Object.values(this.actuators).find((a) => a.phase !== 'home') ?? this.actuators.bay2;
  }

  onSupport(p, kind, q) {
    const s = support(kind, q);
    p.y = s.h + half / Math.cos(s.angle);
    p.angle = s.angle;
  }

  tickGuide(p, dt) {
    const reject = p.state === 'chute';
    const q = reject ? 'x' : 'z', v = reject ? 'vx' : 'vz';
    p[v] = Math.max(.06, p[v] + guideAcceleration(p.state, p[q]) * dt);
    p[q] += p[v] * dt;
    this.onSupport(p, p.state, p[q]);
    if (p[q] >= (reject ? G.chuteLip : G.outLip)) {
      // From here the plate pivots on the last roller: s is the overhang of its centre along
      // the plate, slide its speed along the plate, spin its angular speed.
      const lip = support(p.state, reject ? G.chuteLip : G.outLip);
      p.angle = lip.angle;
      p.s = (p[q] - (reject ? G.chuteLip : G.outLip) + half * Math.sin(p.angle)) / Math.cos(p.angle);
      p.slide = p[v] / Math.cos(p.angle);
      p.spin = 0;
      p.nose = false;
      if (!reject) p.lane = 'pass';
      p.state = 'fall';
    }
  }

  tickCatch(p, dt) {
    const reject = p.lane !== 'pass';
    const extent = (reject ? G.plateW : G.plateL) / 2;
    const q = reject ? 'x' : 'z', v = reject ? 'vx' : 'vz';
    const stop = reject ? G.scrapStop : G.outputStop;
    const shelf = (reject ? G.scrapY : G.outputY) + this.output[p.lane].length * G.plateH;
    if (p.state === 'fall' && p.s < extent) {
      const lip = reject ? G.chuteLip : G.outLip;
      const lipY = support(reject ? 'chute' : 'runout', lip).h;
      const inertia = (4 * extent * extent + G.plateH ** 2) / 12; // per kilogram, about the centre
      const reach = p.s + extent, drop = shelf - lipY;
      if (!p.nose) {
        // Rigid plate turning on the roller and sliding over it.
        const c = Math.cos(p.angle), sn = Math.sin(p.angle);
        const turn = (-GRAVITY * p.s * c - 2 * p.s * p.slide * p.spin) / (inertia + p.s * p.s);
        p.slide += (-GRAVITY * (sn + ROLLING * c) + p.s * p.spin * p.spin) * dt;
        p.spin += turn * dt;
        p.angle += p.spin * dt;
        p.s += p.slide * dt;
        if ((p.s + extent) * Math.sin(p.angle) <= drop) {
          // The nose stops dead vertically; friction during that shock costs a little speed.
          const share = (inertia + p.s * p.s) / (reach * reach);
          p.slide = Math.max(0, p.slide - FRICTION * share * Math.abs(p.spin) * reach);
          p.nose = true;
        }
      } else {
        // Nose on the stack, tail on the roller: the plate slides down between the two.
        p.slide = Math.max(.06, p.slide - GRAVITY * (drop * extent / (reach * reach) + FRICTION * p.s / reach) * dt);
        p.s += p.slide * dt;
      }
      if (p.nose) p.angle = Math.asin(clamp(drop / (p.s + extent), -1, 0));
      const c = Math.cos(p.angle), sn = Math.sin(p.angle), old = p[q];
      p[q] = lip + p.s * c - half * sn;
      p.y = lipY + p.s * sn + half * c;
      p[v] = (p[q] - old) / dt;
      p.vy = p.slide * sn + p.s * p.spin * c;
      if (p.s >= extent && p.nose) { p.state = 'landing'; p.spin = 0; p[v] = p.slide * c; }
      return;
    }
    p[q] += p[v] * dt;
    if (p[q] >= stop) { p[q] = stop; p[v] = 0; }
    if (p.state === 'fall') {
      p.y += dt * (p.vy - .5 * GRAVITY * dt);
      p.vy -= GRAVITY * dt;
      p.angle += p.spin * dt;
      const base = shelf + Math.abs(Math.sin(p.angle)) * extent + half * Math.cos(p.angle);
      if (p.y <= base) { p.y = base; p.vy = p.spin = 0; p.state = 'landing'; }
    } else {
      // The nose is down: the plate turns about it under its own weight, like a falling hinged slab.
      p.spin += 1.5 * GRAVITY / (2 * extent) * Math.cos(p.angle) * dt;
      p.angle = approach(p.angle, 0, p.spin * dt);
      p[v] = approach(p[v], 0, dt * FRICTION * GRAVITY);
      p.y = shelf + Math.abs(Math.sin(p.angle)) * extent + half * Math.cos(p.angle);
      if (!p.angle && !p[v]) {
        p.state = 'settled';
        this.output[p.lane].push(p);
        if (reject) this.output.reject.push(p);
      }
    }
  }
}