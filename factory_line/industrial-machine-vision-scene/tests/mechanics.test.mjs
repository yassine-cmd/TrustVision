import assert from 'node:assert/strict';
import test from 'node:test';
import { Machine, STEP, G, BAYS, outRollerZ, rejectRollerX, BELT_PERIMETER, beltPose, shaftAngles, carrierLength,
  carrierPose, scissorPose, slideHeight, LIFT, STAGE, X_CHAIN, Y_CHAIN, zCarrierPosition, support, LINE_PITCH } from '../src/scene/mechanics.js';
import { REAL_DATASET_TEXTURES, TEST_DATASET_PLATES } from '../src/scene/dataset_samples.js';
import { ModelBridge, TAU_GATE, storedResult, validateResult } from '../src/bridge.js';

// Plate 2 waits for its test; every other plate passes so it never blocks the belt.
function lineHoldingPlate2() {
  const m = new Machine((cap) => { if (cap.plate.id !== 2) m.resolve(cap.id, { disposition: 'pass' }); });
  for (let i = 0; i < 1200; i++) m.step();
  return [m, m.plates.find((p) => p.id === 2)];
}
const reject = (captureId, predictedClass) => ({ captureId, predictedClass, disposition: 'reject' });

function close(a, b, e = 1e-7) { assert.ok(Math.abs(a - b) < e, `${a} differs from ${b}`); }

test('continuous web wraps tangent to both drums; over-belt encoder counter-rotates', () => {
  const span = 2 * G.head, arc = Math.PI * G.drumR;
  for (const s of [0, span, span + arc, 2 * span + arc, BELT_PERIMETER]) {
    const a = beltPose(s - 1e-7), b = beltPose(s + 1e-7);
    close(Math.hypot(a.y - b.y, a.z - b.z), 2e-7, 1e-7);
    close(Math.hypot(a.ny - b.ny, a.nz - b.nz), 0, .00001);
  }
  assert.ok(beltPose(.9).z > beltPose(.8).z);
  assert.ok(beltPose(span + arc + .9).z < beltPose(span + arc + .8).z);
  const a = shaftAngles(.82);
  close(a.drum * G.drumR, .82);
  close(a.returnIdler * .027, -.82);
  close(a.encoder * G.encoderR, -.82);
});

test('each carrier keeps both anchors, its radius, and fixed length at all positions', () => {
  for (const [chain, home, end] of [[X_CHAIN, G.pickX, 0], [Y_CHAIN, 0, zCarrierPosition(G.supplyY + G.plateH)]]) {
    const n = 600, length = carrierLength(chain);
    for (let j = 0; j <= 16; j++) {
      const move = home + (end - home) * j / 16;
      const fixed = carrierPose(chain, move, 0), last = carrierPose(chain, move, length);
      close(fixed.x, chain.fixed);
      close(last.x, move);
      close(last.y - fixed.y, 2 * chain.radius);
      let len = 0, prev = fixed;
      for (let i = 1; i <= n; i++) {
        const here = carrierPose(chain, move, length * i / n);
        len += Math.hypot(here.x - prev.x, here.y - prev.y);
        prev = here;
      }
      close(len, length, .0002);
    }
  }
});

test('optics datum keeps the bars aimed at the sheet and encoder pitch independent of speed', () => {
  const barY = G.beltY + G.plateH + G.lightZ * Math.tan(G.lightAngle);
  close(barY - G.lightZ * Math.tan(G.lightAngle), G.beltY + G.plateH);
  assert.ok(G.eyeY > G.beltY && G.eyeY < G.beltY + G.plateH);
  const counts = [];
  for (const speed of [.25, .8, 1.2]) {
    const line = new Machine();
    line.targetSpeed = speed;
    for (let i = 0; i < 1500 && !line.lastSample; i++) line.step();
    assert.equal(line.lastSample.plate.id, 2);
    close(line.lastSample.lines, G.plateL / LINE_PITCH, 1);
    counts.push(line.lastSample.lines);
  }
  close(Math.max(...counts), Math.min(...counts), 2);
});

test('a pending decision stops at the index; a review requires explicit routing', () => {
  const [m, held] = lineHoldingPlate2();
  assert.equal(m.speed, 0);
  close(held.z, BAYS.bay1.z);
  assert.equal(m.actuator.phase, 'home');
  assert.equal(m.resolve('wrong:2', { disposition: 'pass' }), false);
  assert.equal(m.resolve(held.capture.id, { disposition: 'review' }), true);
  for (let i = 0; i < 600; i++) m.step();
  close(held.z, BAYS.bay3.z);
  assert.equal(m.review, held);
  assert.equal(m.routeToReject(), true);
  for (let i = 0; i < 550; i++) m.step();
  assert.equal(held.state, 'settled');
  assert.equal(held.lane, 'scrap');
});

test('when S2 and CLIP disagree, the plate waits at the first bay and the operator can follow either', () => {
  const answer = { disposition: 'review', predictedClass: 'In', secondOpinion: { predictedClass: 'PS', confidence: .99 } };
  for (const [choose, lane] of [['routeToReject', 'scrap'], ['followClip', 'tooling']]) {
    const [m, held] = lineHoldingPlate2();
    assert.equal(m.resolve(held.capture.id, answer), true);
    for (let i = 0; i < 600; i++) m.step();
    close(held.z, BAYS.bay2.z);
    assert.equal(m[choose](), true);
    for (let i = 0; i < 800; i++) m.step();
    assert.deepEqual([held.state, held.lane], ['settled', lane]);
  }
});

test('a reviewed plate routed to pass resets lane, bypasses ejector, and rolls down outfeed to pass stack', () => {
  const [m, held] = lineHoldingPlate2();
  assert.equal(m.speed, 0);
  assert.equal(m.resolve(held.capture.id, { disposition: 'review' }), true);
  for (let i = 0; i < 600; i++) m.step();
  close(held.z, BAYS.bay3.z);
  assert.equal(m.review, held);
  assert.equal(m.routeToPass(), true);
  assert.equal(held.route, 'pass');
  assert.equal(held.lane, 'pass');
  assert.equal(held.targetBay, null);
  assert.equal(held.divertZ, null);
  for (let i = 0; i < 800; i++) m.step();
  assert.equal(held.state, 'settled');
  assert.equal(held.lane, 'pass');
  assert.equal(held.x, 0);
});

test('one fixed axis pose drives pickup and one cylinder pose drives contact throughout the batch', () => {
  for (const speed of [.25, .8, 1.2]) {
    const m = new Machine((cap) => m.resolve(cap.id, cap.plate.code === 'OK' ? { captureId: cap.id, disposition: 'pass' } : reject(cap.id, cap.plate.code)));
    m.targetSpeed = speed;
    let gripped = 0, pushed = 0, fell = 0;
    for (let ii = 0; ii < 29000 && m.moving; ii++) {
      m.step(STEP);
      for (const p of m.plates) {
        if (p.state === 'gripped') {
          close(p.x, m.head.x); close(p.y + G.plateH / 2, m.head.cupY); gripped++;
        }
        if (p.state === 'pushing') {
          const act = m.actuators[p.targetBay];
          const ahead = p.x - G.plateW / 2 - G.paddleRest - act.stroke;
          assert.ok(ahead > -1e-9 && ahead < .05, 'the paddle pushes the plate and never enters it');
          close(p.z, p.divertZ ?? G.rejectZ); close(m.speed, 0); pushed++;
        }
        if (p.state === 'chute') {
          assert.ok(p.x - G.plateW / 2 >= G.paddleRest + m.actuators[p.targetBay].stroke - .00001);
          close(p.angle, support('chute', p.x).angle);
        }
        if (p.state === 'fall') fell++;
        if (!['stock', 'settled'].includes(p.state)) {
          assert.ok(Math.hypot(p.x - p.prev.x, p.y - p.prev.y, p.z - p.prev.z) < .031, 'pose jumped between fixed steps');
        }
      }
    }
    assert.ok(gripped && pushed && fell);
    assert.equal(m.log.length, m.plates.length - 1);
    assert.equal(m.output.pass.length + m.output.reject.length, m.plates.length);
    assert.equal(m.inventory.length, 0);
    assert.equal(m.moving, false);
    for (const [name, y] of [['pass', G.outputY], ['rework', G.scrapY], ['tooling', G.scrapY], ['scrap', G.scrapY]]) {
      assert.ok(m.output[name].length > 0);
      m.output[name].forEach((p, i) => close(p.y, y + (i + .5) * G.plateH));
    }
  }
});

test('the bay follows the predicted class, never the true label', () => {
  for (const [truth, predicted, lane] of [['Sc', 'Cr', 'scrap'], ['Cr', 'Sc', 'rework'], ['PS', 'In', 'scrap'], ['Pa', 'RS', 'tooling']]) {
    const [m, p] = lineHoldingPlate2();
    p.code = truth;
    assert.equal(p.targetBay, null, 'no bay before a decision');
    assert.equal(m.resolve(p.capture.id, reject(p.capture.id, predicted)), true);
    for (let i = 0; i < 1500 && p.state !== 'settled'; i++) m.step();
    assert.equal(p.state, 'settled');
    assert.equal(p.lane, lane);
  }
});

test('a queued plate changes its image together with its class', () => {
  const m = new Machine();
  assert.equal(m.queue('Cr'), true);
  const p = m.plates.find((item) => item.manual);
  assert.equal(p.code, 'Cr');
  assert.equal(p.datasetSample.gt_code, 'Cr');
  assert.equal(m.queue('unknown'), false);
});

test('a plate leaving a chute obeys gravity: no gained energy, no hard landing', () => {
  const m = new Machine((cap) => m.resolve(cap.id, cap.plate.code === 'OK' ? { disposition: 'pass' } : reject(cap.id, cap.plate.code)));
  const seen = new Map();
  while (m.moving && m.time < 400) {
    m.step(STEP);
    for (const p of m.plates) {
      if (!['fall', 'landing', 'settled'].includes(p.state)) continue;
      const speed = Math.hypot(p.x - p.prev.x, p.y - p.prev.y, p.z - p.prev.z) / STEP;
      const energy = 9.81 * p.y + (p.state === 'settled' ? 0 : speed ** 2 / 2);
      const last = seen.get(p.id);
      if (last) assert.ok(energy < last.energy + .06, `plate ${p.id} gained energy while ${p.state}`);
      seen.set(p.id, { energy: Math.min(energy, last?.energy ?? Infinity), tilt: Math.min(p.angle, last?.tilt ?? 0) });
    }
  }
  assert.equal(seen.size, m.plates.length);
  for (const { tilt } of seen.values()) assert.ok(tilt < -.20 && tilt > -.40, `tilt ${tilt}`);
});

test('the telescopic stages stay on their rails over the whole stroke', () => {
  const inside = (y, [low, high]) => y - .028 >= low && y + .028 <= high;
  const pick = G.supplyY + new Machine().stackSize * G.plateH;
  for (let cup = pick; cup <= G.carryY + 1e-9; cup += .005) {
    const slide = slideHeight(cup);
    for (const y of STAGE.liftBlocks) assert.ok(inside(slide + y, STAGE.mastRail), `slide block at cup ${cup}`);
    for (const y of STAGE.headBlocks) assert.ok(inside(cup + y - slide, STAGE.headRail), `head block at cup ${cup}`);
  }
});

test('a faster line finishes the batch sooner', () => {
  const run = (speed) => {
    const m = new Machine((cap) => m.resolve(cap.id, cap.plate.code === 'OK' ? { disposition: 'pass' } : reject(cap.id, cap.plate.code)));
    m.targetSpeed = speed;
    while (m.moving && m.time < 400) m.step(STEP);
    assert.equal(m.moving, false);
    return m.time;
  };
  // Small gain above .8 m/s: stops, picks and ejections take most of the cycle.
  assert.ok(run(1.2) < run(.8) * .98);
  assert.ok(run(.25) > run(.8));
});

test('stored plates obey the gate and the reference plate carries no prediction', () => {
  for (const s of [...TEST_DATASET_PLATES, ...Object.values(REAL_DATASET_TEXTURES).flat()]) {
    if (s.gt_code === 'OK') {
      assert.deepEqual([s.pred_code, s.confidence, s.heatmap, s.disposition], [null, null, null, 'pass']);
    } else {
      assert.equal(s.disposition, s.is_ood || s.confidence < TAU_GATE ? 'review' : 'reject');
    }
  }
  assert.ok(TEST_DATASET_PLATES.some((s) => s.pred_code && s.pred_code !== s.gt_code), 'one real model error is shown');
});

test('the bridge sends only the image, and says where each result comes from', async (t) => {
  const sample = TEST_DATASET_PLATES[1], payload = { captureId: '1:2', imageDataUrl: sample.data_uri };
  const answer = { captureId: '1:2', predictedClass: 'In', confidence: .4, disposition: 'review', latencyMs: 7 };
  let reply = () => Response.json(answer), sent = null;
  t.mock.method(globalThis, 'fetch', async (url, init) => { sent = JSON.parse(init.body); return reply(); });
  const bridge = new ModelBridge('http://line.test/predict');

  const live = await bridge.inspect(payload, sample);
  assert.deepEqual(Object.keys(sent).sort(), ['captureId', 'imageDataUrl']);
  assert.deepEqual([live.source, live.predictedClass, live.latency, bridge.status], ['http', 'In', 7, 'live']);

  const opinion = { predictedClass: 'PS', confidence: .9 };
  assert.deepEqual(validateResult({ ...answer, secondOpinion: opinion }, '1:2').secondOpinion, opinion);
  assert.equal(validateResult({ ...answer, secondOpinion: { predictedClass: 'OK', confidence: 2 } }, '1:2').secondOpinion, null);

  for (const missing of [() => new Response('', { status: 404 }), () => new Response('', { status: 501 }), () => { throw new TypeError('offline'); }]) {
    reply = missing;
    const stored = await bridge.inspect(payload, sample);
    assert.deepEqual([stored.source, stored.predictedClass, stored.latency, bridge.status], ['stored', sample.pred_code, null, 'stored']);
  }

  for (const broken of [() => new Response('', { status: 500 }), () => Response.json({ ...answer, captureId: 'other' }),
    () => Response.json({ ...answer, disposition: 'pass' })]) {
    reply = broken;
    const failed = await bridge.inspect(payload, sample);
    assert.deepEqual([failed.source, failed.disposition, bridge.status], ['error', 'review', 'error']);
  }

  sent = null;
  const ref = await bridge.inspect(payload, TEST_DATASET_PLATES[0]);
  assert.deepEqual([ref.source, ref.disposition, ref.confidence, sent], ['reference', 'pass', null, null]);
  assert.equal((await new ModelBridge().inspect(payload, sample)).source, 'stored');
  assert.equal(storedResult(sample, 'x').captureId, 'x');
  assert.throws(() => validateResult({ captureId: '1:2', disposition: 'reject', predictedClass: 'OK' }, '1:2'));
});

test('the first rollers clear the head drum, the belt edge and the side rail', () => {
  const r = .026, y = G.beltY - r;
  assert.ok(Math.hypot(outRollerZ[0] - G.head, y - (G.beltY - G.drumR)) > G.drumR + r, 'runout roller against the drum');
  assert.ok(rejectRollerX[0] - r > .466 + .046, 'chute roller against the side rail');
  close(rejectRollerX.at(-1), G.chuteLip); close(outRollerZ.at(-1), G.outLip); // plates tip over a real roller
  for (const list of [rejectRollerX, outRollerZ]) {
    for (let i = 1; i < list.length; i++) {
      assert.ok(list[i] - list[i - 1] > 2 * r, 'rollers do not touch each other');
      assert.ok(list[i] - list[i - 1] < G.plateW / 3, 'a plate always rests on several rollers');
    }
  }
});

test('the scissor lift is a real linkage and keeps every pick at the same height', () => {
  const picks = new Set(), m = new Machine((cap) => m.resolve(cap.id, { disposition: 'pass' }));
  const top = G.supplyY + m.stackSize * G.plateH;
  while (m.moving && m.time < 400) {
    m.step();
    if (m.head.phase === 'seal') picks.add(m.head.cupY.toFixed(6));
    m.inventory.forEach((p, i) => close(p.y, m.tableY + (i + .5) * G.plateH));
  }
  assert.deepEqual([...picks], [top.toFixed(6)]);
  close(m.tableY, top);
  for (let y = G.supplyY; y <= top + 1e-9; y += G.plateH) {
    const p = scissorPose(y);
    close(Math.hypot(p.run, p.rise), LIFT.arm);
    close(Math.hypot(p.hinge.x - LIFT.pivotX, p.hinge.y - LIFT.baseY), LIFT.arm / 2);
    assert.ok(p.ram > LIFT.barrel + .036, 'the rod eye stays out of the barrel');
    assert.ok(p.ram - LIFT.rod < LIFT.barrel - .08, 'the rod stays guided in the barrel');
  }
  assert.ok(scissorPose(top).ram - scissorPose(G.supplyY).ram > .05, 'the ram drives the lift');
});

test('cups, axes and cylinders stay within realistic loads and speeds', () => {
  const mass = 7850 * G.plateW * G.plateL * G.plateH, hold = 4 * Math.PI * G.cupR ** 2 * 60e3; // 60 kPa vacuum
  for (const speed of [.8, 1.2]) {
    const m = new Machine((cap) => m.resolve(cap.id, reject(cap.id, 'Sc')));
    m.targetSpeed = speed;
    let last = null, before = null, safety = Infinity, stroke = 0;
    while (m.moving && m.time < 60) {
      m.step();
      const now = m.head.plate?.state === 'gripped' ? { x: m.head.x, y: m.head.cupY } : null;
      if (now && last && before) {
        const ax = (now.x - 2 * last.x + before.x) / STEP ** 2, ay = (now.y - 2 * last.y + before.y) / STEP ** 2;
        const pull = mass * (9.81 + ay), shear = mass * Math.abs(ax);
        safety = Math.min(safety, hold / (pull + shear / .5)); // friction .5 between cup and steel
      }
      before = last; last = now;
      for (const a of Object.values(m.actuators)) stroke = Math.max(stroke, Math.abs(a.stroke - a.prevStroke) / STEP);
    }
    assert.ok(safety > 1.5, `cups hold with a safety factor of ${safety.toFixed(2)}`);
    assert.ok(stroke > 1 && stroke < 1.5, `ejector peaks at ${stroke.toFixed(2)} m/s`);
  }
});
