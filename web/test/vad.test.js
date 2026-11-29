import test from "node:test";
import assert from "node:assert/strict";
import { VadCore, mouthRatio, activity, HANGOVER_MS } from "../src/vad-core.ts";

// synthetic face: mouth width 1.0 (landmarks 78/308), inner-lip gap (13/14) = ratio
function face(ratio) {
  const lm = Array.from({ length: 478 }, () => ({ x: 0, y: 0 }));
  lm[78] = { x: 0, y: 0.5 }; lm[308] = { x: 1, y: 0.5 };
  lm[13] = { x: 0.5, y: 0.5 }; lm[14] = { x: 0.5, y: 0.5 + ratio };
  return lm;
}
function run(core, t0, ms, f, out = []) {
  for (let t = t0; t < t0 + ms; t += 33) out.push({ t, state: core.push(t, f(t - t0)) });
  return out;
}

test("mouthRatio", () => assert.ok(Math.abs(mouthRatio(face(0.2)) - 0.2) < 1e-9));

test("closed -> speaking -> closed, with hangover", () => {
  const c = new VadCore();
  run(c, 0, 2200, () => face(0.01));
  assert.equal(c.calibrated, true);
  assert.equal(c.state, "silent");
  const talk = run(c, 2200, 1500, (t) => face(0.03 + 0.2 * Math.abs(Math.sin(t / 90))));
  assert.equal(talk.at(-1).state, "speaking");
  const after = run(c, 3700, 1000, () => face(0.01));
  const firstSilent = after.find((x) => x.state === "silent");
  assert.ok(firstSilent && firstSilent.t - 3700 >= HANGOVER_MS - 40, "hangover respected");
  assert.equal(after.at(-1).state, "silent");
});

test("whisper-like small motion counts via motion energy", () => {
  const c = new VadCore();
  run(c, 0, 2200, () => face(0.01));
  const r = run(c, 2200, 1200, (t) => face(0.03 + 0.03 * Math.sin(t / 60)));
  assert.equal(r.at(-1).state, "speaking");
});

test("still closed mouth stays silent", () => {
  const c = new VadCore();
  run(c, 0, 2200, () => face(0.01));
  assert.equal(run(c, 2200, 1000, () => face(0.012)).at(-1).state, "silent");
});

test("no face is not speaking and recovers", () => {
  const c = new VadCore();
  run(c, 0, 2200, () => face(0.01));
  run(c, 2200, 600, (t) => face(0.03 + 0.2 * Math.abs(Math.sin(t / 90))));
  const r = run(c, 2800, 500, () => null);
  assert.ok(r.every((x) => x.state === "no_face"));
  assert.equal(run(c, 3300, 500, () => face(0.01)).at(-1).state, "silent");
});

test("activity coverage and span", () => {
  const fr = [];
  for (let t = 0; t < 3000; t += 33) fr.push({ t, active: t >= 1000 && t < 1500 });
  const a = activity(fr);
  assert.ok(a.covered > 450 && a.covered < 560);
  assert.ok(a.start >= 1000 && a.end <= 1560);
  assert.equal(activity([{ t: 0, active: false }]).covered, 0);
});
