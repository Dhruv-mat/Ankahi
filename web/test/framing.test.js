import test from "node:test";
import assert from "node:assert/strict";
import { assess, InFrameMeter, MESSAGES } from "../src/framing-core.ts";

// synthetic face: all points inside a box centred at (cx, cy) with height h; mouth around (cx, cy + 0.6h*0.5)
function face(cx, cy, h, mouthW = 0.2) {
  const w = h * 0.75;
  const lm = Array.from({ length: 478 }, () => ({ x: cx, y: cy }));
  lm[10] = { x: cx, y: cy - h / 2 }; lm[152] = { x: cx, y: cy + h / 2 };
  lm[234] = { x: cx - w / 2, y: cy }; lm[454] = { x: cx + w / 2, y: cy };
  const my = cy + h * 0.25;
  lm[61] = { x: cx - mouthW / 2, y: my }; lm[291] = { x: cx + mouthW / 2, y: my };
  lm[78] = lm[61]; lm[308] = lm[291];
  lm[0] = { x: cx, y: my - 0.01 }; lm[13] = { x: cx, y: my - 0.005 }; lm[14] = { x: cx, y: my + 0.005 }; lm[17] = { x: cx, y: my + 0.02 };
  return lm;
}

test("no face", () => assert.equal(assess(null, null).status, "no_face"));
test("good framing", () => assert.equal(assess(face(0.5, 0.5, 0.6), 0.5).status, "ok"));
test("too far / too close", () => {
  assert.equal(assess(face(0.5, 0.5, 0.2), 0.5).status, "closer");
  assert.equal(assess(face(0.5, 0.5, 0.97), 0.5).status, "back");
});
test("off centre", () => {
  assert.equal(assess(face(0.2, 0.5, 0.5), 0.5).status, "centre");
  assert.equal(assess(face(0.5, 0.8, 0.4), 0.5).status, "centre");
});
test("dark beats other advice", () => assert.equal(assess(face(0.5, 0.5, 0.6), 0.05).status, "dark"));
test("mouth outside the frame", () => {
  const a = assess(face(0.5, 0.5, 0.5, 0.99), 0.5); // mouth wider than the frame allows
  assert.equal(a.mouthInside, false);
  assert.equal(a.status, "mouth");
});
test("messages exist for every status", () => {
  for (const s of ["no_face", "dark", "closer", "back", "centre", "mouth", "ok"]) assert.ok(MESSAGES[s]);
  assert.equal(MESSAGES.ok, "Lips clearly visible ✓");
});
test("in-frame meter", () => {
  const m = new InFrameMeter();
  assert.equal(m.ratio, null);
  m.push(assess(face(0.5, 0.5, 0.6), 0.5));
  m.push(assess(null, null));
  m.push(assess(face(0.5, 0.5, 0.6), 0.5));
  m.push(assess(face(0.5, 0.5, 0.5, 0.99), 0.5));
  assert.equal(m.ratio, 0.5);
  m.reset();
  assert.equal(m.ratio, null);
});
