import test from "node:test";
import assert from "node:assert/strict";
import { joinTakes, PROMPTS, SAMPLE_SENTENCE, MIN_TOTAL_S, MAX_TOTAL_S, trimSilence, selectTakes, resample } from "../src/voice-recorder.ts";

test("joinTakes inserts pauses between takes only", () => {
  const a = new Float32Array([1, 1]), b = new Float32Array([2, 2, 2]);
  assert.deepEqual(Array.from(joinTakes([a, b], 10, 0.3)), [1, 1, 0, 0, 0, 2, 2, 2]);
  assert.equal(joinTakes([a], 10).length, 2);
  assert.equal(joinTakes([], 10).length, 0);
});

test("prompts, samples and limits fit the backend (6-30 s after trimming)", () => {
  for (const l of ["hi", "en"]) assert.ok(PROMPTS[l].length >= 3 && PROMPTS[l].every((s) => s.trim().length > 0));
  for (const l of ["hi", "en", "ta"]) assert.ok(SAMPLE_SENTENCE[l]);
  assert.ok(MIN_TOTAL_S >= 6 && MAX_TOTAL_S <= 30 && MIN_TOTAL_S < MAX_TOTAL_S);
});

test("trimSilence removes leading/trailing silence and keeps a short pad", () => {
  const sr = 1000;
  const x = new Float32Array(3000);            // 1 s silence, 1 s tone, 1 s silence
  for (let i = 1000; i < 2000; i++) x[i] = 0.5 * Math.sin(i / 3);
  const y = trimSilence(x, sr, 0.1);
  assert.ok(y.length >= 1000 && y.length <= 1260, `got ${y.length}`);
  assert.equal(trimSilence(new Float32Array(3000), sr).length, 0);  // all silence -> empty
});

test("selectTakes uses whole sentences in order within the limit and skips missing takes", () => {
  assert.deepEqual(selectTakes([9, 9, 9, 9], 28, 0.3).idx, [0, 1, 2]);
  assert.deepEqual(selectTakes([5, null, 6], 28, 0.3), { idx: [0, 2], total: 11.3 });
  assert.deepEqual(selectTakes([31, 5], 28, 0.3).idx, [1]);
});

test("resample changes length by the rate ratio", () => {
  assert.equal(resample(new Float32Array(48000), 48000, 24000).length, 24000);
  const x = new Float32Array([1, 2, 3]);
  assert.equal(resample(x, 24000, 24000), x);
});
