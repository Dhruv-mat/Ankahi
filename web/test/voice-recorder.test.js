import test from "node:test";
import assert from "node:assert/strict";
import { joinTakes, PROMPTS, SAMPLE_SENTENCE, MIN_TOTAL_S, MAX_TOTAL_S } from "../src/voice-recorder.ts";

test("joinTakes inserts pauses between takes only", () => {
  const a = new Float32Array([1, 1]), b = new Float32Array([2, 2, 2]);
  const out = joinTakes([a, b], 10, 0.3);
  assert.deepEqual(Array.from(out), [1, 1, 0, 0, 0, 2, 2, 2]);
  assert.equal(joinTakes([a], 10).length, 2);
  assert.equal(joinTakes([], 10).length, 0);
});

test("prompts for hi and en, samples for every UI language, sane limits", () => {
  for (const l of ["hi", "en"]) assert.ok(PROMPTS[l].length >= 3 && PROMPTS[l].every((s) => s.trim().length > 0));
  for (const l of ["hi", "en", "ta"]) assert.ok(SAMPLE_SENTENCE[l]);
  assert.ok(MIN_TOTAL_S >= 10 && MAX_TOTAL_S <= 30 && MIN_TOTAL_S < MAX_TOTAL_S);
});
