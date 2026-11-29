import test from "node:test";
import assert from "node:assert/strict";
import { utterance, speak, fails } from "../api/_lib/fallback.js";

const env = { ANKAHI_API_TOKEN: "1234", SARVAM_API_KEY: "k" };
const hdr = (tok = "1234", ip = "1.1.1.1") => ({ authorization: `Bearer ${tok}`, "x-forwarded-for": ip });
const mkFetch = (payload, status = 200, calls = []) => async (url, init) => {
  calls.push({ url, init });
  return new Response(JSON.stringify(payload), { status });
};
const uttReq = (headers) => {
  const fd = new FormData();
  fd.append("audio", new Blob(["x"], { type: "audio/webm" }), "a.webm");
  fd.append("lang", "hi");
  return new Request("http://x/api/fallback/utterance", { method: "POST", body: fd, headers });
};

test("utterance returns backend-shaped JSON and sends the key only to Sarvam", async () => {
  const calls = [];
  const res = await utterance(uttReq(hdr()), env, mkFetch({ transcript: " namaste " }, 200, calls));
  assert.equal(res.status, 200);
  const j = await res.json();
  assert.equal(j.mode, "fallback");
  assert.equal(j.mock, false);
  assert.equal(j.speech, null);
  assert.deepEqual(j.candidates, ["namaste"]);
  assert.equal(j.correction.needs_confirm, true);
  assert.equal(calls[0].init.headers["api-subscription-key"], "k");
  assert.ok(!JSON.stringify(j).includes('"k"'));
});

test("speak returns a labelled stock voice", async () => {
  const req = new Request("http://x", { method: "POST", headers: hdr(), body: JSON.stringify({ text: "hi", lang: "en" }) });
  const j = await (await speak(req, env, mkFetch({ audios: ["QUJD"] }))).json();
  assert.equal(j.engine, "sarvam_stock");
  assert.equal(j.synthetic, true);
  assert.equal(j.wav_b64, "QUJD");
});

test("wrong or missing token is rejected, then rate limited", async () => {
  fails.clear();
  for (let i = 0; i < 10; i++) assert.equal((await utterance(uttReq(hdr("bad", "9.9.9.9")), env, mkFetch({}))).status, 401);
  assert.equal((await utterance(uttReq(hdr("1234", "9.9.9.9")), env, mkFetch({}))).status, 429);
  assert.equal((await utterance(uttReq({}), env, mkFetch({}))).status, 401);
});

test("refuses when the server token is not configured; upstream error gives 502", async () => {
  assert.equal((await utterance(uttReq(hdr()), { SARVAM_API_KEY: "k" }, mkFetch({}))).status, 503);
  assert.equal((await utterance(uttReq(hdr("1234", "2.2.2.2")), env, mkFetch({}, 500))).status, 502);
});
