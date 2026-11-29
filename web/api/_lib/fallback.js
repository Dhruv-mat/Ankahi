// Cloud fallback logic (Vercel Node 20 functions, no dependencies). Mirrors ankahi/fallback/sarvam.py.
// The Sarvam key comes from the SARVAM_API_KEY env var only; it is never sent to the browser.
import { timingSafeEqual } from "node:crypto";

const BASE = "https://api.sarvam.ai";
const LANG = { hi: "hi-IN", en: "en-IN", ta: "ta-IN" };
const STT_MODEL = "saaras:v4";
const TTS_MODEL = "bulbul:v3";
const TTS_SPEAKER = "priya";
const TTS_SR = 22050;
const MAX_FAILS = 10;
const WINDOW_MS = 10 * 60 * 1000;

// Per-instance failure counter. Serverless instances do not share memory, so this is best effort only.
export const fails = new Map();

const json = (obj, status = 200) =>
  new Response(JSON.stringify(obj), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });

const ip = (req) => (req.headers.get("x-forwarded-for") || "unknown").split(",")[0].trim();

function safeEq(a, b) {
  const x = Buffer.from(a), y = Buffer.from(b);
  return x.length === y.length && timingSafeEqual(x, y);
}

/** Returns a Response when the request must be refused, else null. */
export function authorize(req, env = process.env, now = Date.now()) {
  const token = env.ANKAHI_API_TOKEN || "";
  if (!token) return json({ detail: "ANKAHI_API_TOKEN is not configured on the server" }, 503);
  const who = ip(req);
  const f = fails.get(who);
  if (f && now - f.first < WINDOW_MS && f.n >= MAX_FAILS) return json({ detail: "too many failed attempts, try later" }, 429);
  const m = /^Bearer (.+)$/.exec(req.headers.get("authorization") || "");
  if (!m || !safeEq(m[1], token)) {
    const cur = f && now - f.first < WINDOW_MS ? f : { n: 0, first: now };
    cur.n += 1;
    fails.set(who, cur);
    return json({ detail: "missing or invalid API token" }, 401);
  }
  fails.delete(who);
  return null;
}

const t = (stage, ms) => ({ stage, ms: Math.round(ms * 10) / 10 });

export async function utterance(req, env = process.env, fetchFn = fetch) {
  const denied = authorize(req, env);
  if (denied) return denied;
  if (!env.SARVAM_API_KEY) return json({ detail: "SARVAM_API_KEY is not configured" }, 503);
  let form;
  try { form = await req.formData(); } catch { return json({ detail: "multipart form expected" }, 400); }
  const audio = form.get("audio");
  const lang = String(form.get("lang") || "");
  if (!LANG[lang]) return json({ detail: "lang must be hi, en or ta" }, 400);
  if (!audio || typeof audio === "string") return json({ detail: "audio file is required" }, 400);

  const t0 = performance.now();
  const fd = new FormData();
  fd.append("file", audio, audio.name || "audio.webm");
  fd.append("model", STT_MODEL);
  fd.append("language_code", LANG[lang]);
  fd.append("mode", "transcribe");
  let transcript;
  try {
    const r = await fetchFn(`${BASE}/speech-to-text`, { method: "POST", headers: { "api-subscription-key": env.SARVAM_API_KEY }, body: fd });
    if (!r.ok) return json({ detail: `fallback speech service failed: HTTP ${r.status}` }, 502);
    transcript = String((await r.json()).transcript ?? "").trim();
  } catch (e) {
    return json({ detail: `fallback speech service failed: ${e.name}` }, 502);
  }
  const ms = performance.now() - t0;
  if (!transcript) return json({ detail: "no speech recognised" }, 400);

  // Sarvam STT returns a single hypothesis, so there is nothing to choose between: the transcript is the
  // only candidate and the user always confirms it (no LLM call, which also saves latency).
  const timing = t("asr", ms);
  return json({
    asr: { lang, hypotheses: [{ text: transcript, score: 0, rank: 0 }], model_id: STT_MODEL, adapter_id: null, timing },
    correction: { sentence: transcript, confidence: 0, mode: "fallback_top1", source_rank: 0, needs_confirm: true, backend: "none", timing: t("correct", 0) },
    candidates: [transcript],
    speech: null,
    timings: [timing],
    mode: "fallback",
    mock: false,
    mocked: { stt: false, correct: false, tts: false },
    speech_status: "needs_confirm",
    voice_id: null,
  });
}

export async function speak(req, env = process.env, fetchFn = fetch) {
  const denied = authorize(req, env);
  if (denied) return denied;
  if (!env.SARVAM_API_KEY) return json({ detail: "SARVAM_API_KEY is not configured" }, 503);
  let body;
  try { body = await req.json(); } catch { return json({ detail: "JSON body expected" }, 400); }
  const text = String(body?.text ?? "").trim();
  if (!text) return json({ detail: "text is required" }, 400);
  if (!LANG[body?.lang]) return json({ detail: "lang must be hi, en or ta" }, 400);
  const t0 = performance.now();
  let wav;
  try {
    const r = await fetchFn(`${BASE}/text-to-speech`, {
      method: "POST",
      headers: { "api-subscription-key": env.SARVAM_API_KEY, "content-type": "application/json" },
      body: JSON.stringify({ text: text.slice(0, 2500), language_code: LANG[body.lang], speaker: TTS_SPEAKER, model: TTS_MODEL, speech_sample_rate: TTS_SR }),
    });
    if (!r.ok) return json({ detail: `fallback speech service failed: HTTP ${r.status}` }, 502);
    wav = (await r.json()).audios?.[0];
  } catch (e) {
    return json({ detail: `fallback speech service failed: ${e.name}` }, 502);
  }
  if (!wav) return json({ detail: "unexpected Sarvam TTS response" }, 502);
  const timing = t("tts", performance.now() - t0);
  return json({ wav_b64: wav, sample_rate: TTS_SR, engine: "sarvam_stock", voice_id: null, synthetic: true, timing, mock: false, mode: "fallback", timings: [timing] });
}

export function health() {
  return json({ status: "ok", mode: "fallback", models_loaded: {}, mock: false, mocked: {}, tts_available: true, warmup: "n/a" });
}
