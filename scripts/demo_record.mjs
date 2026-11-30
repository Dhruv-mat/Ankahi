// Item 4 (30 Nov overnight): screen-record demo-replay scenarios in the real app at 1080p.
//
//   node scripts/demo_record.mjs <scenarios.json>     (needs `npm i --no-save playwright` in the repo root)
//
// Browser: the system Microsoft Edge via Playwright (channel "msedge"; Playwright's own Chromium download stalled
// twice on this machine). Video: Chrome DevTools screencast frames (JPEG, timestamped) encoded with the system ffmpeg;
// audio track = the replayed input clip at the moment the mic is pressed + the spoken reply when /speak returns.
// Each scenario replays a real recording through the fake microphone (--use-file-for-fake-audio-capture, no loop), so
// the app runs its normal path: hold-to-talk -> upload -> ASR n-best -> correction -> top-3 -> speak.
// Scenario JSON: [{ name, wav, lang, seconds, viewport?, runs: [{ user, label, speakLabel? }], voice: {id,label}|null, speak }]
// The PIN comes from ANKAHI_API_TOKEN (environment) into localStorage only; it is never printed or recorded in logs.
// Output: media/demo_raw/<name>/<name>.mp4 + per-run screenshots + responses.json (gitignored, not committed).
import { chromium } from "playwright";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

const BASE = process.env.DEMO_URL || "http://127.0.0.1:8001/";
const OUT = path.resolve("media/demo_raw");
const scenarios = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function caption(page, text) {
  await page.evaluate((t) => {
    let el = document.getElementById("demo-caption");
    if (!el) {
      el = document.createElement("div");
      el.id = "demo-caption";
      el.style.cssText = "position:fixed;left:50%;top:14px;transform:translateX(-50%);z-index:99999;padding:10px 22px;" +
        "border-radius:999px;background:rgba(43,31,25,.88);color:#FAF7F2;font:600 22px/1.3 system-ui,sans-serif;" +
        "box-shadow:0 6px 24px rgba(0,0,0,.25);pointer-events:none;max-width:90vw;text-align:center";
      document.body.append(el);
    }
    el.textContent = t;
    el.style.display = t ? "" : "none";
  }, text);
}

function encode(dir, name, frames, audio, endT) {
  const fdir = path.join(dir, "frames");
  const list = frames.map((f, i) => {
    const next = i + 1 < frames.length ? frames[i + 1].t : endT;
    return `file '${f.file.replace(/\\/g, "/")}'\nduration ${Math.max(0.001, next - f.t).toFixed(3)}`;
  });
  list.push(`file '${frames[frames.length - 1].file.replace(/\\/g, "/")}'`);
  fs.writeFileSync(path.join(fdir, "list.txt"), list.join("\n"));
  const args = ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", path.join(fdir, "list.txt")];
  audio.forEach((a) => args.push("-i", a.wav));
  const vf = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0x2B1F19,fps=30,format=yuv420p";
  if (audio.length) {
    const parts = audio.map((a, i) => `[${i + 1}:a]aresample=48000,adelay=${Math.round(a.t * 1000)}|${Math.round(a.t * 1000)}[a${i}]`);
    const mix = audio.map((_, i) => `[a${i}]`).join("") + `amix=inputs=${audio.length}:normalize=0[aout]`;
    args.push("-filter_complex", `[0:v]${vf}[vout];${parts.join(";")};${mix}`, "-map", "[vout]", "-map", "[aout]", "-c:a", "aac", "-b:a", "160k");
  } else {
    args.push("-vf", vf);
  }
  args.push("-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-t", endT.toFixed(2), path.join(dir, `${name}.mp4`));
  execFileSync("ffmpeg", args, { stdio: "inherit" });
}

for (const sc of scenarios) {
  const dir = path.join(OUT, sc.name);
  const fdir = path.join(dir, "frames");
  fs.rmSync(fdir, { recursive: true, force: true });
  fs.mkdirSync(fdir, { recursive: true });
  const vp = sc.viewport || { width: 1920, height: 1080 };
  const browser = await chromium.launch({ channel: "msedge",
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
      `--use-file-for-fake-audio-capture=${path.resolve(sc.wav)}%noloop`, "--autoplay-policy=no-user-gesture-required"] });
  const ctx = await browser.newContext({ viewport: vp, deviceScaleFactor: 1, permissions: ["microphone", "camera"] });
  await ctx.addInitScript(([tok, voice, users]) => {
    localStorage.setItem("ankahi.token", tok);
    localStorage.setItem("ankahi.lipcheck", "off");
    localStorage.setItem("ankahi.dev", "1");
    for (const u of users) {
      if (voice) {
        localStorage.setItem(`ankahi.voice.${u}`, voice.id); localStorage.setItem(`ankahi.voicelabel.${u}`, voice.label);
        // a public test voice is NOT the speaker's own: mark it third-party so the UI says "Speaking as: <label>"
        localStorage.setItem(`ankahi.consent.${u}`, JSON.stringify({ speaker_is_user: !!voice.own, voice_owner_name: voice.label }));
      } else { localStorage.removeItem(`ankahi.voice.${u}`); localStorage.removeItem(`ankahi.voicelabel.${u}`); localStorage.removeItem(`ankahi.consent.${u}`); }
    }
  }, [process.env.ANKAHI_API_TOKEN || "", sc.voice, sc.runs.map((r) => r.user)]);
  const page = await ctx.newPage();
  const log = [];
  const audio = [];
  let t0 = 0;
  const now = () => (Date.now() - t0) / 1000;
  page.on("response", async (r) => {
    try {
      if (r.url().includes("/api/v1/utterance")) log.push(await r.json());
      if (r.url().includes("/api/v1/speak") && r.ok()) {
        const j = await r.json();
        if (j.wav_b64) {
          const f = path.join(dir, `speak_${audio.length}.wav`);
          fs.writeFileSync(f, Buffer.from(j.wav_b64, "base64"));
          audio.push({ t: now() + 0.3, wav: f });
        }
      }
    } catch { /* ignore */ }
  });
  await page.goto(BASE, { waitUntil: "networkidle" });
  await page.click(`#lang-seg button[data-lang="${sc.lang}"]`);
  const cdp = await ctx.newCDPSession(page);
  const frames = [];
  let n = 0;
  cdp.on("Page.screencastFrame", async (f) => {
    const file = path.join(fdir, `f${String(n++).padStart(5, "0")}.jpg`);
    fs.writeFileSync(file, Buffer.from(f.data, "base64"));
    frames.push({ t: now(), file });
    await cdp.send("Page.screencastFrameAck", { sessionId: f.sessionId }).catch(() => {});
  });
  t0 = Date.now();
  await cdp.send("Page.startScreencast", { format: "jpeg", quality: 85, maxWidth: vp.width, maxHeight: vp.height, everyNthFrame: 1 });
  for (const run of sc.runs) {
    await page.evaluate(([u, v]) => {
      const i = document.getElementById("user-id"); i.value = u; i.dispatchEvent(new Event("input")); i.dispatchEvent(new Event("change"));
      const w = document.getElementById("vocab"); if (w) { w.value = v; w.dispatchEvent(new Event("input")); w.dispatchEvent(new Event("change")); }
    }, [run.user, run.vocab || ""]);
    await caption(page, run.label);
    await sleep(2200);
    const mic = page.locator("#mic");
    const box = await mic.boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    audio.push({ t: now() + 0.15, wav: path.resolve(sc.wav) });
    await sleep(sc.seconds * 1000 + 700);
    await page.mouse.up();
    await page.waitForResponse((r) => r.url().includes("/api/v1/utterance"), { timeout: 120000 }).catch(() => {});
    await sleep(4500);
    if (run.pick) {  // tap the candidate the patient means (top-3 pick), like a real user would
      const btn = page.locator(".cand", { hasText: run.pick }).first();
      if (await btn.count()) { await btn.click(); await sleep(1500); }
    }
    if (run.speak ?? sc.speak) {
      await caption(page, run.speakLabel || "Speak it");
      await page.click("#speak");
      await page.waitForResponse((r) => r.url().includes("/api/v1/speak"), { timeout: 180000 }).catch(() => {});
      await sleep((sc.speakSeconds || 6) * 1000);
    }
    await page.screenshot({ path: path.join(dir, `${run.user}.png`) });
  }
  await sleep(1500);
  await cdp.send("Page.stopScreencast").catch(() => {});
  const endT = now();
  await ctx.close();
  await browser.close();
  if (frames.length) encode(dir, sc.name, frames, audio, endT);
  fs.rmSync(fdir, { recursive: true, force: true });
  fs.writeFileSync(path.join(dir, "responses.json"), JSON.stringify(log.map((r) => ({
    adapter: r.asr?.adapter_id, sentence: r.correction?.sentence, candidates: r.candidates,
    asr: r.asr?.hypotheses?.map((h) => h.text), tier: r.tier, mode: r.mode, backend: r.correction?.backend })), null, 1));
  console.log(`recorded ${sc.name}: ${log.length} utterances, ${frames.length} frames, ${endT.toFixed(1)} s`);
}
