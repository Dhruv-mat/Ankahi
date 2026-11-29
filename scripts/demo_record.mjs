// Item 4 (30 Nov overnight): screen-record demo-replay scenarios in the real app with Playwright at 1080p.
//
//   node scripts/demo_record.mjs <scenarios.json>       (needs `playwright` + chromium; see docs/overnight.md)
//
// Each scenario replays a real recording through Chromium's fake microphone (--use-file-for-fake-audio-capture,
// no loop), so the app runs its normal path: hold-to-talk -> upload -> ASR n-best -> correction -> top-3 -> speak.
// Scenario JSON: [{ "name", "wav", "lang", "seconds", "runs": [{ "user", "label" }], "voice": {id,label}|null, "speak": bool }]
// The PIN is read from the environment (ANKAHI_API_TOKEN) and put in localStorage only; it is never printed.
// Videos land in media/demo_raw/<name>/ (gitignored, not committed). Lip check is switched off (the fake camera has no face).
import { chromium } from "playwright";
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
  }, text);
}

for (const sc of scenarios) {
  const dir = path.join(OUT, sc.name);
  fs.mkdirSync(dir, { recursive: true });
  const browser = await chromium.launch({
    args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
      `--use-file-for-fake-audio-capture=${path.resolve(sc.wav)}%noloop`, "--autoplay-policy=no-user-gesture-required"],
  });
  const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1,
    recordVideo: { dir, size: { width: 1920, height: 1080 } }, permissions: ["microphone", "camera"] });
  await ctx.addInitScript(([tok, voice, users]) => {
    localStorage.setItem("ankahi.token", tok);
    localStorage.setItem("ankahi.lipcheck", "off");
    localStorage.setItem("ankahi.dev", "1");
    for (const u of users) {
      if (voice) { localStorage.setItem(`ankahi.voice.${u}`, voice.id); localStorage.setItem(`ankahi.voicelabel.${u}`, voice.label); }
      else { localStorage.removeItem(`ankahi.voice.${u}`); localStorage.removeItem(`ankahi.voicelabel.${u}`); }
    }
  }, [process.env.ANKAHI_API_TOKEN || "", sc.voice, sc.runs.map((r) => r.user)]);
  const page = await ctx.newPage();
  const log = [];
  page.on("response", async (r) => {
    if (r.url().includes("/api/v1/utterance")) { try { log.push(await r.json()); } catch { /* ignore */ } }
  });
  await page.goto(BASE, { waitUntil: "networkidle" });
  await page.click(`#lang-seg button[data-lang="${sc.lang}"]`);
  for (const run of sc.runs) {
    await page.evaluate((u) => { const i = document.getElementById("user-id"); i.value = u; i.dispatchEvent(new Event("input")); i.dispatchEvent(new Event("change")); }, run.user);
    await caption(page, run.label);
    await sleep(1800);
    const mic = page.locator("#mic");
    const box = await mic.boundingBox();
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
    await page.mouse.down();
    await sleep(sc.seconds * 1000 + 700);
    await page.mouse.up();
    await page.waitForResponse((r) => r.url().includes("/api/v1/utterance"), { timeout: 120000 }).catch(() => {});
    await sleep(4500);
    if (sc.speak) {
      await caption(page, run.speakLabel || "Speak it");
      await page.click("#speak");
      await page.waitForResponse((r) => r.url().includes("/api/v1/speak"), { timeout: 120000 }).catch(() => {});
      await sleep(sc.speakSeconds ? sc.speakSeconds * 1000 : 6000);
    }
    await page.screenshot({ path: path.join(dir, `${run.user}.png`) });
  }
  await sleep(1500);
  const video = page.video();
  await ctx.close();
  await browser.close();
  if (video) fs.renameSync(await video.path(), path.join(dir, `${sc.name}.webm`));
  fs.writeFileSync(path.join(dir, "responses.json"), JSON.stringify(log.map((r) => ({
    user: r.asr?.adapter_id, top: r.correction?.sentence, candidates: r.candidates, asr: r.asr?.hypotheses?.map((h) => h.text),
    tier: r.tier, mode: r.mode })), null, 1));
  console.log(`recorded ${sc.name}: ${log.length} utterances`);
}
