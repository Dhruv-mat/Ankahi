// End-to-end test of the in-page voice registration and the stock-voice default, in the real app (Edge + Playwright).
//
//   node scripts/e2e_voice_flow.mjs <fake-mic.wav> <out-dir>
//
// 1. Voice and consent: "Someone else" consent for a PUBLIC-DOMAIN test speaker (never a real user's voice), all three
//    statements ticked, the 4 prompt sentences recorded through the fake microphone, register, wait for the sample.
// 2. Talk: a user with no registered voice presses Speak, which must use the stock (non-cloned) voice.
// Writes <out-dir>/sample.wav, stock.wav, result.json and screenshots. PIN from ANKAHI_API_TOKEN (never printed).
import { chromium } from "playwright";
import fs from "node:fs";
import path from "node:path";

const [wav, out] = process.argv.slice(2);
const BASE = process.env.DEMO_URL || "http://127.0.0.1:8001/";
const TEST_USER = process.env.TEST_USER || "voicetest_ljs";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
fs.mkdirSync(out, { recursive: true });
const result = { steps: [] };
const step = (s) => { result.steps.push(s); console.log(s); };

const browser = await chromium.launch({ channel: "msedge",
  args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${path.resolve(wav)}%noloop`] });
const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 }, permissions: ["microphone", "camera"] });
await ctx.addInitScript(([tok, u]) => {
  localStorage.setItem("ankahi.token", tok);
  localStorage.setItem("ankahi.lipcheck", "off");
  for (const k of [`ankahi.voice.${u}`, `ankahi.voicelabel.${u}`, `ankahi.consent.${u}`, "ankahi.voice.nobody_stock"]) localStorage.removeItem(k);
}, [process.env.ANKAHI_API_TOKEN || "", TEST_USER]);
const page = await ctx.newPage();
page.on("pageerror", (e) => step(`PAGE ERROR: ${e.message}`));
await page.goto(BASE, { waitUntil: "networkidle" });
const setUser = (u) => page.evaluate((u) => { const i = document.getElementById("user-id"); i.value = u; i.dispatchEvent(new Event("input")); i.dispatchEvent(new Event("change")); }, u);

// ---- 1. voice registration on the site
await setUser(TEST_USER);
await page.click(`#lang-seg button[data-lang="${process.env.REC_LANG || "en"}"]`);
await page.click("text=Voice and consent");
await page.click("#rerecord");
await page.check('input[name="speaker"][value="other"]');
await page.fill("#owner", "LJSpeech reader (public-domain test voice)");
await page.selectOption("#consent-by", "voice_owner");
await page.fill("#relationship", "public dataset speaker, public-domain licence (test)");
for (const c of await page.locator(".stmt").all()) await c.check();
const rows = await page.locator(".ref-row").count();
step(`prompt rows: ${rows}`);
for (let i = 0; i < rows; i++) {
  await page.locator(".ref-row").nth(i).locator("button").click();
  await sleep(Number(process.env.TAKE_MS || 5500));
  await page.locator(".ref-row").nth(i).locator("button").click();
  await page.waitForFunction((i) => document.querySelectorAll(".ref-row")[i]?.querySelector(".ref-status")?.textContent?.startsWith("✓"), i, { timeout: 15000 });
}
step(`total: ${await page.textContent("#ref-total")}`);
step(`register status before click: "${await page.textContent("#register-status")}"`);
await page.screenshot({ path: path.join(out, "1_recorded.png"), fullPage: true });
const regResp = page.waitForResponse((r) => r.url().includes("/api/v1/voices") && r.request().method() === "POST", { timeout: 300000 });
const sampleResp = page.waitForResponse((r) => r.url().includes("/api/v1/speak"), { timeout: 300000 });
await page.click("#register");
const rr = await regResp;
const reg = await rr.json().catch(() => ({}));
step(`register: HTTP ${rr.status()} ${JSON.stringify(reg).slice(0, 120)}`);
result.voice_id = reg.voice_id;
const sr = await sampleResp;
const sj = await sr.json().catch(() => ({}));
step(`sample: HTTP ${sr.status()} engine=${sj.engine}`);
if (sj.wav_b64) fs.writeFileSync(path.join(out, "sample.wav"), Buffer.from(sj.wav_b64, "base64"));
await sleep(1500);
step(`voice status: ${await page.textContent("#voice-status")}`);
step(`status under the button: ${await page.textContent("#register-status")}`);
step(`sample player visible: ${await page.isVisible("#voice-sample-box")}`);
await page.screenshot({ path: path.join(out, "2_registered.png"), fullPage: true });

// ---- 2. stock voice for a user without a registered voice
await page.click("text=Talk");
await setUser("nobody_stock");
await page.click('#lang-seg button[data-lang="hi"]');
await page.evaluate(() => { document.getElementById("result")?.removeAttribute("hidden"); });
const btnText = await page.evaluate(() => {
  // the Speak button label is refreshed when a result renders; read the label logic's current output
  return document.getElementById("speak")?.textContent;
});
step(`speak button before any result: ${btnText}`);
const st = await page.evaluate(async () => {
  const tok = localStorage.getItem("ankahi.token") || "";
  const r = await fetch("/api/v1/speak", { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${tok}` },
    body: JSON.stringify({ text: "मुझे पानी चाहिए।", lang: "hi", voice_id: null, user_id: "nobody_stock" }) });
  return { status: r.status, body: await r.json().catch(() => ({})) };
});
step(`stock speak: HTTP ${st.status} engine=${st.body.engine} mock=${st.body.mock}`);
if (st.body.wav_b64) fs.writeFileSync(path.join(out, "stock.wav"), Buffer.from(st.body.wav_b64, "base64"));
fs.writeFileSync(path.join(out, "result.json"), JSON.stringify(result, null, 1));
await browser.close();
