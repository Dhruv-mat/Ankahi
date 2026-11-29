// Screenshots of the main UI against a test backend. node scripts/ui_shots.mjs <base> <fake_mic.wav> <out_dir>
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
const [base, wav, out] = process.argv.slice(2);
const require = createRequire(path.join("C:/Users/admin/tools/pwtest", "x.js"));
const { chromium } = require("playwright-core");
const env = fs.existsSync(".env") ? fs.readFileSync(".env", "utf8") : "";
const pin = (env.match(/^ANKAHI_API_TOKEN=(.*)$/m) || [])[1]?.trim() ?? "";
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: "msedge", headless: true, args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${wav}`] });
async function page(w, h, scheme) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h }, colorScheme: scheme, permissions: ["microphone"] });
  await ctx.addInitScript((p) => { if (p) localStorage.setItem("ankahi.token", p); }, pin);
  const pg = await ctx.newPage();
  pg.on("pageerror", (e) => console.log("[pageerror]", e.message));
  await pg.goto(base, { waitUntil: "networkidle" });
  await pg.waitForTimeout(1200);
  return pg;
}
const shot = (pg, n) => pg.screenshot({ path: path.join(out, n), fullPage: true });
let pg = await page(1440, 900, "dark");
await shot(pg, "talk_desktop_dark.png");
const m = await page(390, 844, "dark"); await shot(m, "talk_mobile_dark.png");
const l = await page(1440, 900, "light"); await shot(l, "talk_desktop_light.png");
// one real utterance: tap (toggle), wait, tap to stop
await pg.click("#mic"); await pg.waitForTimeout(3500);
await pg.screenshot({ path: path.join(out, "recording.png") });
await pg.click("#mic");
await pg.waitForSelector(".cand", { timeout: 150000 }).catch(() => console.log("no candidates"));
await pg.waitForTimeout(1500);
console.log("sentence:", await pg.textContent("#sentence"), "| chip:", await pg.textContent("#conf-chip"), "| err:", await pg.textContent("#error"));
await shot(pg, "after_utterance.png");
await pg.click("#t-voice"); await pg.waitForTimeout(300); await pg.click("#rerecord"); await shot(pg, "voice_consent.png");
await pg.click("#t-talk");
await pg.click("#open-settings"); await pg.check("#devtoggle"); await pg.click("text=Done"); await pg.waitForTimeout(300);
await shot(pg, "developer_view.png");
await browser.close();
