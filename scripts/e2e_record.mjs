// Real-browser end-to-end test of the /record page with a fake microphone (a WAV file).
// Drives Microsoft Edge (Chromium) through Playwright with Chrome's real autoplay policy, so the
// "AudioContext suspended until a user gesture" behaviour is reproduced.
//
//   node scripts/e2e_record.mjs <base_url> <pin> <fake_mic.wav> <out_dir>
//
// Needs playwright-core (PW_PATH points at its node_modules dir) and a backend started with
// ANKAHI_RECORD_ROOT=<tmp> so test takes never touch the real dataset.
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";

const [base, pin, wav, out] = process.argv.slice(2);
const require = createRequire(path.join(process.env.PW_PATH ?? "C:/Users/admin/tools/pwtest", "x.js"));
const { chromium } = require("playwright-core");
fs.mkdirSync(out, { recursive: true });
const log = [];
const note = (m) => { log.push(m); console.log(m); };

const browser = await chromium.launch({
  channel: "msedge",
  headless: true,
  args: [
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${wav}`,
    "--autoplay-policy=user-gesture-required",
  ],
});
const ctx = await browser.newContext({ permissions: ["microphone", "camera"] });
const page = await ctx.newPage();
page.on("console", (m) => log.push(`[console.${m.type()}] ${m.text()}`));
page.on("pageerror", (e) => note(`[pageerror] ${e.message}`));

const barWidth = () => page.evaluate(() => {
  const el = document.querySelector("#level");
  return el ? el.style.width : "n/a";
});
const audioState = () => page.evaluate(() => {
  const s = [];
  for (const k of Object.keys(window)) void k;
  return document.querySelector("#start")?.disabled ? "start:disabled" : "start:enabled";
});

await page.goto(`${base}/record`, { waitUntil: "networkidle" });
await page.waitForTimeout(2500);
note(`1. page loaded, no clicks yet: level bar ${await barWidth()}, ${await audioState()}`);

await page.fill("#token", pin);
await page.waitForTimeout(1500);
note(`2. PIN typed: token-state "${await page.textContent("#token-state")}", ${await audioState()}`);
const widths = [];
for (let i = 0; i < 8; i++) { widths.push(await barWidth()); await page.waitForTimeout(400); }
note(`3. level bar after typing (8 samples): ${widths.join(" ")}`);

await page.click("#test");
await page.waitForTimeout(4200);
note(`4. test whisper result: "${await page.textContent("#quiet")}"`);
await page.screenshot({ path: path.join(out, "check_screen.png"), fullPage: true });

const startDisabled = await page.$eval("#start", (b) => b.disabled);
note(`5. Start button disabled? ${startDisabled}`);
if (!startDisabled) {
  await page.click("#start");
  const seen = new Set();
  const t0 = Date.now();
  while (Date.now() - t0 < 45000) {
    const status = await page.evaluate(() => (document.body.innerText.match(/Take \d+ of \d+|Got it ✓|Saved ✓[^\n]*|Didn't catch[^\n]*|No sound[^\n]*|Speak now|Paused/g) || []).join(" | "));
    if (status && !seen.has(status)) { seen.add(status); note(`   ${((Date.now() - t0) / 1000).toFixed(1)}s ${status}`); }
    await page.waitForTimeout(250);
  }
  await page.screenshot({ path: path.join(out, "session.png"), fullPage: true });
}
fs.writeFileSync(path.join(out, "e2e_log.txt"), log.join("\n"), "utf8");
await browser.close();
