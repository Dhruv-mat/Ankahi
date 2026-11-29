// Real-browser check of the Personalise and Phrase-bank sessions (fake mic + fake camera).
//   node scripts/record_sessions_check.mjs <base e.g. http://127.0.0.1:8011> <fake_mic.wav> <out_dir> [pin]
// Run against a TEST backend (ANKAHI_RECORD_ROOT=<tmp>, ANKAHI_WARMUP=0), never the real data folder.
import { createRequire } from "node:module";
import fs from "node:fs";
import path from "node:path";
const [base, wav, out, pinArg] = process.argv.slice(2);
const require = createRequire(path.join("C:/Users/admin/tools/pwtest", "x.js"));
const { chromium } = require("playwright-core");
const env = fs.existsSync(".env") ? fs.readFileSync(".env", "utf8") : "";
const pin = pinArg ?? (env.match(/^ANKAHI_API_TOKEN=(.*)$/m) || [])[1]?.trim() ?? "";
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  channel: "msedge", headless: true,
  args: ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${wav}`],
});
const fail = (m) => { console.log("FAIL:", m); process.exitCode = 1; };

async function open() {
  const ctx = await browser.newContext({ viewport: { width: 1100, height: 900 }, permissions: ["microphone", "camera"] });
  await ctx.addInitScript((p) => { if (p) localStorage.setItem("ankahi.token", p); }, pin);
  const pg = await ctx.newPage();
  pg.on("pageerror", (e) => console.log("[pageerror]", e.message));
  await pg.goto(base + "/record", { waitUntil: "networkidle" });
  await pg.waitForFunction(() => !document.getElementById("start").disabled, null, { timeout: 15000 });
  return pg;
}

async function oneTake(pg, session, label) {
  await pg.selectOption("#session", session);
  await pg.click("#cam");
  await pg.waitForTimeout(3500); // let the Face Landmarker load
  if (session === "personal") await pg.screenshot({ path: path.join(out, "framing_guide.png") });
  console.log(label, "frame message:", await pg.textContent("#frame-msg"));
  await pg.click("#start");
  await pg.waitForSelector("#takes:not([hidden])", { timeout: 10000 });
  await pg.waitForSelector("#anyway:not([hidden])", { timeout: 10000 }).catch(() => fail(label + ": gating did not hold the countdown"));
  console.log(label, "progress:", await pg.textContent("#progress"), "|", (await pg.textContent("#minutes")) || "-");
  console.log(label, "instr:", await pg.textContent("#t-instr"), "| sentence:", await pg.textContent("#t-sentence"));
  await pg.screenshot({ path: path.join(out, `takes_${session}.png`) });
  await pg.click("#anyway");
  await pg.waitForFunction(() => /^Take 2 /.test(document.getElementById("progress").textContent), null, { timeout: 40000 }).catch(() => fail(label + ": take did not complete"));
  await pg.click("#pause");
  await pg.waitForFunction(() => document.getElementById("save-state").textContent === "all saved", null, { timeout: 30000 }).catch(() => fail(label + ": upload did not finish"));
  console.log(label, "saved; progress now:", await pg.textContent("#progress"));
}

let pg = await open();
await oneTake(pg, "personal", "personal");
await pg.context().close();
pg = await open();
await oneTake(pg, "phrase", "phrase");
await browser.close();
