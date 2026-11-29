// WCAG contrast check of the colour tokens in src/style.css. Usage: node web/scripts/contrast.mjs
import fs from "node:fs";
const css = fs.readFileSync(new URL("../src/style.css", import.meta.url), "utf8");
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const lum = (c) => { const [r, g, b] = c.map((v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
const mix = (top, a, bottom) => top.map((v, i) => v * a + bottom[i] * (1 - a));
let min = 99, minName = "";
for (const theme of ["dark", "light"]) {
  const block = css.match(new RegExp(`\\[data-theme="${theme}"\\]\\s*\\{([^}]*)\\}`))[1];
  const v = Object.fromEntries([...block.matchAll(/--([\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]));
  const bg = hex(v.bg);
  const glowBg = mix(hex(v.glow), parseFloat(v["glow-a"]), bg); // worst case: peak glow
  const card = mix(hex(v.card), parseFloat(v["card-a"]), glowBg);
  const tint = (fg) => mix(hex(fg), parseFloat(v["chip-a"]), card);
  const pairs = [
    ["text/bg", hex(v.text), glowBg], ["text/card", hex(v.text), card], ["muted/bg", hex(v.muted), glowBg], ["muted/card", hex(v.muted), card],
    ["primary", hex(v["primary-fg"]), hex(v["primary-bg"])], ["secondary", hex(v["sec-fg"]), hex(v["sec-bg"])],
    ["ok/card", hex(v.ok), card], ["warn/card", hex(v.warn), card], ["bad/card", hex(v.bad), card],
    ["ok/chip", hex(v.ok), tint(v.ok)], ["warn/chip", hex(v.warn), tint(v.warn)], ["bad/chip", hex(v.bad), tint(v.bad)],
    ["warn/bg (banner)", hex(v.warn), glowBg], ["recording mic", hex(v["bad-fg"]), hex(v.bad)],
    ["muted/sec-bg", hex(v.muted), hex(v["sec-bg"])],
  ];
  for (const [n, f, b] of pairs) {
    const r = ratio(f, b); if (r < min) { min = r; minName = `${theme} ${n}`; }
    console.log(`${theme.padEnd(5)} ${n.padEnd(18)} ${r.toFixed(2)}${r < 4.5 ? "  FAIL" : ""}`);
  }
}
console.log(`MIN ${min.toFixed(2)} (${minName})`);
process.exit(min >= 4.5 ? 0 : 1);
