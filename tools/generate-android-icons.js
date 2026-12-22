const fs = require("fs");
const path = require("path");
const { loadImage, createCanvas } = require("@napi-rs/canvas");

const ROOT = path.join(__dirname, "..");
const RES = path.join(ROOT, "android", "app", "src", "main", "res");
const LOGO = path.join(ROOT, "public", "open-ai-logo.png");
const BG = "#171717";

function drawBase(ctx, size) {
  ctx.fillStyle = BG;
  ctx.fillRect(0, 0, size, size);
}

async function loadLogo() {
  return loadImage(LOGO);
}

function drawLogoClipped(ctx, img, cx, cy, dia) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, dia / 2, 0, Math.PI * 2);
  ctx.clip();
  ctx.drawImage(img, cx - dia / 2, cy - dia / 2, dia, dia);
  ctx.restore();
}

async function writePng(file, canvas) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, await canvas.encode("png"));
}

async function generateLauncher() {
  const img = await loadLogo();
  const densities = { mdpi: 1, hdpi: 1.5, xhdpi: 2, xxhdpi: 3, xxxhdpi: 4 };

  for (const [dens, mult] of Object.entries(densities)) {
    // adaptive-icon foreground: transparent, logo inside the 72/108 safe zone
    const fgSize = Math.round(108 * mult);
    const fg = createCanvas(fgSize, fgSize);
    const fgCtx = fg.getContext("2d");
    drawLogoClipped(fgCtx, img, fgSize / 2, fgSize / 2, Math.round(fgSize * 0.66));
    await writePng(path.join(RES, `mipmap-${dens}`, "ic_launcher_foreground.png"), fg);

    // legacy full-bleed launcher icons (API < 26 fallback + splash-icon reuse)
    const sz = Math.round(48 * mult);
    for (const name of ["ic_launcher.png", "ic_launcher_round.png"]) {
      const c = createCanvas(sz, sz);
      const ctx = c.getContext("2d");
      drawBase(ctx, sz);
      drawLogoClipped(ctx, img, sz / 2, sz / 2, Math.round(sz * 0.9));
      await writePng(path.join(RES, `mipmap-${dens}`, name), c);
    }
  }

  // dedicated Android 12+ splash icon (288dp @ mdpi = 288px, transparent)
  const sp = createCanvas(288, 288);
  drawLogoClipped(sp.getContext("2d"), img, 144, 144, 240);
  await writePng(path.join(RES, "drawable", "splash_icon.png"), sp);
}

async function generateSplash() {
  const img = await loadLogo();
  const dirs = fs.readdirSync(RES).filter((d) => d === "drawable" || d.startsWith("drawable-"));
  for (const dir of dirs) {
    const file = path.join(RES, dir, "splash.png");
    if (!fs.existsSync(file)) continue;
    const old = await loadImage(file);
    const w = old.width;
    const h = old.height;
    const c = createCanvas(w, h);
    const ctx = c.getContext("2d");
    ctx.fillStyle = BG;
    ctx.fillRect(0, 0, w, h);
    const dia = Math.round(Math.min(w, h) * (dir === "drawable" ? 0.34 : 0.3));
    drawLogoClipped(ctx, img, w / 2, h / 2, dia);
    fs.writeFileSync(file, await c.encode("png"));
    console.log(`splash ${dir}/splash.png => ${w}x${h}`);
  }
}

(async () => {
  await generateLauncher();
  await generateSplash();
  console.log("android icons and splash images generated");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
