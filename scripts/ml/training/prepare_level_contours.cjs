const fs = require("fs"),
  sharp = require("sharp");
const d = ".run/roof-model-loop/level-contours/";
const f = "docs/roof-model-loops/level-contours/";
const cat = JSON.parse(fs.readFileSync(d + "catalog.json"));
const check = process.argv.includes("check");
const other = fs.existsSync(f + "hold.json")
  ? JSON.parse(fs.readFileSync(f + "hold.json"))
  : [];
const items = check
  ? JSON.parse(fs.readFileSync(f + "drawings.json")).concat(other)
  : [];
async function grid() {
  for (const id of Object.keys(cat)) {
    const meta = cat[id];
    let labels = "",
      path = "";
    const label = (x, y, t) =>
      `<text font-family="Arial" font-weight="bold" font-size="13" x="${x}" y="${y}" fill="white" stroke="#162524" stroke-width="2.4" paint-order="stroke">${t}</text>`;
    for (let j = 50; j < 768; j += 50) {
      path += `M${j} 0v768M0 ${j}h768 `;
      labels +=
        label(j - 10, 14, j) +
        label(1, j + 4, j) +
        label(741, j + 4, j) +
        label(j - 10, 761, j);
    }
    let body = `<g opacity=".28"><path d="${path}" fill="none" stroke="#223833" stroke-width="1.8"/><path d="${path}" fill="none" stroke="white" stroke-width=".9"/></g>${labels}`;
    if (check)
      body = items
        .filter((s) => s.src === id)
        .map((r) =>
          r.parts
            .map(
              (a, i) =>
                `<polygon points="${a.flat().join(" ")}" fill="none" stroke="${i ? "#ffc041" : "#2affe5"}" stroke-width="1.7"/>`,
            )
            .join(""),
        )
        .join("");
    const overlay = Buffer.from(
      `<svg xmlns="http://www.w3.org/2000/svg" width="768" height="768">${body}${label(3, 20, id)}</svg>`,
    );
    let im = sharp(meta.photo).composite([{ input: overlay }]);
    await im.png().toFile(d + (check ? "verify-" : "") + id + ".png");
  }
}
grid().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
