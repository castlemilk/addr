const { chromium } = require("playwright")
const fs = require("fs"),
  path = require("path"),
  { pathToFileURL: url } = require("url")
const output = path.resolve(".run/roof-model-loop/roof-atlas/ui-check")
fs.mkdirSync(output, { recursive: true })
;(async () => {
  const b = await chromium.launch({ channel: "chrome", headless: true })
  try {
    const page = await b.newPage({ viewport: { width: 1250, height: 920 } })

    const assert = require("node:assert/strict")
    const errors = []
    page.on("pageerror", (e) => {
      errors.push(e.message)
      console.error(e)
    })
    page.on("console", (m) => {
      if (m.type() === "error") console.log("console", m.text().slice(0, 150))
    })
    const file = url(path.resolve("docs/roof-model-loops/roof-atlas/index.html")).href
    const snap = async (key) => {
      await page.waitForTimeout(180)
      await page.screenshot({ path: path.join(output, key + ".png") })
    }
    const count = (s) => page.locator(s).count()
    const text = (s) => page.locator(s).innerText()
    const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - innerWidth)
    const mode = (key) => page.click('[data-mode="' + key + '"]')
    const sel = (id, value) => page.selectOption("#heat-" + id, value)
    await page.goto(file)
    console.log("initial", await count("[data-heat]"), await overflow(), errors)
    page.setDefaultTimeout(3700)
    assert.equal(await count("[data-heat]"), 264)
    assert.equal(await count(".cell.void"), 22)
    const nav = (key) => page.click('[data-tab="' + key + '"]')
    console.log(await text(".statsline"))
    await snap("heat")
    await sel("subset", "hidden")
    assert.equal(await count("[data-heat]"), 12)
    assert.equal(await count('[data-heat="Rb1563"]'), 1)
    await snap("gaps")
    await sel("subset", "all")
    for (const value of ["delta", "iou", "evidence", "maxM", "coverage"]) {
      await sel("metric", value)
      assert.equal(await count(".cell.void"), 22)
    }
    for (const model of [
      "before",
      "straight",
      "refit",
      "rgb",
      "paired",
      "shift",
      "sam_auto",
      "old_sam",
      "sam",
    ]) {
      await sel("model", model)
      assert.equal(await count("[data-heat]"), 264)
    }
    await page.evaluate(() => {
      H.select = "250"
      heatmap()
    })
    await page.locator('[data-heat="Rb1563"]').click()
    assert.match(await text("h1"), /Rb1563/)
    await snap("seam")
    await page.click("#lines")
    assert.equal(await count(".pic polygon"), 0)
    await snap("bare")
    await page.click("#lines")
    await page.selectOption("#Drawing", "sam_auto")
    await snap("final")
    await page.reload()
    assert.match(await text("h1"), /Rb1563/)
    await nav("heat")
    await sel("metric", "iou")
    await sel("model", "sam_auto")
    await sel("subset", "flag")
    assert.equal(await count(".empty"), 1)
    await page.click("#allTiles")
    await sel("model", "sam")
    await sel("source", "review")
    assert.equal(await count(".cell.void"), 31)
    await page.reload()
    assert.equal(await count(".cell.void"), 31)
    await sel("source", "second")
    assert.equal(await count(".cell.void"), 207)
    await page.click('[data-heat="111"]')
    assert.equal(await page.inputValue("#Reference"), "second")
    await nav("heat")
    await sel("source", "saved")
    await sel("metric", "maxM")
    await mode("map")
    assert.equal(
      await page
        .locator("[data-square]")
        .evaluateAll((bs) => bs.reduce((s, b) => s + Number(b.textContent), 0)),
      190,
    )
    await page.locator("[data-square]").filter({ hasText: /^18$/ }).first().click()
    assert.equal(await count("[data-heat]"), 18)
    await snap("local-map")
    await mode("images")
    assert.equal(await count("[data-window]"), 72)
    assert.equal(await count("[data-window].void"), 22)
    await page.locator("[data-window].void").first().click()
    assert.match(await text("#preview"), /None selected/)
    await snap("windows")
    await mode("labels")
    assert.equal(await count("[data-label]"), 190)
    assert.equal(await count("[data-label].void"), 9)
    await snap("labels")
    await page.click('[data-label="236"]')
    assert.equal(await count("#preview polygon"), 2)
    await snap("levels")
    await page.click("[data-bare]")
    assert.equal(await count("#preview polygon"), 0)
    await page.click("[data-bare]")
    await page.reload()
    assert.match(await text("#preview"), /236/)
    await mode("train")
    assert.equal(await count("[data-train]"), 151)
    await page.locator('[data-train="78"]').click()
    await snap("train-grid")
    await page.reload()
    assert.equal(await count('[data-train="78"].selected'), 1)
    await page.click("[data-bare]")
    assert.equal(await count("#preview polyline"), 0)
    await page.click("[data-bare]")
    await nav("training")
    await snap("loss")
    await nav("results")
    await page.selectOption("#Cohort", "fresh")
    await snap("results")
    await nav("heat")
    await mode("items")
    await sel("metric", "coverage")
    const check = await page.evaluate(() => {
      const photos = new Set()
      for (const x of rows) {
        const b = document.querySelector('[data-heat="' + qid(x) + '"]')
        if (!b) throw Error("Missing tile " + x.code)
        b.dispatchEvent(new FocusEvent("focusin", { bubbles: true }))
        if (document.querySelector("#preview image").getAttribute("href") !== x.photo)
          throw Error("Photo mismatch " + x.code)
        if (document.querySelector("[data-open]").dataset.open !== qid(x)) throw Error("Wrong link")
        photos.add(x.photo)
      }
      return [rows.length, photos.size]
    })
    console.log("mapped", check)
    await sel("subset", "unscored")
    assert.equal(await count("[data-heat]"), 22)
    await page.locator("[data-heat]").first().click()
    assert.match(await text(".pictures"), /Unscored/)
    await nav("heat")
    await sel("subset", "all")
    await page.setViewportSize({ width: 390, height: 844 })
    for (const m of ["map", "labels", "train", "images", "items"]) {
      await mode(m)
      assert.equal(await overflow(), 0)
      if (m === "items") await snap("mobile")
    }
    await page.click('[data-heat="250"]')
    assert.equal(await overflow(), 0)
    await snap("narrowdetail")
    await page.goto(file + "#R83494")
    await page.waitForFunction(() => document.querySelector("h1").textContent.includes("R83494"))
    await page.setViewportSize({ width: 1250, height: 920 })
    await snap("retained")
    assert.equal(await text("#err"), "")
    await page.route("**/*.png", (route) => route.abort())
    await page.reload()
    await page.waitForSelector("#err .alert")
    console.log("image failure handled", await text("#err"))
    assert.deepEqual(errors, [])
    console.log("PASS")
  } finally {
    await b.close()
  }
})().catch((e) => {
  console.error(e)
  process.exitCode = 1
})
