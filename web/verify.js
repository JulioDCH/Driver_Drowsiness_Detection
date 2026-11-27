// Checks the JavaScript model against the Keras predictions.
//   node web/verify.js
// Exits with code 1 if any window differs by more than 1e-4.
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const model = require("./model.js");

const context = { window: {} };
vm.runInNewContext(fs.readFileSync(path.join(__dirname, "data.js"), "utf8"), context);
const data = context.window.APP_DATA;
const reference = JSON.parse(fs.readFileSync(path.join(__dirname, "reference.json"), "utf8"));

let worst = 0;
let windows = 0;
let failed = false;
for (const video of data.videos) {
  const { windows: result } = model.analyse(data.model, data.levels, video);
  const expected = reference[video.id];
  // The browser may add windows at the very end: split files estimate the frame
  // count of resampled videos (YawDD 30 -> 25 fps), the page uses the real one.
  if (!expected || result.length < expected.length) {
    console.log(`${video.id}: ${result.length} windows, expected ${expected && expected.length}`);
    failed = true;
    continue;
  }
  if (result.length > expected.length) {
    console.log(`${video.id}: ${result.length - expected.length} extra window(s) at the end (not compared)`);
  }
  result.slice(0, expected.length).forEach((w, i) => {
    const got = [].concat(w.probability), want = [].concat(expected[i]);
    got.forEach((p, c) => { worst = Math.max(worst, Math.abs(p - want[c])); });
  });
  windows += expected.length;
}
console.log(`${data.videos.length} videos, ${windows} windows, max |difference| ${worst.toExponential(2)}`);
process.exit(failed || worst > 1e-4 ? 1 : 0);
