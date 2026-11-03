const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const source = fs.readFileSync(path.join(__dirname, "../operator_console/operator.js"), "utf8");
function load(name, context) {
  const start = source.indexOf(`  function ${name}(`);
  assert.ok(start >= 0);
  const end = source.indexOf("\n  }", start) + 4;
  vm.runInNewContext(source.slice(start, end) + `\nthis.fn = ${name};`, context);
  return context.fn;
}
const box = load("productFrameBox", {});
assert.deepEqual(JSON.parse(JSON.stringify(box(
  {boundingBoxInCrop: {x1: 10, y1: 20, x2: 30, y2: 50}}, {x1: 100, y1: 200}
))), {x1: 110, y1: 220, x2: 130, y2: 250});
assert.equal(box({}, {}), null);
const camera = {cameraIndex: 1, cropAvailable: true, freshness: "current",
  ageMilliseconds: 100, maxAgeMilliseconds: 1000};
const app = {selectedCamera: 1, cameraProductsReceivedAt: 1000,
  cameraProductEvidence: {cameras: [camera]}};
const current = load("currentCameraProducts", {app, Date: {now: () => 1500}});
assert.equal(current(), camera);
app.selectedCamera = 2;
assert.equal(current(), null);
app.selectedCamera = 1;
app.cameraProductsReceivedAt = 0;
assert.equal(current(), null);
app.cameraProductsReceivedAt = 1000;
camera.freshness = "stale";
assert.equal(current(), null);
console.log("Camera product coordinate and freshness checks passed.");
