const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../model_training_ui/model-training.js'), 'utf8');
const start = source.indexOf('async function captureOne()');
const end = source.indexOf('\nasync function loadQueue', start);
async function test() {
  let finish, calls = 0, refreshes = 0;
  const app = {session: {sessionId: 'session', cameraIndex: 2, frameCount: 0}, captureInFlight: false};
  const context = {app, renderSession() {}, status() {}, authHeaders() { return {}; },
    api() { calls++; return new Promise(resolve => { finish = resolve; }); },
    refreshQueueState() { refreshes++; return new Promise(() => {}); }};
  vm.createContext(context);
  vm.runInContext(source.slice(start, end), context);
  const pending = context.captureOne();
  assert.equal(app.captureInFlight, true);
  await context.captureOne();
  assert.equal(calls, 1);
  finish({});
  await pending;
  assert.equal(app.captureInFlight, false);
  assert.equal(app.session.frameCount, 1);
  assert.equal(refreshes, 1);
  context.api = async () => { throw new Error('capture failed'); };
  await context.captureOne();
  assert.equal(app.captureInFlight, false);
  assert.equal(app.session.frameCount, 1);
  console.log('Capture button unlock, duplicate-click and failure checks passed.');
}
test().catch(error => { console.error(error); process.exitCode = 1; });
