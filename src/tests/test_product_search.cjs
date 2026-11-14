const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../model_training_ui/model-training.js'), 'utf8');
const context = {};
vm.createContext(context);
vm.runInContext(source.slice(source.indexOf('function productSearchText('), source.indexOf('function renderProducts(')), context);
const product = {name: 'Ta\u0161ky do ko\u0161a 35L', code: 'garbageBag35', barCode: '0012345'};
for (const query of ['Tas', ' TAS ', 'Ta\u0161', 'kos', '35l', 'GARBAGE', '00123', '']) {
  assert.equal(context.productMatchesSearch(product, query), true, query);
}
assert.equal(context.productMatchesSearch(product, 'dove'), false);
assert.equal(context.productMatchesSearch({name: 'Haslerky'}, 'Ha\u0161'), true);
assert.equal(context.productMatchesSearch({name: 'Tas\u030cky'}, 'Tas'), true);
assert.equal(context.productMatchesSearch({name: null}, 'undefined'), false);
console.log('Accent-insensitive product search checks passed.');
