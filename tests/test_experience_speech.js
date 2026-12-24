// Minimal DOM for the story panel: no network, device audio, or household data.
const assert = require('node:assert/strict');
const {mountExperienceUI} = require('../web/experience-ui.js');
const nodes = [];
class Element {
  constructor(tag) {
    this.tag = tag;
    this.dataset = {};
    this.style = {};
    this.classList = {toggle() {}};
    this.events = {};
    nodes.push(this);
  }
  setAttribute() {}
  appendChild() {}
  querySelectorAll() { return []; }
  addEventListener(name, handler) { this.events[name] = handler; }
}
global.document = {
  createElement: tag => new Element(tag), createTextNode: String, querySelector: () => true,
};
global.CustomEvent = class { constructor(type) { this.type = type; } };
async function run() {
  let spoken = 0, fallback = 0;
  const root = new Element('div');
  root.dispatchEvent = event => { if (event.type === 'xiaoshu:experience-speak') fallback++; };
  global.SpeechSynthesisUtterance = class {};
  global.speechSynthesis = { speak() { spoken++; }, cancel() {} };
  const studio = mountExperienceUI(root, {getAdvancedToken: () => 'test'});
  const submit = nodes.find(el => el.textContent === '生成分镜');
  nodes.find(el => el.tag === 'textarea').value = 'Story';
  nodes.find(el => el.type === 'checkbox').checked = true;
  const response = {ok: true, status: 200, json: async () => ({segments: [{text: 'test'}]})};
  global.fetch = async () => response;
  await submit.events.click();
  assert.deepEqual([spoken, fallback], [1, 0]);
  delete global.speechSynthesis;
  await submit.events.click();
  assert.deepEqual([spoken, fallback], [1, 1]);
  let finish;
  global.fetch = () => new Promise(resolve => { finish = resolve; });
  const pending = submit.events.click();
  studio.destroy();
  finish(response);
  await pending;
  assert.deepEqual([spoken, fallback], [1, 1]);
}
run().catch(error => { console.error(error); process.exitCode = 1; });
