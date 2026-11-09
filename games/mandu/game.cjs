'use strict';
// 고향만두 만들기 (Gohyang Mandu, iBravo / Haitai promotional game, 2003; SWF6, 12 fps, 500x400, mouse only).
// From the game's bytecode: pick the filling (14 toggles; seven are right: pork, tofu, onion, cabbage,
// sesame oil, garlic, green onion; each right one adds 1 to score_sok, starting from 1), pick flour and
// water (3 x 3; check1 must be 4), a shape (long half moon / ttoari / squash) and a cooking method
// (boil / bake / steam) that suits the shape. Root frame 175 judges: all right -> frame 177 (success
// ending), otherwise the score sheet marks the filling (s1), the shape-cooking pair (s2) and the dough (s3).
//
// Actions are clicks at fixed screen points. The screens reuse two button rows, so one point serves
// a filling button, a flour/water button, a shape or a cooking method depending on the screen.
const path = require('path');

const SWF = path.join(__dirname, 'assets', 'GohyangMandu.swf');
const INGREDIENTS = ['pig', 'dubu', 'yangpa', 'bechu', 'egg', 'oil', 'ace', 'pepper', 'manle', 'cheese', 'bigpa', 'jang', 'mayo', 'ong'];
const RIGHT = new Set(['pig', 'dubu', 'yangpa', 'bechu', 'oil', 'manle', 'bigpa']);

const ROW_A = [[44, 338], [112, 338], [170, 338], [238, 338], [308, 338], [376, 338], [455, 338]];
const ROW_B = [[43, 376], [112, 376], [170, 376], [230, 376], [298, 376], [377, 376], [455, 376]];
const NEXT = [467, 300], BACK = [28, 310], TITLE_START = [445, 293];
const ACTION_NAMES = ['wait', ...ROW_A.map((_, i) => 'top_' + (i + 1)), ...ROW_B.map((_, i) => 'bottom_' + (i + 1)), 'next', 'back'];
const POINTS = [null, ...ROW_A, ...ROW_B, NEXT, BACK];
const WAIT_FRAMES = 3;

const SCREENS = [92, 106, 124, 130, 131];    // filling, dough, shape, cooking, cooking chosen
const JUDGE_FRAME = 175, SUCCESS_FRAME = 177;

// One state line per frame for the Ruffle comparison.
const FIELDS = [['_currentframe'], ['_framesloaded'], ['_xmouse'], ['_ymouse'], ['score_sok'], ['score_sok', '_currentframe'],
  ['red', '_currentframe'], ['red_card', '_currentframe'], ['garu', '_currentframe'], ['water', '_currentframe'],
  ['check1', '_currentframe'], ['check2', '_currentframe'], ['long', '_currentframe'], ['doari', '_currentframe'],
  ['zuguri', '_currentframe'], ['yongi', '_currentframe'], ['sok_0', '_currentframe'], ['mandu', '_currentframe'],
  ['score', '_currentframe'], ['replay', '_currentframe'],
  ...INGREDIENTS.map(n => [n, '_currentframe'])];

function start(env) {
  env.runUntil(() => env.root().currentFrame === 88, 400, 'title screen');
  env.click(...TITLE_START);
  env.runUntil(() => env.root().currentFrame === 92, 60, 'filling screen');
}

function act(env, a) {
  if (a === 0) env.frame(WAIT_FRAMES);
  else env.click(...POINTS[a]);
  // After the cooking method is confirmed the cooking animation and the judging play without any
  // input; run them out so the decision ends on the result.
  for (let i = 0; i < 400; i++) {
    const root = env.root().currentFrame;
    if (root < 132 || root >= SUCCESS_FRAME || marks(env)) break;
    env.frame();
  }
}

const frameOf = (env, ...p) => { const c = env.clip(...p); return c && c.isClip() ? c.currentFrame : 0; };

// After a failed judgement the score sheet's evaluation clip shows marks s1 (filling), s2 (shape and
// cooking) and s3 (dough) from its frame 14; they are final from frame 31 and gone after frame 59.
// s1 is driven by a clip that the game shadows with a variable of the same name (score_sok), so on
// this sheet it is never "right"; the filling part is taken from the variable that the frame-175
// judgement itself tests (score_sok >= 8). Returns [filling, shape+cooking, dough] or null.
function marks(env) {
  const sheet = env.clip('score');
  if (!sheet || sheet.currentFrame !== 2) return null;
  const judge = sheet.renderList.find(c => c.isClip() && c.childByName('s2'));
  if (!judge || judge.currentFrame < 31) return null;
  return [env.num(['score_sok']) >= 8, judge.childByName('s2').currentFrame === 1, judge.childByName('s3').currentFrame === 1];
}

// screens, judged/root, filling toggles, score_sok/red/red_card/sok_0, flour, water, check1, shapes,
// check2, cooking, score sheet (shown + three marks), success, mouse.
const OBSERVATION_DIM = SCREENS.length + 2 + INGREDIENTS.length + 4 + 4 + 4 + 9 + 3 + 3 + 4 + 4 + 1 + 2;
function observe(env, o) {
  let i = 0;
  const root = env.root().currentFrame;
  for (const s of SCREENS) o[i++] = +(root === s);
  o[i++] = +(root >= JUDGE_FRAME);
  o[i++] = root / 242;
  for (const n of INGREDIENTS) o[i++] = +(frameOf(env, n) === 2);
  o[i++] = env.num(['score_sok']) / 10;
  o[i++] = frameOf(env, 'red') / 15;
  o[i++] = +(frameOf(env, 'red_card') > 1);
  o[i++] = frameOf(env, 'sok_0') / 4;
  for (let k = 1; k <= 4; k++) o[i++] = +(frameOf(env, 'garu') === k);
  for (let k = 1; k <= 4; k++) o[i++] = +(frameOf(env, 'water') === k);
  for (let k = 1; k <= 9; k++) o[i++] = +(frameOf(env, 'check1') === k);
  for (const s of ['long', 'doari', 'zuguri']) o[i++] = +(frameOf(env, s) > 1);
  for (let k = 1; k <= 3; k++) o[i++] = +(frameOf(env, 'check2') === k);
  for (let k = 1; k <= 4; k++) o[i++] = +(frameOf(env, 'yongi') === k);
  const m = marks(env);
  for (let k = 0; k < 4; k++) o[i++] = k === 0 ? +!!m : (m ? +m[k - 1] : 0);
  o[i++] = +(root >= SUCCESS_FRAME);
  o[i++] = env.mouseX / 500;
  o[i++] = env.mouseY / 400;
  if (i !== OBSERVATION_DIM) throw new Error(`mandu observation size ${i} != ${OBSERVATION_DIM}`);
}

// The episode ends on the success ending or once the score sheet has shown its three marks.
function status(env) {
  const root = env.root().currentFrame;
  const success = root >= SUCCESS_FRAME;
  const m = success ? [true, true, true] : marks(env);
  const passed = m ? m.filter(Boolean).length : 0;
  return { score: passed, ended: success || !!m, success, progress: passed / 3 };
}

// 1/3 per right part on the score sheet, plus 1 for the success ending.
function reward(prev, cur) {
  if (!cur.ended || prev.ended) return 0;
  return cur.score / 3 + (cur.success ? 1 : 0);
}

module.exports = {
  id: 'mandu', swf: SWF, FIELDS, INGREDIENTS, RIGHT, ROW_A, ROW_B, NEXT, BACK,
  actionNames: ACTION_NAMES, observationDim: OBSERVATION_DIM, start, act, observe, status, reward, marks,
};
