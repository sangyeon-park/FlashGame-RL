'use strict';
// 레모네이드 팔기 (gamegogo; SWF4, 12 fps, 400x360, mouse only).
// Not a game: a 1,546-frame linear story. From the bytecode (games/lemonade/assets/original/scripts) the
// only scripts are stop() on 14 frames and one button on each of those frames whose release handler
// jumps to the next scene (gotoAndPlay; the last one, "back to the start", goes to frame 1 and stops all
// sounds). Several buttons are already on screen (and pressable) a few frames before their stop frame:
// pressing early just enters the next scene sooner, except on the last scene (frames 1504-1545), where
// it sends the story back to frame 1.
//
// The environment is the "next button" task: wait, or press the button that is on screen (a real
// move/down/up at a point where the engine's picking finds that button). Reward: one point per scene
// advanced and one when the last scene stops (frame 1546), which ends the episode. Pressing the last
// button early restarts the story, which takes those points back.
const path = require('path');
const F = require('../kflash/engine/flash.cjs');

const SWF = path.join(__dirname, 'assets', 'Lemonade.swf');
const W = 400, H = 360;
const STOPS = [6, 202, 402, 445, 490, 571, 672, 712, 756, 1011, 1148, 1187, 1218, 1546];
const LAST = STOPS[STOPS.length - 1];
const SCENES = STOPS.length - 1;     // button presses from the title to the last scene
const WAIT_FRAMES = 6;               // 0.5 s
const ACTION_NAMES = ['wait', 'next'];

const FIELDS = [['_currentframe'], ['_framesloaded'], ['_xmouse'], ['_ymouse']];

function start(env) {
  env.runUntil(() => env.root().currentFrame === STOPS[0] && !env.root().playing, 60, 'title screen');
}

function buttons(node, out = []) {
  for (const c of node.renderList || []) {
    if (c.character && c.character.type === 'button') out.push(c);
    if (c.renderList) buttons(c, out);
  }
  return out;
}
function hitBounds(btn) {
  const m = btn.localToGlobalMatrix();
  let b = null;
  for (const c of btn.hitArea || []) b = F.rectUnion(b, c.boundsWithTransform(F.matMul(m, c.matrix)));
  return F.rectValid(b) ? b : null;
}

// The on-screen button and a point that presses it: the hit area's centre if picking finds the button
// there, else the nearest such point on a 2 px grid (cached per button instance and re-checked).
function nextButton(env) {
  const root = env.root();
  for (const btn of buttons(root)) {
    const ok = (x, y) => x > 0 && y > 0 && x < W && y < H && root.mousePick(x * 20, y * 20, true) === btn;
    if (btn._rlPress && ok(...btn._rlPress)) return { btn, at: btn._rlPress };
    const b = hitBounds(btn);
    if (!b) continue;
    const cx = Math.round((b.xMin + b.xMax) / 40), cy = Math.round((b.yMin + b.yMax) / 40);
    let best = ok(cx, cy) ? [cx, cy] : null, bestD = Infinity;
    if (!best) {
      for (let y = Math.ceil(b.yMin / 20); y <= b.yMax / 20; y += 2) for (let x = Math.ceil(b.xMin / 20); x <= b.xMax / 20; x += 2) {
        const d = (x - cx) ** 2 + (y - cy) ** 2;
        if (d < bestD && ok(x, y)) { best = [x, y]; bestD = d; }
      }
    }
    if (best) { btn._rlPress = best; return { btn, at: best }; }
  }
  return null;
}

function act(env, a) {
  const n = a === 1 ? nextButton(env) : null;
  if (!n) { env.frame(WAIT_FRAMES); return; }
  env.click(...n.at);
}

// Scenes passed: stop frames the root timeline has gone past (it only moves forward until the last
// button sends it back to frame 1).
function passed(frame) {
  let k = 0;
  while (k < SCENES && frame > STOPS[k]) k++;
  return k;
}

// root frame, playing, stopped on a scene, pressable button + its point, scenes passed, scene one-hot
// (the scene the root timeline is in or stopped on), mouse.
const OBSERVATION_DIM = 7 + STOPS.length + 2;
function observe(env, o) {
  let i = 0;
  const root = env.root(), f = root.currentFrame, n = nextButton(env);
  const k = passed(f);
  o[i++] = f / LAST;
  o[i++] = +!!root.playing;
  o[i++] = +(!root.playing && STOPS.includes(f));
  o[i++] = +!!n;
  o[i++] = n ? n.at[0] / W : 0;
  o[i++] = n ? n.at[1] / H : 0;
  o[i++] = k / SCENES;
  for (let s = 0; s < STOPS.length; s++) o[i++] = +(s === (f >= LAST ? SCENES : k));
  o[i++] = env.mouseX / W;
  o[i++] = env.mouseY / H;
  if (i !== OBSERVATION_DIM) throw new Error(`lemonade observation size ${i} != ${OBSERVATION_DIM}`);
}

// Score: scene buttons passed, plus one when the last scene has stopped (14 = the whole story).
function status(env) {
  const root = env.root(), f = root.currentFrame;
  const ended = f === LAST && !root.playing;
  const score = passed(f) + (ended ? 1 : 0);
  return { score, ended, success: ended, progress: score / STOPS.length };
}

module.exports = {
  id: 'lemonade', swf: SWF, syncFrame: 2, FIELDS, STOPS, SCENES, nextButton, passed,
  actionNames: ACTION_NAMES, observationDim: OBSERVATION_DIM, start, act, observe, status,
};
