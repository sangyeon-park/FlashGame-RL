'use strict';
// Headless AVM1 player (forked from games/fancypants; version-aware, with mouse input). Each piece mirrors Ruffle cac5c99:
// display_object.rs / container.rs / movie_clip.rs (timeline), avm1/activation.rs (bytecode),
// avm1/object*.rs (properties), avm1/globals/* (builtins). No rendering or audio.
const { parseActions } = require('./avm1_parse.cjs');
const shapeGeom = require('./shape.cjs');
const V = require('./avm1_values.cjs');
const webMath = require('./libm.cjs');

const AVM_DEPTH_BIAS = 16384;
const AVM_MAX_DEPTH = 2130706428;
const AVM_MAX_REMOVE_DEPTH = 2130706416;
const fr = Math.fround;

function roundTiesEven(f) {
  const fl = Math.floor(f), diff = f - fl;
  if (diff < 0.5) return fl;
  if (diff > 0.5) return fl + 1;
  return fl % 2 === 0 ? fl : fl + 1;
}
function roundToI32(f) {
  if (!Number.isFinite(f)) return 0;
  if (f >= 2147483648) return -2147483648;
  if (f < -2147483648) return -2147483648;
  return roundTiesEven(f) | 0;
}
function twipsFromPixels(p) { return V.asI32(p * 20); }

// ---------------------------------------------------------------- matrices (f32 + twips)
function mat(a, b, c, d, tx, ty) { return { a, b, c, d, tx, ty }; }
const IDENTITY = () => mat(1, 0, 0, 1, 0, 0);
function matMul(s, r) {
  const rtx = fr(r.tx), rty = fr(r.ty);
  return mat(
    fr(fr(s.a * r.a) + fr(s.c * r.b)), fr(fr(s.b * r.a) + fr(s.d * r.b)),
    fr(fr(s.a * r.c) + fr(s.c * r.d)), fr(fr(s.b * r.c) + fr(s.d * r.d)),
    (roundToI32(fr(fr(s.a * rtx) + fr(s.c * rty))) + s.tx) | 0,
    (roundToI32(fr(fr(s.b * rtx) + fr(s.d * rty))) + s.ty) | 0);
}
function matPoint(s, x, y) {
  x = fr(x); y = fr(y);
  return [(roundToI32(fr(fr(s.a * x) + fr(s.c * y))) + s.tx) | 0,
          (roundToI32(fr(fr(s.b * x) + fr(s.d * y))) + s.ty) | 0];
}
function matInverse(s) {
  const tx = fr(s.tx), ty = fr(s.ty);
  const det = fr(fr(s.a * s.d) - fr(s.b * s.c));
  if (Math.abs(det) > 1.1920929e-7) {
    return mat(fr(s.d / det), fr(s.b / -det), fr(s.c / -det), fr(s.a / det),
      roundToI32(fr(fr(fr(s.d * tx) - fr(s.c * ty)) / -det)),
      roundToI32(fr(fr(fr(s.b * tx) - fr(s.a * ty)) / det)));
  }
  return null;
}
function rectContains(r, x, y) { return rectValid(r) && x >= r.xMin && x <= r.xMax && y >= r.yMin && y <= r.yMax; }
// HitTestOptions bits (display_object.rs).
const HIT_SKIP_MASK = 1, HIT_SKIP_INVISIBLE = 2, HIT_SKIP_CHILDREN = 4;
function rectValid(r) { return !!r && r.xMin !== 0x7ffffff; }
function matRect(s, r) {
  if (!rectValid(r)) return null;
  const p = [matPoint(s, r.xMin, r.yMin), matPoint(s, r.xMin, r.yMax), matPoint(s, r.xMax, r.yMin), matPoint(s, r.xMax, r.yMax)];
  return { xMin: Math.min(...p.map(q => q[0])), xMax: Math.max(...p.map(q => q[0])),
           yMin: Math.min(...p.map(q => q[1])), yMax: Math.max(...p.map(q => q[1])) };
}
function rectUnion(a, b) {
  if (!rectValid(a)) return b;
  if (!rectValid(b)) return a;
  return { xMin: Math.min(a.xMin, b.xMin), xMax: Math.max(a.xMax, b.xMax), yMin: Math.min(a.yMin, b.yMin), yMax: Math.max(a.yMax, b.yMax) };
}
function matEq(a, b) { return a.a === b.a && a.b === b.b && a.c === b.c && a.d === b.d && a.tx === b.tx && a.ty === b.ty; }
function cxEq(a, b) { for (const k of ['rm', 'gm', 'bm', 'am', 'ra', 'ga', 'ba', 'aa']) if (a[k] !== b[k]) return false; return true; }
const DEFAULT_CX = () => ({ rm: 256, gm: 256, bm: 256, am: 256, ra: 0, ga: 0, ba: 0, aa: 0 });

// ---------------------------------------------------------------- objects
// SWF6 names are case-insensitive, SWF7+ names are case-sensitive (Ruffle Avm1::is_case_sensitive).
// Frame labels, export names and display properties fold case in every version (lcAlways).
const STR = require('./strings.cjs');
let CASE_SENSITIVE = false;
function setCaseSensitive(v) { CASE_SENSITIVE = !!v; }
function lc(s) { return CASE_SENSITIVE ? s : lcAlways(s); }
const LC = new Map();
function lcAlways(s) {
  let v = LC.get(s);
  if (v === undefined) { v = STR.swfToLower(s); if (LC.size < 200000) LC.set(s, v); }
  return v;
}
// Stored or virtual (getter/setter from addProperty) property, as property.rs Property.
class Prop { constructor(name, value, attrs) { this.name = name; this.value = value; this.attrs = attrs; this.getter = null; this.setter = null; } }
// MovieClip.isButtonMode() looks up seven handler names on every mouse pick. Its result can only
// change when a property with one of these names is set or deleted somewhere (or a display object
// takes such a name, which disables the cache), so it is cached against this generation counter.
const BUTTON_METHOD_NAMES = new Set(['ondragover', 'ondragout', 'onpress', 'onrelease', 'onreleaseoutside', 'onrollout', 'onrollover']);
const BUTTON_GEN = { gen: 1, noCache: false };
function isButtonMethodName(name) {
  if (typeof name !== 'string' || name.length < 7) return false;
  const a = name.charCodeAt(0) | 32, b = name.charCodeAt(1) | 32;
  return a === 111 && b === 110 && BUTTON_METHOD_NAMES.has(name.toLowerCase());
}
// Every property key and display object name ever created (lower case). Event methods such as
// onEnterFrame / onMouseMove are queued for every clip; when no object ever had a property or child
// of that name, the lookup must fail, so the call is skipped (player.cjs runActions).
const NAMES_SEEN = new Set();
// Event methods skipped at queue time because their name was never defined (player.cjs queueAction).
// If such a name gets defined before the queue drains, the skipped call might have run: refuse to
// continue rather than diverge from Ruffle.
const SKIPPED_METHODS = new Set();
function seeName(name) {
  const l = lcAlways(name);
  if (!NAMES_SEEN.has(l)) {
    if (SKIPPED_METHODS.has(l)) throw new Error(`event method ${name} was defined while its queued calls were skipped (not ported)`);
    NAMES_SEEN.add(l);
  }
}
function touchName(name) {
  if (isButtonMethodName(name)) BUTTON_GEN.gen++;
  if (typeof name === 'string') seeName(name);
}
function nameMaybeDefined(name) { return name.charCodeAt(0) === 95 || NAMES_SEEN.has(lcAlways(name)); }
const DONT_ENUM = 1, DONT_DELETE = 2, READ_ONLY = 4;

class AvmObject {
  constructor(proto, native) {
    this.proto = proto === undefined ? null : proto;
    // Object::new(Some(proto)) defines `__proto__`; a bare object (no prototype) has none.
    this.protoDefined = this.proto !== null;
    this.props = new Map();
    this.native = native || null; // {kind, ...}
  }
  getOwn(name) { return this.props.get(lc(name)); }
  defineValue(name, value, attrs = 0) {
    touchName(name);
    const key = lc(name);
    const p = this.props.get(key);
    if (p) { p.value = value; p.attrs = attrs; } else this.props.set(key, new Prop(name, value, attrs));
  }
  get dobj() { return this.native && this.native.dobj; }
}

class ClipRef {
  constructor(path, cached) { this.path = path; this.cached = cached; this.segments = null; }
}

class AvmFunction {
  constructor(o) { Object.assign(this, o); }
}

// ---------------------------------------------------------------- display objects
let nextUid = 1;
const PATHS = { gen: 1 };
function bumpPaths() { PATHS.gen++; }
class DisplayObject {
  constructor(player, character) {
    this.player = player;
    this.uid = nextUid++;
    this.character = character;
    this.id = character ? character.id : 0;
    this.parent = null;
    this.depth = 0;
    this.name = null;
    this.lname = null;
    this.matrix = IDENTITY();
    this.cx = DEFAULT_CX();
    this.ratio = 0;
    this.clipDepth = 0;
    this.scaleRotCached = false;
    this.rotationDeg = 0; this.scaleXPct = 100; this.scaleYPct = 100; this.skew = 0;
    this.transformedByScript = false;
    this.placedByScript = false;
    this.instantiatedByTimeline = false;
    this.placeFrame = 0;
    this.removed = false;
    this.pendingRemoval = false;
    this.hasExplicitName = false;
    this.obj = null;
  }
  isClip() { return false; }
  isInteractive() { return false; }
  setName(n) {
    bumpPaths();
    const p = this.parent;
    if (p && p.nameIndex) p.indexRemove(this);
    this.name = n;
    this.lname = n === null ? null : lc(n);
    if (isButtonMethodName(n)) BUTTON_GEN.noCache = true;
    if (typeof n === 'string') seeName(n);
    if (p && p.nameIndex) p.indexAdd(this);
  }
  setMatrix(m) { this.matrix = { ...m }; this.scaleRotCached = false; }
  cacheScaleRotation() {
    if (!this.scaleRotCached) {
      const { a, b, c, d } = this.matrix;
      const rx = webMath.atan2(b, a), ry = webMath.atan2(-c, d);
      this.rotationDeg = rx * 57.29577951308232;
      this.scaleXPct = Math.sqrt(a * a + b * b) * 100;
      this.scaleYPct = Math.sqrt(c * c + d * d) * 100;
      this.skew = ry - rx;
      // display_object.rs set_scale_rotation_cached: SWF4 recomputes from the matrix on every read.
      this.scaleRotCached = this.player.swf.version >= 5;
    }
  }
  rotation() { this.cacheScaleRotation(); return this.rotationDeg; }
  setRotation(deg) {
    this.transformedByScript = true;
    this.cacheScaleRotation();
    this.rotationDeg = deg;
    const rad = deg * 0.017453292519943295;
    if (Number.isNaN(rad)) return;
    const cx = webMath.cos(rad), sx = webMath.sin(rad);
    const cy = webMath.cos(rad + this.skew), sy = webMath.sin(rad + this.skew);
    const ux = this.scaleXPct / 100, uy = this.scaleYPct / 100;
    this.matrix.a = fr(ux * cx); this.matrix.b = fr(ux * sx);
    this.matrix.c = fr(uy * -sy); this.matrix.d = fr(uy * cy);
  }
  scaleX() { this.cacheScaleRotation(); return this.scaleXPct; }
  scaleY() { this.cacheScaleRotation(); return this.scaleYPct; }
  setScaleX(v) {
    this.transformedByScript = true;
    this.cacheScaleRotation();
    this.scaleXPct = v;
    if (Number.isNaN(v)) v = 0;
    let rot = this.rotationDeg * 0.017453292519943295;
    if (Number.isNaN(rot)) rot = 0;
    this.matrix.a = fr(webMath.cos(rot) * (v / 100));
    this.matrix.b = fr(webMath.sin(rot) * (v / 100));
  }
  setScaleY(v) {
    this.transformedByScript = true;
    this.cacheScaleRotation();
    this.scaleYPct = v;
    if (Number.isNaN(v)) v = 0;
    let rot = this.rotationDeg * 0.017453292519943295;
    if (Number.isNaN(rot)) rot = 0;
    this.matrix.c = fr(-webMath.sin(rot + this.skew) * (v / 100));
    this.matrix.d = fr(webMath.cos(rot + this.skew) * (v / 100));
  }
  setX(tw) { this.matrix.tx = tw; this.transformedByScript = true; }
  setY(tw) { this.matrix.ty = tw; this.transformedByScript = true; }
  selfBounds() { return null; }
  boundsWithTransform(m) {
    let b = matRect(m, this.selfBounds());
    if (this.renderList) for (const child of this.renderList) b = rectUnion(b, child.boundsWithTransform(matMul(m, child.matrix)));
    return b;
  }
  localBounds() { return this.boundsWithTransform(this.matrix); }
  width() { const b = this.localBounds(); return rectValid(b) ? (b.xMax - b.xMin) / 20 : 0; }
  height() { const b = this.localBounds(); return rectValid(b) ? (b.yMax - b.yMin) / 20 : 0; }
  localToGlobalMatrix() {
    let m = { ...this.matrix };
    for (let node = this.parent; node; node = node.parent) m = matMul(node.matrix, m);
    return m;
  }
  // Whether local_to_global_matrix() is invertible. When every matrix up the chain has an identity
  // 2x2 part the f32 product is exactly the identity (determinant 1), so the product is skipped.
  globalInvertible() {
    for (let n = this; n; n = n.parent) {
      const m = n.matrix;
      if (m.a !== 1 || m.d !== 1 || m.b !== 0 || m.c !== 0) return !!matInverse(this.localToGlobalMatrix());
    }
    return true;
  }
  // display_object.rs world_bounds(BoundsMode::Engine) / hit_test_bounds / hit_test_shape (default).
  worldBounds() { return this.boundsWithTransform(this.localToGlobalMatrix()); }
  hitTestBounds(px, py) { return rectContains(this.worldBounds(), px, py); }
  hitTestShape(px, py, options) {
    return (!(options & HIT_SKIP_INVISIBLE) || this.visible !== false) && this.hitTestBounds(px, py);
  }
  applyPlaceObject(p) {
    if (!this.transformedByScript) {
      if (p.matrix) this.setMatrix(p.matrix);
      if (p.cxform) this.cx = { ...p.cxform };
      if (p.ratio !== undefined) this.setRatio(p.ratio);
    }
  }
  setRatio(r) { this.ratio = r; }
  replaceWith(id) { /* graphics swap their character */ }
  avm1Root() { let o = this; while (o.parent && !o.isLevel) o = o.parent; return o; }
  // Paths are cached until any display object is renamed or reparented (bumpPaths).
  path() {
    if (this.pathGen === PATHS.gen) return this.cachedPath;
    let p;
    if (this.isLevel) p = '_level' + this.levelId;
    else p = (this.parent ? this.parent.path() : '') + '.' + (this.name || '');
    this.cachedPath = p;
    this.pathGen = PATHS.gen;
    return p;
  }
  postInstantiation() {}
  avm1Unload() { this.removed = true; }
  runFrameAvm1() {}
}

class Graphic extends DisplayObject {
  selfBounds() {
    const c = this.character;
    if (c.type === 'morph') return c.start;
    return c.bounds;
  }
  hitTestShape(px, py, options) {
    if ((options & HIT_SKIP_INVISIBLE) && this.visible === false) return false;
    const g2l = matInverse(this.localToGlobalMatrix());
    if (!rectContains(this.worldBounds(), px, py)) return false;
    if (!g2l) return false;
    const c = this.character;
    if (c.type === 'text') return this.hitTestText(c, px, py, g2l);
    if (c.type !== 'shape') throw new Error('hit test on ' + c.type + ' ' + c.id + ' is not ported');
    if (!c.geometry) c.geometry = shapeGeom.parseShape(c.body, c.version);
    const [lx, ly] = matPoint(g2l, px, py);
    return shapeGeom.shapeHitTest(c.geometry, lx, ly, g2l);
  }
  // text.rs hit_test_shape: glyph by glyph in text space (after the bounds check).
  hitTestText(c, px, py, g2l) {
    if (c.advanced) return true;
    const tinv = matInverse(c.matrix);
    if (!tinv) return false;
    let [x, y] = matPoint(matMul(tinv, g2l), px, py);
    let fontId = 0, height = 0;
    const gm = mat(1, 0, 0, 1, 0, 0);
    const chars = (this.character.lib || this.player.swf).characters;
    for (const block of c.records) {
      if (block.x !== null) gm.tx = block.x;
      if (block.y !== null) gm.ty = block.y;
      if (block.fontId !== null) fontId = block.fontId;
      if (block.height !== null) height = block.height;
      const font = chars[fontId];
      if (!font || font.type !== 'font') continue;
      const scale = fr(height / font.scale);
      gm.a = scale; gm.d = scale;
      for (const g of block.glyphs) {
        const glyph = font.glyphs[g.index];
        if (!glyph) continue;
        const inv = matInverse(gm);
        if (!inv) return false;
        const [gx, gy] = matPoint(inv, x, y);
        if (!glyph.geometry) glyph.geometry = shapeGeom.parseGlyph(font.body, glyph.pos);
        const gb = glyph.bounds && (glyph.bounds.xMin !== glyph.bounds.xMax || glyph.bounds.yMin !== glyph.bounds.yMax) ? glyph.bounds : glyph.geometry.calcBounds;
        if (gb && gx >= gb.xMin && gx <= gb.xMax && gy >= gb.yMin && gy <= gb.yMax && shapeGeom.shapeHitTest(glyph.geometry, gx, gy, g2l)) return true;
        gm.tx = (gm.tx + g.advance) | 0;
      }
    }
    return false;
  }
  replaceWith(id) {
    const c = (this.character.lib || this.player.swf).characters[id];
    if (c && (c.type === 'shape' || c.type === 'morph' || c.type === 'text')) { this.character = c; this.id = id; }
  }
}

// HitTestOptions::MOUSE_PICK
const HIT_MOUSE_PICK = HIT_SKIP_MASK | HIT_SKIP_INVISIBLE;

class EditText extends DisplayObject {
  selfBounds() { return this.character.bounds; }
  postInstantiation() {
    this.player.setDefaultInstanceName(this);
    this.obj = new AvmObject(this.player.protos.textField || this.player.protos.object, { kind: 'edittext', dobj: this });
  }
  isInteractive() { return true; }
  // edit_text.rs: NO_SELECT flag (DefineEditText 0x0010).
  isSelectable() { return !(this.character.flags & 0x0010); }
  mousePick(px, py) {
    // Links (HTML text) are not modelled: is_link_at is false for plain text.
    if (this.visible !== false && this.isSelectable() && this.hitTestShape(px, py, HIT_MOUSE_PICK)) return this;
    return null;
  }
  filterClipEvent(ev) { return ev === 'press' || ev === 'mouseMove'; }
  clipEventDispatch(ev) { return ev === 'press'; }
}

// avm1_button.rs: the children of the current state (up/over/down) plus separate hit-area children.
const BUTTON_STATE_BIT = { up: 1, over: 2, down: 4 };
// swf::ButtonActionCondition bits for each targeted mouse event, with the state it leads to.
const BUTTON_EVENT = {
  dragOut: ['over', 1 << 4], dragOver: ['down', 1 << 5], press: ['down', 1 << 2], release: ['over', 1 << 3],
  releaseOutside: ['up', 1 << 6], rollOut: ['up', 1 << 1], rollOver: ['over', 1 << 0],
};
const EVENT_METHOD = {
  dragOut: 'onDragOut', dragOver: 'onDragOver', press: 'onPress', release: 'onRelease', releaseOutside: 'onReleaseOutside',
  rollOut: 'onRollOut', rollOver: 'onRollOver', mouseDown: 'onMouseDown', mouseUp: 'onMouseUp', mouseMove: 'onMouseMove',
};
class Button extends DisplayObject {
  constructor(player, character) {
    super(player, character);
    this.renderList = [];
    this.depthList = new Map();
    this.nameIndex = new Map();
    this.hasPendingRemovals = false;
    this.state = 'up';
    this.hitArea = [];
    this.initialized = false;
  }
  isInteractive() { return true; }
  postInstantiation() {
    const p = this.player;
    p.setDefaultInstanceName(this);
    if (!this.obj) this.obj = new AvmObject(p.protos.button || p.protos.object, { kind: 'button', dobj: this });
    if (!this.initialized) {
      this.setState('up');
      this.initialized = true;
      const fresh = [];
      for (const rec of this.character.records) {
        if (!(rec.states & 8)) continue;
        const ch = p.instantiateById(rec.id, this.character.lib || p.swf);
        if (!ch) continue;
        ch.setMatrix(rec.matrix); ch.parent = this; bumpPaths(); ch.depth = rec.depth;
        fresh.push(ch);
      }
      const hit = new Map();
      for (const ch of fresh) { ch.postInstantiation(null, 'movie', false); hit.set(ch.depth, ch); }
      this.hitArea = [...hit.keys()].sort((a, b) => a - b).map(d => hit.get(d));
    }
  }
  // set_state: keep children present in both states, create new ones, remove the rest.
  setState(state) {
    const removed = new Set(this.renderList.map(o => o.depth));
    this.state = state;
    const bit = BUTTON_STATE_BIT[state];
    const fresh = [];
    for (const rec of this.character.records) {
      if (!(rec.states & bit)) continue;
      removed.delete(rec.depth);
      let child = this.childByDepth(rec.depth);
      if (!(child && child.id === rec.id)) {
        child = this.player.instantiateById(rec.id, this.character.lib || this.player.swf);
        if (!child) continue;
        child.parent = this; bumpPaths(); child.depth = rec.depth;
        fresh.push([child, rec.depth]);
      }
      child.setMatrix(rec.matrix);
      child.cx = { ...rec.cxform };
    }
    for (const depth of removed) { const c = this.childByDepth(depth); if (c) this.removeChild(c); }
    for (const [child, depth] of fresh) {
      child.postInstantiation(null, 'movie', false);
      if (child.isClip()) child.runFrameAvm1();
      this.replaceAtDepth(child, depth);
    }
  }
  hitTestShape(px, py, options) {
    for (const child of this.renderList) if (child.hitTestShape(px, py, options)) return true;
    return false;
  }
  avm1Unload() { for (const child of this.renderList) child.avm1Unload(); this.removed = true; }
  enabled() {
    if (!this.obj) return false;
    const vm = this.player.vm;
    const v = vm.getProp(this.obj, 'enabled');
    return v === undefined ? true : vm.toBool(v);
  }
  mousePick(px, py, requireButtonMode) {
    if (this.visible === false) return null;
    for (let i = this.renderList.length - 1; i >= 0; i--) {
      const c = this.renderList[i];
      if (c.isInteractive && c.isInteractive()) { const r = c.mousePick(px, py, requireButtonMode); if (r) return r; }
    }
    for (const c of this.hitArea) if (c.hitTestShape(px, py, HIT_MOUSE_PICK)) return this;
    return null;
  }
  filterClipEvent() { return !(this.visible === false && this.state === 'up'); }
  clipEventDispatch(ev) {
    const p = this.player;
    const enabled = this.enabled();
    const e = BUTTON_EVENT[ev];
    if (!e) return false;
    const [newState, condition] = e;
    let update, next;
    if (enabled) {
      if (this.parent) {
        for (const act of this.character.conds) {
          if (act.cond & 0x1ff & condition) p.queueAction(this.parent, { type: 'normal', code: act.actions }, 2);
        }
      }
      if (p.vm.shouldFireEventHandlers(this) && EVENT_METHOD[ev]) {
        p.queueAction(this, { type: 'method', object: this.obj, name: EVENT_METHOD[ev] }, 2);
      }
      update = this.state !== newState; next = newState;
    } else {
      if (p.mouse.hovered === this) p.mouse.hovered = null;
      if (p.mouse.pressed === this) p.mouse.pressed = null;
      update = newState !== 'over'; next = 'up';
    }
    if (update) this.setState(next);
    return false;
  }
}

module.exports = { swfToLower: STR.swfToLower, swfToUpper: STR.swfToUpper, bumpPaths, lc, lcAlways, setCaseSensitive, AVM_DEPTH_BIAS, AVM_MAX_DEPTH, AVM_MAX_REMOVE_DEPTH, roundToI32, twipsFromPixels, mat, IDENTITY,
  matMul, matPoint, matInverse, matRect, rectUnion, rectValid, rectContains, matEq,
  HIT_SKIP_MASK, HIT_SKIP_INVISIBLE, HIT_SKIP_CHILDREN, HIT_MOUSE_PICK, EVENT_METHOD, cxEq, DEFAULT_CX,
  AvmObject, ClipRef, AvmFunction, Prop, DONT_ENUM, DONT_DELETE, READ_ONLY, BUTTON_GEN, touchName, nameMaybeDefined, SKIPPED_METHODS,
  DisplayObject, Graphic, EditText, Button };
