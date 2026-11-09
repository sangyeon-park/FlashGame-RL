'use strict';
// Headless AVM1 player (forked from games/dadnme for SWF8 Fancy Pants). Each piece mirrors Ruffle cac5c99:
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
let CASE_SENSITIVE = false;
function setCaseSensitive(v) { CASE_SENSITIVE = !!v; }
function lc(s) { return CASE_SENSITIVE ? s : lcAlways(s); }
const LC = new Map();
function lcAlways(s) {
  let v = LC.get(s);
  if (v === undefined) { v = s.toLowerCase(); if (LC.size < 200000) LC.set(s, v); }
  return v;
}
class Prop { constructor(name, value, attrs) { this.name = name; this.value = value; this.attrs = attrs; } }
const DONT_ENUM = 1, DONT_DELETE = 2, READ_ONLY = 4;

class AvmObject {
  constructor(proto, native) {
    this.proto = proto === undefined ? null : proto;
    this.props = new Map();
    this.native = native || null; // {kind, ...}
  }
  getOwn(name) { return this.props.get(lc(name)); }
  defineValue(name, value, attrs = 0) {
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
  setName(n) {
    bumpPaths();
    const p = this.parent;
    if (p && p.nameIndex) p.indexRemove(this);
    this.name = n;
    this.lname = n === null ? null : lc(n);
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
      this.scaleRotCached = true;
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
    if (c.type !== 'shape') throw new Error('hit test on ' + c.type + ' ' + c.id + ' is not ported');
    if (!c.geometry) c.geometry = shapeGeom.parseShape(c.body, c.version);
    const [lx, ly] = matPoint(g2l, px, py);
    return shapeGeom.shapeHitTest(c.geometry, lx, ly, g2l);
  }
  replaceWith(id) {
    const c = this.player.swf.characters[id];
    if (c && (c.type === 'shape' || c.type === 'morph' || c.type === 'text')) { this.character = c; this.id = id; }
  }
}

class EditText extends DisplayObject {
  selfBounds() { return this.character.bounds; }
  postInstantiation() {
    this.player.setDefaultInstanceName(this);
    this.obj = new AvmObject(this.player.protos.textField || this.player.protos.object, { kind: 'edittext', dobj: this });
  }
}

class Button extends DisplayObject {
  constructor(player, character) {
    super(player, character);
    this.renderList = [];
  }
  postInstantiation() {
    this.player.setDefaultInstanceName(this);
    this.obj = new AvmObject(this.player.protos.button || this.player.protos.object, { kind: 'button', dobj: this });
    // Up state children (Ruffle builds the current state's children for bounds).
    for (const rec of this.character.records) {
      if (!(rec.states & 1)) continue;
      const ch = this.player.instantiateById(rec.id);
      if (!ch) continue;
      ch.parent = this; bumpPaths(); ch.depth = rec.depth; ch.setMatrix(rec.matrix);
      ch.postInstantiation();
      this.renderList.push(ch);
    }
    this.renderList.sort((a, b) => a.depth - b.depth);
  }
  hitTestShape(px, py, options) {
    for (const child of this.renderList) if (child.hitTestShape(px, py, options)) return true;
    return false;
  }
}

module.exports = { bumpPaths, lc, lcAlways, setCaseSensitive, AVM_DEPTH_BIAS, AVM_MAX_DEPTH, AVM_MAX_REMOVE_DEPTH, roundToI32, twipsFromPixels, mat, IDENTITY,
  matMul, matPoint, matInverse, matRect, rectUnion, rectValid, rectContains, matEq,
  HIT_SKIP_MASK, HIT_SKIP_INVISIBLE, HIT_SKIP_CHILDREN, cxEq, DEFAULT_CX,
  AvmObject, ClipRef, AvmFunction, Prop, DONT_ENUM, DONT_DELETE, READ_ONLY,
  DisplayObject, Graphic, EditText, Button };
