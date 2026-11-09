// Display objects, f32 matrices with twips rounding, bounds, child lists and the AVM1 timeline.
// Port of flash.cjs (DisplayObject/Graphic/Button) and movieclip.cjs.
#pragma once
#include "objects.h"

#define AVM_DEPTH_BIAS 16384
#define AVM_MAX_DEPTH 2130706428
#define AVM_MAX_REMOVE_DEPTH 2130706416
#define EV_LOAD 1
#define EV_ENTER_FRAME 2
#define EV_UNLOAD 4
#define EV_INITIALIZE (1 << 9)
#define EV_CONSTRUCT (1 << 18)

struct Mat { float a, b, c, d; i32 tx, ty; };
struct Rect { i32 xMin, xMax, yMin, yMax; bool valid; };
HDI Mat matOf(DObj *d) { Mat m; m.a = d->a; m.b = d->b; m.c = d->c; m.d = d->d; m.tx = d->tx; m.ty = d->ty; return m; }
HD Mat matMul(Mat s, Mat r) {
  float rtx = (float)r.tx, rty = (float)r.ty;
  Mat o;
  o.a = s.a * r.a + s.c * r.b; o.b = s.b * r.a + s.d * r.b;
  o.c = s.a * r.c + s.c * r.d; o.d = s.b * r.c + s.d * r.d;
  o.tx = (i32)((u32)roundToI32(s.a * rtx + s.c * rty) + (u32)s.tx);
  o.ty = (i32)((u32)roundToI32(s.b * rtx + s.d * rty) + (u32)s.ty);
  return o;
}
HD void matPoint(Mat s, i32 x, i32 y, i32 *ox, i32 *oy) {
  float fx = (float)x, fy = (float)y;
  *ox = (i32)((u32)roundToI32(s.a * fx + s.c * fy) + (u32)s.tx);
  *oy = (i32)((u32)roundToI32(s.b * fx + s.d * fy) + (u32)s.ty);
}
HD bool matInverse(Mat s, Mat *o) {
  float tx = (float)s.tx, ty = (float)s.ty;
  float det = s.a * s.d - s.b * s.c;
  if (fabsf(det) > 1.1920929e-7f) {
    o->a = s.d / det; o->b = s.b / -det; o->c = s.c / -det; o->d = s.a / det;
    o->tx = roundToI32((s.d * tx - s.c * ty) / -det);
    o->ty = roundToI32((s.b * tx - s.a * ty) / det);
    return true;
  }
  return false;
}
HD Rect matRect(Mat s, Rect r) {
  Rect o; o.valid = false;
  if (!r.valid || r.xMin > r.xMax || r.yMin > r.yMax) return o;
  i32 px[4], py[4];
  matPoint(s, r.xMin, r.yMin, &px[0], &py[0]); matPoint(s, r.xMin, r.yMax, &px[1], &py[1]);
  matPoint(s, r.xMax, r.yMin, &px[2], &py[2]); matPoint(s, r.xMax, r.yMax, &px[3], &py[3]);
  o.xMin = o.xMax = px[0]; o.yMin = o.yMax = py[0];
  for (int i = 1; i < 4; i++) {
    if (px[i] < o.xMin) o.xMin = px[i]; if (px[i] > o.xMax) o.xMax = px[i];
    if (py[i] < o.yMin) o.yMin = py[i]; if (py[i] > o.yMax) o.yMax = py[i];
  }
  o.valid = true;
  return o;
}
HD Rect rectUnion(Rect a, Rect b) {
  bool av = a.valid && a.xMin <= a.xMax && a.yMin <= a.yMax, bv = b.valid && b.xMin <= b.xMax && b.yMin <= b.yMax;
  if (!av) return b;
  if (!bv) return a;
  Rect o; o.valid = true;
  o.xMin = a.xMin < b.xMin ? a.xMin : b.xMin; o.xMax = a.xMax > b.xMax ? a.xMax : b.xMax;
  o.yMin = a.yMin < b.yMin ? a.yMin : b.yMin; o.yMax = a.yMax > b.yMax ? a.yMax : b.yMax;
  return o;
}

HDI const i32 *charRow(Env *e, i32 id) { return e->P->sec[S_CHARS] + id * CHAR_STRIDE; }
HDI const i32 *spriteRow(Env *e, i32 s) { return e->P->sec[S_SPRITES] + s * SPRITE_STRIDE; }
HDI i32 spriteFrames(Env *e, i32 s) { return spriteRow(e, s)[2]; }
HDI const i32 *frameTags(Env *e, i32 s, i32 f, i32 *n) {
  const i32 *fr = e->P->sec[S_FRAMES] + (spriteRow(e, s)[1] + f) * 2;
  *n = fr[1];
  return e->P->sec[S_TAGS] + fr[0] * TAG_STRIDE;
}

// ------------------------------------------------------------------------------------------- objects
HD i32 newDobj(Env *e, i32 kind, i32 charId) {
  i32 id;
  if (e->freeDobj >= 0) { id = e->freeDobj; e->freeDobj = e->dobjs[id].freeNext; }
  else { if (e->nDobjs >= e->cap.dobjs) { fail(e, 8, e->nDobjs); return 0; } id = e->nDobjs++; }
  DObj *d = &e->dobjs[id];
  u8 *raw = (u8 *)d; for (unsigned i = 0; i < sizeof(DObj); i++) raw[i] = 0;
  d->kind = kind; d->charId = charId; d->sprite = -1; d->uid = ++e->uidCounter;
  d->parent = -1; d->name = -1; d->lname = -1; d->obj = -1;
  d->a = 1; d->d = 1;
  d->cx[0] = d->cx[1] = d->cx[2] = d->cx[3] = 256;
  d->scaleXPct = 100; d->scaleYPct = 100; d->alpha = 1; d->visible = 1;
  d->playing = 1; d->nextExec = -1;
  d->render = d->depthArr = -1;
  d->pathStr = -1; d->ref = -1; d->freeNext = -1;
  d->clipActionsFirst = 0; d->clipActionsCount = 0;
  if (kind == DK_CLIP && charId >= 0) d->sprite = charRow(e, charId)[1];
  e->liveDobjs++;
  return id;
}
HDI DObj *D(Env *e, i32 id) { return &e->dobjs[id]; }
HDI bool isClip(Env *e, i32 id) { return e->dobjs[id].kind == DK_CLIP; }

HD void cacheScaleRotation(Env *e, DObj *d) {
  if (!d->scaleRotCached) {
    double a = d->a, b = d->b, c = d->c, dd = d->d;
    double rx = lm::atan2_(b, a), ry = lm::atan2_(-c, dd);
    d->rotationDeg = rx * 57.29577951308232;
    d->scaleXPct = sqrt(a * a + b * b) * 100;
    d->scaleYPct = sqrt(c * c + dd * dd) * 100;
    d->skew = ry - rx;
    d->scaleRotCached = 1;
  }
}
HD void setRotation(Env *e, DObj *d, double deg) {
  d->transformedByScript = 1;
  cacheScaleRotation(e, d);
  d->rotationDeg = deg;
  double rad = deg * 0.017453292519943295;
  if (isNaN(rad)) return;
  bool ok = true;
  double cx = lm::cos_(rad, &ok), sx = lm::sin_(rad, &ok);
  double cy = lm::cos_(rad + d->skew, &ok), sy = lm::sin_(rad + d->skew, &ok);
  if (!ok) fail(e, 20, 0);
  double ux = d->scaleXPct / 100, uy = d->scaleYPct / 100;
  d->a = (float)(ux * cx); d->b = (float)(ux * sx); d->c = (float)(uy * -sy); d->d = (float)(uy * cy);
}
HD void setScaleX(Env *e, DObj *d, double v) {
  d->transformedByScript = 1;
  cacheScaleRotation(e, d);
  d->scaleXPct = v;
  if (isNaN(v)) v = 0;
  double rot = d->rotationDeg * 0.017453292519943295;
  if (isNaN(rot)) rot = 0;
  bool ok = true;
  d->a = (float)(lm::cos_(rot, &ok) * (v / 100));
  d->b = (float)(lm::sin_(rot, &ok) * (v / 100));
  if (!ok) fail(e, 20, 1);
}
HD void setScaleY(Env *e, DObj *d, double v) {
  d->transformedByScript = 1;
  cacheScaleRotation(e, d);
  d->scaleYPct = v;
  if (isNaN(v)) v = 0;
  double rot = d->rotationDeg * 0.017453292519943295;
  if (isNaN(rot)) rot = 0;
  bool ok = true;
  d->c = (float)(-lm::sin_(rot + d->skew, &ok) * (v / 100));
  d->d = (float)(lm::cos_(rot + d->skew, &ok) * (v / 100));
  if (!ok) fail(e, 20, 2);
}
HD Rect selfBounds(Env *e, DObj *d) {
  Rect r; r.valid = false;
  if (d->kind == DK_GRAPHIC || d->kind == DK_EDITTEXT) {
    const i32 *c = charRow(e, d->charId);
    if (c[0] == CH_SHAPE || c[0] == CH_MORPH || c[0] == CH_TEXT || c[0] == CH_EDITTEXT) {
      r.xMin = c[1]; r.xMax = c[2]; r.yMin = c[3]; r.yMax = c[4]; r.valid = true;
    }
  }
  return r;
}
HD Rect boundsWithTransform(Env *e, i32 id, Mat m) {
  DObj *d = D(e, id);
  Rect b = matRect(m, selfBounds(e, d));
  if (d->render >= 0) {
    for (i32 i = 0; i < d->renderCount; i++) {
      i32 c = e->ints[d->render + i];
      b = rectUnion(b, boundsWithTransform(e, c, matMul(m, matOf(D(e, c)))));
    }
  }
  return b;
}
HD double widthOf(Env *e, i32 id) { Rect b = boundsWithTransform(e, id, matOf(D(e, id))); return (b.valid && b.xMin <= b.xMax && b.yMin <= b.yMax) ? (b.xMax - b.xMin) / 20.0 : 0; }
HD double heightOf(Env *e, i32 id) { Rect b = boundsWithTransform(e, id, matOf(D(e, id))); return (b.valid && b.xMin <= b.xMax && b.yMin <= b.yMax) ? (b.yMax - b.yMin) / 20.0 : 0; }
HD Mat localToGlobalMatrix(Env *e, i32 id) {
  Mat m = matOf(D(e, id));
  for (i32 n = D(e, id)->parent; n >= 0; n = D(e, n)->parent) m = matMul(matOf(D(e, n)), m);
  return m;
}
HD i32 avm1Root(Env *e, i32 id) { while (D(e, id)->parent >= 0 && !D(e, id)->isLevel) id = D(e, id)->parent; return id; }

// ------------------------------------------------------------------------------------------- child lists
HD void listInsert(Env *e, i32 *off, i32 *count, i32 *cap, i32 pos, i32 value) {
  if (*off < 0 || *count + 1 > *cap) {
    i32 ncap = *cap ? *cap * 2 : 4, cls;
    while (ncap < *count + 1) ncap *= 2;
    i32 n = allocInts(e, ncap, &cls);
    ncap = 4 << cls;
    for (i32 i = 0; i < *count; i++) e->ints[n + i] = e->ints[*off + i];
    if (*off >= 0) freeInts(e, *off, *cap);
    *off = n; *cap = ncap;
  }
  for (i32 i = *count; i > pos; i--) e->ints[*off + i] = e->ints[*off + i - 1];
  e->ints[*off + pos] = value;
  (*count)++;
}
HD void listRemoveAt(Env *e, i32 off, i32 *count, i32 pos) {
  for (i32 i = pos; i + 1 < *count; i++) e->ints[off + i] = e->ints[off + i + 1];
  (*count)--;
}
HD i32 renderIndex(Env *e, DObj *p, i32 child) {
  for (i32 i = 0; i < p->renderCount; i++) if (e->ints[p->render + i] == child) return i;
  return -1;
}
// Depth list: (key, child) pairs sorted by key. Keys are the depths used at insertion, like Ruffle's
// BTreeMap; queueRemoval later changes a descendant's depth without re-keying its parent's map.
HD i32 depthLowerBound(Env *e, DObj *p, i32 key) {
  i32 lo = 0, hi = p->depthCount;
  while (lo < hi) { i32 m = (lo + hi) >> 1; if (e->ints[p->depthArr + 2 * m] < key) lo = m + 1; else hi = m; }
  return lo;
}
HD i32 childByDepth(Env *e, i32 pid, i32 key) {
  DObj *p = D(e, pid);
  if (p->depthArr < 0) return -1;
  i32 i = depthLowerBound(e, p, key);
  if (i < p->depthCount && e->ints[p->depthArr + 2 * i] == key) return e->ints[p->depthArr + 2 * i + 1];
  return -1;
}
HD void pairInsert(Env *e, DObj *p, i32 pos, i32 key, i32 child) {
  i32 count2 = p->depthCount * 2, cap2 = p->depthCap * 2, off = p->depthArr;
  if (off < 0 || count2 + 2 > cap2) {
    i32 ncap = p->depthCap ? p->depthCap * 2 : 4, cls;
    while (ncap * 2 < count2 + 2) ncap *= 2;
    i32 n = allocInts(e, ncap * 2, &cls);
    for (i32 i = 0; i < count2; i++) e->ints[n + i] = e->ints[off + i];
    if (off >= 0) freeInts(e, off, cap2);
    p->depthArr = off = n; p->depthCap = (4 << cls) / 2;
  }
  for (i32 i = p->depthCount; i > pos; i--) { e->ints[off + 2 * i] = e->ints[off + 2 * i - 2]; e->ints[off + 2 * i + 1] = e->ints[off + 2 * i - 1]; }
  e->ints[off + 2 * pos] = key; e->ints[off + 2 * pos + 1] = child;
  p->depthCount++;
}
HD i32 depthSet(Env *e, i32 pid, i32 key, i32 child) {  // returns the previous occupant of `key`
  DObj *p = D(e, pid);
  i32 i = p->depthArr < 0 ? 0 : depthLowerBound(e, p, key);
  if (p->depthArr >= 0 && i < p->depthCount && e->ints[p->depthArr + 2 * i] == key) {
    i32 prev = e->ints[p->depthArr + 2 * i + 1];
    e->ints[p->depthArr + 2 * i + 1] = child;
    return prev;
  }
  pairInsert(e, p, i, key, child);
  return -1;
}
HD void depthDeleteKey(Env *e, i32 pid, i32 key) {
  DObj *p = D(e, pid);
  if (p->depthArr < 0) return;
  i32 i = depthLowerBound(e, p, key);
  if (i < p->depthCount && e->ints[p->depthArr + 2 * i] == key) {
    for (i32 j = i; j + 1 < p->depthCount; j++) { e->ints[p->depthArr + 2 * j] = e->ints[p->depthArr + 2 * j + 2]; e->ints[p->depthArr + 2 * j + 1] = e->ints[p->depthArr + 2 * j + 3]; }
    p->depthCount--;
  }
}
// Ruffle remove_child_from_depth_list: the entry at the child's current depth, if it is the child.
HD bool depthRemove(Env *e, i32 pid, i32 child) {
  if (childByDepth(e, pid, D(e, child)->depth) != child) return false;
  depthDeleteKey(e, pid, D(e, child)->depth);
  return true;
}
HD i32 depthAbove(Env *e, DObj *p, i32 key) {
  if (p->depthArr < 0) return -1;
  i32 i = depthLowerBound(e, p, key + 1);
  return i < p->depthCount ? e->ints[p->depthArr + 2 * i + 1] : -1;
}
HD i32 depthBelow(Env *e, DObj *p, i32 key) {
  if (p->depthArr < 0) return -1;
  i32 i = depthLowerBound(e, p, key);
  return i > 0 ? e->ints[p->depthArr + 2 * i - 1] : -1;
}
HD i32 childByName(Env *e, i32 pid, i32 lname) {
  DObj *p = D(e, pid);
  if (p->hasPendingRemovals) {
    // Ruffle: matching depth-list entries, lowest depth first
    for (i32 i = 0; i < p->depthCount; i++) { i32 c = e->ints[p->depthArr + 2 * i + 1]; if (D(e, c)->lname == lname) return c; }
    return -1;
  }
  for (i32 i = 0; i < p->renderCount; i++) { i32 c = e->ints[p->render + i]; if (D(e, c)->lname == lname) return c; }
  return -1;
}
HD void setName(Env *e, i32 id, i32 name) {
  DObj *d = D(e, id);
  d->name = name; d->lname = name < 0 ? -1 : lowerOf(e, name);
  e->pathEpoch++;
}
