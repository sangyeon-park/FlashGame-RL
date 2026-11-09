// Builtins, globals, frame loop and garbage collection (player.cjs).
#pragma once
#include "exec.h"

HD i32 avmHash(i32 s) {
  s = (i32)((((u32)s << 13) ^ (u32)s) - (u32)(s >> 21));
  i32 r = (i32)((u32)s * (u32)s);
  r = (i32)((u32)r * 15731u);
  r = (i32)((u32)r + 789221u);
  r = (i32)((u32)r * (u32)s);
  r = (i32)((u32)r + 1376312589u);
  r &= 0x7fffffff;
  r = (i32)((u32)r + (u32)s);
  r = (i32)((((u32)r << 13) ^ (u32)r) - (u32)(r >> 21));
  return r;
}
HD void setRlCalls(Env *e);
HD u32 rngNext(Env *e) {
  if (e->rngU == 0) { fail(e, 19, 0); return 0; }
  e->rngCalls++;
  setRlCalls(e);
  if (e->rngU & 1) e->rngU = (e->rngU >> 1) ^ 0x48000000u; else e->rngU >>= 1;
  i32 a = (i32)e->rngU;
  a = avmHash((i32)((u32)a * 71u));
  return (u32)(a & 0x7fffffff);
}

HD void setRlCalls(Env *e) {
  // Native harness mode: mirror the AS1 RNG call counter into _global.rlCalls (run_engine.cjs).
  if (e->traceBuf) setProp(e, e->globals, N_rlCalls, vnum(e->rngCalls));
}

HD i32 resolveVariablePath(Env *e, Act *a, i32 start, i32 path, i32 *var) {
  i32 sep = lastSep(e, path);
  if (sep < 0) { *var = path; return D(e, start)->obj; }
  i32 head = intern(e, strPtr(e, path), sep);
  *var = intern(e, strPtr(e, path) + sep + 1, strLen(e, path) - sep - 1);
  return resolveTargetPath(e, a, avm1Root(e, start), D(e, start)->obj, head, true, true);
}
HD bool parseFrameNumber(Env *e, i32 s, i32 *out) {
  // Rust str::parse::<f64> accepted forms (decimal/exponent, inf, nan); then wrapping i32.
  i32 n = strLen(e, s); const u8 *p = strPtr(e, s);
  if (n == 0) return false;
  i32 i = 0;
  if (p[i] == '+' || p[i] == '-') i++;
  bool digits = false, dot = false;
  i32 j = i;
  while (j < n && p[j] >= '0' && p[j] <= '9') { j++; digits = true; }
  if (j < n && p[j] == '.') { dot = true; j++; while (j < n && p[j] >= '0' && p[j] <= '9') { j++; digits = true; } }
  (void)dot;
  if (!digits) {
    // inf / infinity / nan (case-insensitive)
    i32 m = n - i; u8 w[9]; if (m > 8) return false;
    for (i32 k = 0; k < m; k++) w[k] = (p[i + k] >= 'A' && p[i + k] <= 'Z') ? p[i + k] + 32 : p[i + k];
    w[m] = 0;
    bool inf = (m == 3 && w[0] == 'i' && w[1] == 'n' && w[2] == 'f') || (m == 8 && w[0] == 'i' && w[1] == 'n' && w[2] == 'f' && w[3] == 'i' && w[4] == 'n' && w[5] == 'i' && w[6] == 't' && w[7] == 'y');
    bool nan = m == 3 && w[0] == 'n' && w[1] == 'a' && w[2] == 'n';
    if (!inf && !nan) return false;
    *out = 0; return true;
  }
  if (j < n && (p[j] == 'e' || p[j] == 'E')) {
    j++; if (j < n && (p[j] == '+' || p[j] == '-')) j++;
    bool ed = false; while (j < n && p[j] >= '0' && p[j] <= '9') { j++; ed = true; }
    if (!ed) return false;
  }
  if (j != n) return false;
  *out = toInt32(parseFloatImpl(p, n, true));
  return true;
}
HD void gotoFrameValue(Env *e, Act *a, i32 clip, V value, bool stop, i32 sceneOffset) {
  i32 tclip = -1, frame = 0;
  if (isNum(value) && trunc(numOf(value)) == numOf(value)) { tclip = clip; frame = toInt32(numOf(value)); }
  else {
    i32 s = toStr(e, value), var;
    i32 o = resolveVariablePath(e, a, clip, s, &var);
    if (o >= 0 && e->objs[o].kind == K_CLIP) {
      i32 target = e->objs[o].a, nf;
      if (parseFrameNumber(e, var, &nf)) { tclip = target; frame = nf; }
      else { i32 f = frameLabelToNumber(e, target, var); if (f >= 0) { tclip = target; frame = f; } }
    }
  }
  if (tclip >= 0) {
    i32 f = (i32)((u32)frame - 1u);
    f = (i32)((u32)f + (u32)sceneOffset);
    f = f >= 2147483647 ? 2147483647 : f + 1;
    if (f > 0) gotoFrame(e, tclip, f < 65535 ? f : 65535, stop);
  }
}

// ------------------------------------------------------------------------------------------- natives
HD i32 clipOf(Env *e, i32 self) { return e->objs[self].kind == K_CLIP ? e->objs[self].a : -1; }
HD V pointMethod(Env *e, i32 c, V *args, i32 nargs, bool toGlobal) {
  if (nargs < 1 || VTAG(args[0]) != T_OBJ) return V_UNDEF;
  i32 point = VID(args[0]);
  V xs, ys;
  if (!getLocalStored(e, point, N_x, &xs)) xs = V_UNDEF;
  if (!getLocalStored(e, point, N_y, &ys)) ys = V_UNDEF;
  if (!isNum(xs) || !isNum(ys)) return V_UNDEF;
  i32 px = twipsFromPixels(numOf(xs)), py = twipsFromPixels(numOf(ys)), ox, oy;
  Mat m = localToGlobalMatrix(e, c);
  if (toGlobal) matPoint(m, px, py, &ox, &oy);
  else { Mat inv; if (matInverse(m, &inv)) matPoint(inv, px, py, &ox, &oy); else { ox = px; oy = py; } }
  setProp(e, point, N_x, vnum(ox / 20.0));
  setProp(e, point, N_y, vnum(oy / 20.0));
  return V_UNDEF;
}
HD bool keyDown(Env *e, u32 code) { return code < 256 && (e->keys[code >> 5] >> (code & 31)) & 1; }
HD V callNative(Env *e, i32 id, i32 self, V *args, i32 nargs, i32 fnObj) {
  Act *a = (Act *)e->current;
  V a0 = nargs > 0 ? args[0] : V_UNDEF, a1 = nargs > 1 ? args[1] : V_UNDEF;
  Obj *so = &e->objs[self];
  switch (id) {
    case NF_OBJ_VALUEOF: return vobj(self);
    case NF_OBJ_TOSTRING: return vstr(N__5b_object_20_Object_5d_);
    case NF_OBJ_HASOWN: return vbool(hasOwnProperty(e, self, toStr(e, a0)));
    case NF_FN_CALL: return call(e, self, a0, args + 1, nargs > 0 ? nargs - 1 : 0);
    case NF_OBJECT: return VTAG(a0) == T_OBJ ? a0 : vobj(self);
    case NF_ARRAY: return vobj(makeArray(e, args, (nargs == 1 && isNum(a0)) ? 0 : nargs));
    case NF_NUM_VALUEOF: return so->kind == K_BOXED ? (so->a == 0 ? vnum(so->num) : so->a == 1 ? vstr(so->b) : vbool(so->b)) : vnum(0.0 / 0.0);
    case NF_NUM_TOSTRING: return vstr(toStr(e, so->kind == K_BOXED ? (so->a == 0 ? vnum(so->num) : so->a == 1 ? vstr(so->b) : vbool(so->b)) : vnum(0.0 / 0.0)));
    case NF_STR_VALUEOF: case NF_STR_TOSTRING:
      return so->kind == K_BOXED ? (so->a == 0 ? vnum(so->num) : so->a == 1 ? vstr(so->b) : vbool(so->b)) : vstr(N_EMPTY);
    case NF_STR_CHARCODEAT: {
      i32 s = toStr(e, vobj(self)); i32 i = toI32(e, a0);
      return (i >= 0 && i < strLen(e, s)) ? vnum(strPtr(e, s)[i]) : vnum(0.0 / 0.0);
    }
    case NF_BOOL_VALUEOF: return so->kind == K_BOXED ? (so->a == 0 ? vnum(so->num) : so->a == 1 ? vstr(so->b) : vbool(so->b)) : V_FALSE;
    case NF_NUMBER: case NF_STRING: case NF_BOOLEAN: case NF_FUNCTION: case NF_MOVIECLIP: case NF_SOUND: case NF_COLOR:
      if (id == NF_SOUND) { e->objs[self].kind = K_SOUND; }
      if (id == NF_COLOR) { e->objs[self].kind = K_COLOR; }
      return V_UNDEF;
    case NF_MATH_ABS: case NF_MATH_SIN: case NF_MATH_COS: case NF_MATH_ATAN2: case NF_MATH_FLOOR: case NF_MATH_CEIL:
    case NF_MATH_ROUND: case NF_MATH_SQRT: {
      double x = toNumber(e, a0), y = toNumber(e, a1);
      if (nargs == 0) return vnum(0.0 / 0.0);
      if (id == NF_MATH_ATAN2 && nargs < 2) return vnum(0.0 / 0.0);
      bool ok = true; double r = 0;
      switch (id) {
        case NF_MATH_ABS: r = fabs(x); break;
        case NF_MATH_SIN: r = lm::sin_(x, &ok); break;
        case NF_MATH_COS: r = lm::cos_(x, &ok); break;
        case NF_MATH_ATAN2: r = lm::atan2_(x, y); break;
        case NF_MATH_FLOOR: r = floor(x); break;
        case NF_MATH_CEIL: r = ceil(x); break;
        case NF_MATH_ROUND: r = floor(x + 0.5); break;
        case NF_MATH_SQRT: r = sqrt(x); break;
      }
      if (!ok) fail(e, 20, 3);
      return vnum(r);
    }
    case NF_MATH_MIN: case NF_MATH_MAX: {
      if (nargs == 0) return vnum(id == NF_MATH_MIN ? 1.0 / 0.0 : -1.0 / 0.0);
      if (nargs < 2) return vnum(0.0 / 0.0);
      double x = toNumber(e, a0), y = toNumber(e, a1);
      if (isNaN(x) || isNaN(y)) return vnum(0.0 / 0.0);
      return vnum(id == NF_MATH_MIN ? (x < y ? x : y) : (x > y ? x : y));
    }
    case NF_MATH_RANDOM: return vnum(rngNext(e) / 2147483648.0);
    case NF_KEY_ISDOWN: return vbool(keyDown(e, (u32)toInt32(toNumber(e, a0))));
    case NF_SOUND_NOOP: case NF_COLOR_NOOP: return V_UNDEF;
    case NF_SOUND_GETVOLUME: return vnum(100);
    default: break;
  }
  // MovieClip methods
  i32 c = clipOf(e, self);
  if (id == NF_MC_REMOVE) { i32 dd = dobjOf(e, self); if (dd >= 0) removeDisplayObject(e, dd); return V_UNDEF; }
  if (c < 0) return V_UNDEF;
  switch (id) {
    case NF_MC_GOTOANDSTOP: gotoFrameValue(e, a, c, a0, true, 0); return V_UNDEF;
    case NF_MC_GOTOANDPLAY: gotoFrameValue(e, a, c, a0, false, 0); return V_UNDEF;
    case NF_MC_PLAY: D(e, c)->playing = 1; return V_UNDEF;
    case NF_MC_STOP: D(e, c)->playing = 0; return V_UNDEF;
    case NF_MC_NEXTFRAME: { DObj *d = D(e, c); if (d->currentFrame < spriteRow(e, d->sprite)[0]) gotoFrame(e, c, d->currentFrame + 1, true); return V_UNDEF; }
    case NF_MC_PREVFRAME: { DObj *d = D(e, c); if (d->currentFrame > 1) gotoFrame(e, c, d->currentFrame - 1, true); return V_UNDEF; }
    case NF_MC_GETBYTESLOADED: case NF_MC_GETBYTESTOTAL: return vnum(e->P->swfBytes);
    case NF_MC_GETDEPTH: return vnum(D(e, c)->depth - AVM_DEPTH_BIAS);
    case NF_MC_ATTACH: {
      if (nargs < 3) return V_UNDEF;
      i32 exportName = toStr(e, args[0]), instanceName = toStr(e, args[1]);
      i32 depth = (i32)((u32)toI32(e, args[2]) + (u32)AVM_DEPTH_BIAS);
      if (depth < 0 || depth > AVM_MAX_DEPTH) return V_UNDEF;
      i32 le = lowerOf(e, exportName), charId = -1;
      const i32 *ex = e->P->sec[S_EXPORTS];
      for (i32 i = 0; i < e->P->len[S_EXPORTS]; i += 2) if (ex[i] == le) { charId = ex[i + 1]; break; }
      i32 clip = charId < 0 ? -1 : instantiateById(e, charId);
      if (clip < 0) return V_UNDEF;
      D(e, clip)->placedByScript = 1;
      setName(e, clip, instanceName);
      replaceAtDepth(e, c, clip, depth);
      postInstantiation(e, clip, true);
      return D(e, clip)->obj >= 0 ? vobj(D(e, clip)->obj) : V_UNDEF;
    }
    case NF_MC_SWAPDEPTHS: {
      if (D(e, c)->removed) return V_UNDEF;
      i32 parent = D(e, c)->parent;
      if (parent < 0 || !isClip(e, parent) || D(e, c)->isLevel) return V_UNDEF;
      i32 depth = 0; bool have = false;
      if (isNum(a0)) { depth = (i32)((u32)toInt32(numOf(a0)) + (u32)AVM_DEPTH_BIAS); have = true; }
      else {
        i32 t = resolveTargetDisplayObject(e, a, c, a0, false);
        if (t >= 0 && D(e, t)->parent == parent && !D(e, t)->removed) { depth = D(e, t)->depth; have = true; }
      }
      if (have) {
        if (depth < 0 || depth > AVM_MAX_DEPTH) return V_UNDEF;
        if (depth != D(e, c)->depth) { swapAtDepth(e, parent, c, depth); D(e, c)->transformedByScript = 1; }
      }
      return V_UNDEF;
    }
    case NF_MC_LOCALTOGLOBAL: return pointMethod(e, c, args, nargs, true);
    case NF_MC_GLOBALTOLOCAL: return pointMethod(e, c, args, nargs, false);
  }
  (void)fnObj;
  return V_UNDEF;
}

// ------------------------------------------------------------------------------------------- instantiation
HD i32 instantiateById(Env *e, i32 id) {
  if (id < 0 || id >= e->P->nChars) return -1;
  i32 t = charRow(e, id)[0];
  switch (t) {
    case CH_SPRITE: return newDobj(e, DK_CLIP, id);
    case CH_SHAPE: case CH_MORPH: case CH_TEXT: case CH_BITMAP: return newDobj(e, DK_GRAPHIC, id);
    case CH_EDITTEXT: return newDobj(e, DK_EDITTEXT, id);
    case CH_BUTTON: return newDobj(e, DK_BUTTON, id);
    default: return -1;
  }
}
HD void buttonPostInstantiation(Env *e, i32 id) {
  setDefaultInstanceName(e, id);
  i32 o = newObj(e, e->pObject, K_BUTTON); e->objs[o].a = id; D(e, id)->obj = o;
  const i32 *row = charRow(e, D(e, id)->charId);
  const i32 *recs = e->P->sec[S_BUTTONRECS] + row[1] * 8;
  // children in record order, then stable sort by depth (JS Array.sort is stable)
  for (i32 i = 0; i < row[2]; i++) {
    const i32 *r = recs + i * 8;
    i32 ch = instantiateById(e, r[0]);
    if (ch < 0) continue;
    DObj *d = D(e, ch);
    d->parent = id; d->depth = r[1];
    d->a = bitsf(r[2]); d->b = bitsf(r[3]); d->c = bitsf(r[4]); d->d = bitsf(r[5]); d->tx = r[6]; d->ty = r[7]; d->scaleRotCached = 0;
    postInstantiation(e, ch, false);
    DObj *b = D(e, id);
    i32 pos = b->renderCount;
    while (pos > 0 && D(e, e->ints[b->render + pos - 1])->depth > r[1]) pos--;
    listInsert(e, &b->render, &b->renderCount, &b->renderCap, pos, ch);
  }
}

// ------------------------------------------------------------------------------------------- globals
HD i32 nativeFn(Env *e, i32 id) { i32 o = newObj(e, e->pFunction, K_FUNC); e->objs[o].d = id; return o; }
HD void defNative(Env *e, i32 obj, i32 name, i32 id, i32 attrs) { defineValue(e, obj, name, vobj(nativeFn(e, id)), attrs); }
HD i32 klass(Env *e, i32 name, i32 proto, i32 ctorId) {
  i32 c = newObj(e, e->pFunction, K_FUNC); e->objs[c].d = ctorId;
  defineValue(e, c, N_prototype, vobj(proto), DONT_ENUM | DONT_DELETE);
  defineValue(e, proto, N_constructor, vobj(c), DONT_ENUM | DONT_DELETE);
  defineValue(e, e->globals, name, vobj(c), DONT_ENUM);
  return c;
}
HD void installGlobals(Env *e) {
  const i32 DE = DONT_ENUM | DONT_DELETE, RO = DONT_ENUM | DONT_DELETE | READ_ONLY;
  e->pObject = newObj(e, -1, K_PLAIN);
  e->pFunction = newObj(e, e->pObject, K_PLAIN);
  defNative(e, e->pObject, N_valueOf, NF_OBJ_VALUEOF, DE);
  defNative(e, e->pObject, N_toString, NF_OBJ_TOSTRING, DE);
  defNative(e, e->pObject, N_hasOwnProperty, NF_OBJ_HASOWN, DE);
  defNative(e, e->pFunction, N_call, NF_FN_CALL, DE);
  e->globals = newObj(e, e->pObject, K_PLAIN);
  klass(e, N_Object, e->pObject, NF_OBJECT);
  klass(e, N_Function, e->pFunction, NF_FUNCTION);
  e->pArray = newObj(e, e->pObject, K_PLAIN); klass(e, N_Array, e->pArray, NF_ARRAY);
  e->pNumber = newObj(e, e->pObject, K_PLAIN);
  defNative(e, e->pNumber, N_valueOf, NF_NUM_VALUEOF, DE); defNative(e, e->pNumber, N_toString, NF_NUM_TOSTRING, DE);
  klass(e, N_Number, e->pNumber, NF_NUMBER);
  e->pString = newObj(e, e->pObject, K_PLAIN);
  defNative(e, e->pString, N_valueOf, NF_STR_VALUEOF, DE); defNative(e, e->pString, N_toString, NF_STR_TOSTRING, DE);
  defNative(e, e->pString, N_charCodeAt, NF_STR_CHARCODEAT, DE);
  klass(e, N_String, e->pString, NF_STRING);
  e->pBoolean = newObj(e, e->pObject, K_PLAIN);
  defNative(e, e->pBoolean, N_valueOf, NF_BOOL_VALUEOF, DE);
  klass(e, N_Boolean, e->pBoolean, NF_BOOLEAN);
  e->pMovieClip = newObj(e, e->pObject, K_PLAIN);
  i32 mc = e->pMovieClip;
  defNative(e, mc, N_gotoAndStop, NF_MC_GOTOANDSTOP, DE); defNative(e, mc, N_gotoAndPlay, NF_MC_GOTOANDPLAY, DE);
  defNative(e, mc, N_play, NF_MC_PLAY, DE); defNative(e, mc, N_stop, NF_MC_STOP, DE);
  defNative(e, mc, N_nextFrame, NF_MC_NEXTFRAME, DE); defNative(e, mc, N_prevFrame, NF_MC_PREVFRAME, DE);
  defNative(e, mc, N_getBytesLoaded, NF_MC_GETBYTESLOADED, DE); defNative(e, mc, N_getBytesTotal, NF_MC_GETBYTESTOTAL, DE);
  defNative(e, mc, N_getDepth, NF_MC_GETDEPTH, DE); defNative(e, mc, N_removeMovieClip, NF_MC_REMOVE, DE);
  defNative(e, mc, N_attachMovie, NF_MC_ATTACH, DE); defNative(e, mc, N_swapDepths, NF_MC_SWAPDEPTHS, DE);
  defNative(e, mc, N_localToGlobal, NF_MC_LOCALTOGLOBAL, DE); defNative(e, mc, N_globalToLocal, NF_MC_GLOBALTOLOCAL, DE);
  klass(e, N_MovieClip, mc, NF_MOVIECLIP);
  i32 math = newObj(e, e->pObject, K_PLAIN);
  defineValue(e, e->globals, N_Math, vobj(math), DONT_ENUM);
  defineValue(e, math, N_PI, vnum(3.141592653589793), RO);
  defNative(e, math, N_abs, NF_MATH_ABS, RO); defNative(e, math, N_sin, NF_MATH_SIN, RO); defNative(e, math, N_cos, NF_MATH_COS, RO);
  defNative(e, math, N_atan2, NF_MATH_ATAN2, RO); defNative(e, math, N_floor, NF_MATH_FLOOR, RO); defNative(e, math, N_ceil, NF_MATH_CEIL, RO);
  defNative(e, math, N_round, NF_MATH_ROUND, RO); defNative(e, math, N_sqrt, NF_MATH_SQRT, RO);
  defNative(e, math, N_min, NF_MATH_MIN, RO); defNative(e, math, N_max, NF_MATH_MAX, RO); defNative(e, math, N_random, NF_MATH_RANDOM, RO);
  i32 key = newObj(e, e->pObject, K_PLAIN);
  defineValue(e, e->globals, N_Key, vobj(key), DONT_ENUM);
  defNative(e, key, N_isDown, NF_KEY_ISDOWN, RO);
  e->pSound = newObj(e, e->pObject, K_PLAIN);
  i32 sn[6] = {N_attachSound, N_start, N_stop, N_setVolume, N_setPan, N_setTransform};
  for (int i = 0; i < 6; i++) defNative(e, e->pSound, sn[i], NF_SOUND_NOOP, RO);
  defNative(e, e->pSound, N_getVolume, NF_SOUND_GETVOLUME, DE);
  klass(e, N_Sound, e->pSound, NF_SOUND);
  e->pColor = newObj(e, e->pObject, K_PLAIN);
  defNative(e, e->pColor, N_setTransform, NF_COLOR_NOOP, DE); defNative(e, e->pColor, N_setRGB, NF_COLOR_NOOP, DE);
  klass(e, N_Color, e->pColor, NF_COLOR);
  e->globalScope = newScope(e, -1, SC_GLOBAL, e->globals);
}
