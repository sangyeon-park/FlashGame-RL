// AVM1 interpreter, builtins and frame loop (avm.cjs + player.cjs).
#pragma once
#include "timeline.h"

enum NativeId {
  NF_NONE, NF_OBJ_VALUEOF, NF_OBJ_TOSTRING, NF_OBJ_HASOWN, NF_FN_CALL, NF_OBJECT, NF_FUNCTION, NF_ARRAY,
  NF_NUM_VALUEOF, NF_NUM_TOSTRING, NF_NUMBER, NF_STR_VALUEOF, NF_STR_TOSTRING, NF_STR_CHARCODEAT, NF_STRING,
  NF_BOOL_VALUEOF, NF_BOOLEAN, NF_MC_GOTOANDSTOP, NF_MC_GOTOANDPLAY, NF_MC_PLAY, NF_MC_STOP, NF_MC_NEXTFRAME,
  NF_MC_PREVFRAME, NF_MC_GETBYTESLOADED, NF_MC_GETBYTESTOTAL, NF_MC_GETDEPTH, NF_MC_REMOVE, NF_MC_ATTACH,
  NF_MC_SWAPDEPTHS, NF_MC_LOCALTOGLOBAL, NF_MC_GLOBALTOLOCAL, NF_MOVIECLIP, NF_MATH_ABS, NF_MATH_SIN, NF_MATH_COS,
  NF_MATH_ATAN2, NF_MATH_FLOOR, NF_MATH_CEIL, NF_MATH_ROUND, NF_MATH_SQRT, NF_MATH_MIN, NF_MATH_MAX, NF_MATH_RANDOM,
  NF_KEY_ISDOWN, NF_SOUND_NOOP, NF_SOUND_GETVOLUME, NF_SOUND, NF_COLOR_NOOP, NF_COLOR, NF_COUNT
};
// Objects with a display object behind them (Ruffle: native display object).
HDI i32 dobjOf(Env *e, i32 obj) {
  i32 k = e->objs[obj].kind;
  return (k == K_CLIP || k == K_EDITTEXT || k == K_BUTTON) ? e->objs[obj].a : -1;
}

struct Act {
  i32 scope, pool, baseClip, targetClip, callee;
  V thisV;
  i32 regBase, regCount;  // regCount < 0: no local registers (global registers apply)
  i32 scopeMark;
  bool escaped;
  Act *caller;
};
#define NOT_FOUND 0xfff9000000000000ULL

HD i32 levelOf(Env *e, i32 id) { return id == 0 ? e->root : -1; }
HD i32 dobjPath(Env *e, i32 id) {
  DObj *d = D(e, id);
  if (d->pathStr >= 0 && d->pathEpoch == e->pathEpoch) return d->pathStr;
  i32 s;
  if (d->isLevel) s = intern(e, (const u8 *)"_level0", 7);
  else {
    i32 pp = d->parent >= 0 ? dobjPath(e, d->parent) : N_EMPTY;
    s = concatStr(e, concatStr(e, pp, intern(e, (const u8 *)".", 1)), d->name >= 0 ? d->name : N_EMPTY);
  }
  d = D(e, id); d->pathStr = s; d->pathEpoch = e->pathEpoch;
  return s;
}
HD V stackValue(Env *e, V v) {
  if (VTAG(v) == T_OBJ && e->objs[VID(v)].kind == K_CLIP) {
    i32 obj = VID(v), dob = e->objs[obj].a;
    i32 path = dobjPath(e, dob);
    i32 r = D(e, dob)->ref;
    if (r < 0 || e->refs[r].path != path || e->refs[r].cached != obj) { r = newRef(e, path, obj); D(e, dob)->ref = r; }
    return MKV(T_REF, r);
  }
  return v;
}
HDI void push(Env *e, V v) { if (e->sp >= e->cap.stack) { fail(e, 12, e->sp); return; } e->stack[e->sp++] = v; }
HDI void stackPush(Env *e, V v) { push(e, stackValue(e, v)); }
HDI V pop(Env *e) { return e->sp ? e->stack[--e->sp] : V_UNDEF; }

// ------------------------------------------------------------------------------------------- refs
HD i32 resolveRef(Env *e, i32 r) {
  Ref *ref = &e->refs[r];
  if (ref->cached >= 0) {
    i32 dd = e->objs[ref->cached].a;
    if (e->objs[ref->cached].kind == K_CLIP && !D(e, dd)->removed) return ref->cached;
  }
  e->refs[r].cached = -1;
  // "_levelN.a.b": level then child names
  i32 n = strLen(e, ref->path); const u8 *s = strPtr(e, ref->path);
  i32 i = 0; while (i < n && s[i] != '.') i++;
  i32 level = 0;
  if (i >= 6 && s[0] == '_' && s[1] == 'l' && s[2] == 'e' && s[3] == 'v' && s[4] == 'e' && s[5] == 'l') {
    i32 v = 0; bool any = false, ok = true;
    for (i32 k = 6; k < i; k++) { if (s[k] < '0' || s[k] > '9') { ok = false; break; } v = v * 10 + (s[k] - '0'); any = true; }
    level = (ok && any) ? v : 0;
  }
  i32 cur = levelOf(e, level);
  while (i < n) {
    i32 j = i + 1; while (j < n && s[j] != '.') j++;
    if (cur >= 0 && isClip(e, cur)) {
      i32 seg = lowerOf(e, intern(e, s + i + 1, j - i - 1));
      s = strPtr(e, e->refs[r].path);
      cur = childByName(e, cur, seg);
    }
    i = j;
  }
  if (cur < 0) return -1;
  return D(e, cur)->obj;  // object1 (clips always have one); bare objects never resolve here
}
HD i32 refString(Env *e, i32 r) {
  Ref *ref = &e->refs[r];
  if (ref->cached >= 0 && e->objs[ref->cached].kind == K_CLIP && !D(e, e->objs[ref->cached].a)->removed) return dobjPath(e, e->objs[ref->cached].a);
  i32 o = resolveRef(e, r);
  return o >= 0 ? e->refs[r].path : N_EMPTY;
}
HD i32 asObject(Env *e, V v) {
  if (VTAG(v) == T_OBJ) return VID(v);
  if (VTAG(v) == T_REF) return resolveRef(e, VID(v));
  return -1;
}
HD i32 coerceToObject(Env *e, V v) {
  i32 o = asObject(e, v);
  if (o >= 0) return o;
  u32 t = VTAG(v);
  if (t == T_UNDEF || t == T_NULL || t == T_REF) return newObj(e, -1, K_PLAIN);
  i32 proto = isNum(v) ? e->pNumber : t == T_STR ? e->pString : e->pBoolean;
  i32 b = newObj(e, proto, K_BOXED);
  e->objs[b].a = isNum(v) ? 0 : t == T_STR ? 1 : 2;
  e->objs[b].b = t == T_STR ? VID(v) : (t == T_BOOL ? VID(v) : 0);
  e->objs[b].num = isNum(v) ? numOf(v) : 0;
  return b;
}

// ------------------------------------------------------------------------------------------- conversions
HD V callMethod(Env *e, i32 obj, i32 name, V *args, i32 nargs);
HD V toPrimitiveNum(Env *e, V v) {
  if (VTAG(v) == T_OBJ && dobjOf(e, VID(v)) < 0) return callMethod(e, VID(v), N_valueof, 0, 0);
  return v;
}
HD double primitiveAsNumber(Env *e, V v) {
  u32 t = VTAG(v);
  if (t == T_UNDEF || t == T_NULL) return 0;
  if (t == T_BOOL) return VID(v) ? 1 : 0;
  if (isNum(v)) return numOf(v);
  if (t == T_STR) return stringToNumber(e, VID(v));
  return 0.0 / 0.0;
}
HD double toNumber(Env *e, V v) {
  if (isNum(v)) return numOf(v);
  if (VTAG(v) == T_OBJ) return primitiveAsNumber(e, toPrimitiveNum(e, v));
  if (VTAG(v) == T_REF) { i32 o = asObject(e, v); if (o < 0) o = newObj(e, -1, K_PLAIN); return primitiveAsNumber(e, toPrimitiveNum(e, vobj(o))); }
  return primitiveAsNumber(e, v);
}
HDI bool isPrimitive(V v) { return VTAG(v) != T_OBJ && VTAG(v) != T_REF; }
HD i32 toStr(Env *e, V v);
HD V toPrimitive(Env *e, V v) {
  if (VTAG(v) == T_OBJ) { V r = callMethod(e, VID(v), N_valueof, 0, 0); return isPrimitive(r) ? r : v; }
  if (VTAG(v) == T_REF) {
    i32 o = coerceToObject(e, v);
    V r = callMethod(e, o, N_valueof, 0, 0);
    return r == V_UNDEF ? vstr(toStr(e, v)) : v;
  }
  return v;
}
HD i32 toStr(Env *e, V v) {
  u32 t = VTAG(v);
  if (t == T_STR) return VID(v);
  if (isNum(v)) return numberToStr(e, numOf(v));
  if (t == T_UNDEF) return N_EMPTY;
  if (t == T_NULL) return N_null;
  if (t == T_BOOL) return VID(v) ? N_true : N_false;
  if (t == T_REF) return refString(e, VID(v));
  i32 o = VID(v);
  Obj *ob = &e->objs[o];
  if (ob->kind == K_BOXED && ob->a == 1) return ob->b;
  if (dobjOf(e, o) >= 0) return dobjPath(e, dobjOf(e, o));
  V r = callMethod(e, o, N_tostring, 0, 0);
  if (VTAG(r) == T_STR) return VID(r);
  return e->objs[o].kind == K_FUNC ? N__5b_type_20_Function_5d_ : N__5b_type_20_Object_5d_;
}
HD bool toBool(Env *e, V v) {
  u32 t = VTAG(v);
  if (t == T_BOOL) return VID(v) != 0;
  if (isNum(v)) { double d = numOf(v); return !isNaN(d) && d != 0; }
  if (t == T_STR) { double d = stringToNumber(e, VID(v)); return !isNaN(d) && d != 0; }
  return t == T_OBJ || t == T_REF;
}
HDI i32 toI32(Env *e, V v) { return toInt32(toNumber(e, v)); }
HD bool abstractEq(Env *e, V self, V other) {
  V a = other, b = self;
  u32 ta = VTAG(a), tb = VTAG(b);
  bool na = ta == T_UNDEF || ta == T_NULL, nb = tb == T_UNDEF || tb == T_NULL;
  if (na && nb) return true;
  if (ta == T_BOOL && tb == T_BOOL) return a == b;
  if (ta == T_STR && tb == T_STR) return VID(a) == VID(b);
  if (ta == T_OBJ && tb == T_OBJ) return VID(a) == VID(b);
  if (isNum(a) && isNum(b)) { double x = numOf(a), y = numOf(b); return x == y || (isNaN(x) && isNaN(y)); }
  if (ta == T_BOOL) return abstractEq(e, b, vnum(VID(a) ? 1 : 0));
  if (tb == T_BOOL) return abstractEq(e, a, vnum(VID(b) ? 1 : 0));
  if (isNum(a) && tb == T_STR) return numOf(a) == primitiveAsNumber(e, b);
  if (ta == T_STR && isNum(b)) return numOf(b) == primitiveAsNumber(e, a);
  if (ta == T_REF && tb == T_REF) return refString(e, VID(a)) == refString(e, VID(b));
  if (ta == T_OBJ || tb == T_OBJ) {
    V obj = ta == T_OBJ ? a : b, val = ta == T_OBJ ? b : a;
    V p = toPrimitiveNum(e, obj);
    return isPrimitive(p) && abstractEq(e, val, p);
  }
  return false;
}
HD i32 strCmp(Env *e, i32 a, i32 b) {
  i32 na = strLen(e, a), nb = strLen(e, b); const u8 *pa = strPtr(e, a), *pb = strPtr(e, b);
  for (i32 i = 0; i < na && i < nb; i++) if (pa[i] != pb[i]) return pa[i] < pb[i] ? -1 : 1;
  return na < nb ? -1 : na > nb ? 1 : 0;
}
// Returns 1 (true), 0 (false), -1 (undefined).
HD i32 abstractLt(Env *e, V self, V other) {
  V ps = toPrimitiveNum(e, self);
  if (VTAG(ps) == T_OBJ && dobjOf(e, VID(ps)) < 0) return 0;
  V po = toPrimitiveNum(e, other);
  if (VTAG(po) == T_OBJ && dobjOf(e, VID(po)) < 0) return 0;
  if (VTAG(ps) == T_STR && VTAG(po) == T_STR) return strCmp(e, VID(ps), VID(po)) < 0;
  double a = primitiveAsNumber(e, ps), b = primitiveAsNumber(e, po);
  if (isNaN(a) || isNaN(b)) return -1;
  return a < b;
}

// ------------------------------------------------------------------------------------------- properties
HDI i32 displayIndex(i32 lname) { return (lname >= N__x && lname <= N__ymouse) ? lname - N__x : -1; }
HD V getDisplayProperty(Env *e, i32 dd, i32 idx);
HD V stageGetProperty(Env *e, i32 dd, i32 name) {
  i32 ln = lowerOf(e, name);
  bool magic = strLen(e, name) > 0 && strPtr(e, name)[0] == '_';
  if (magic) {
    if (ln == N__root) return vobj(D(e, avm1Root(e, dd))->obj);
    if (ln == N__parent) { i32 p = D(e, dd)->parent; return p >= 0 ? vobj(D(e, p)->obj >= 0 ? D(e, p)->obj : newObj(e, -1, K_PLAIN)) : V_UNDEF; }
    if (ln == N__global) return vobj(e->globals);
    i32 n = strLen(e, ln); const u8 *s = strPtr(e, ln);
    if (n >= 6 && ((s[1] == 'l' && s[2] == 'e' && s[3] == 'v' && s[4] == 'e' && s[5] == 'l') || (s[1] == 'f' && s[2] == 'l' && s[3] == 'a' && s[4] == 's' && s[5] == 'h'))) {
      i32 id = 0; bool neg = false; i32 k = 6;
      if (k < n && s[k] == '-') { neg = true; k++; }
      for (; k < n && s[k] >= '0' && s[k] <= '9'; k++) id = (i32)((u32)id * 10u + (u32)(s[k] - '0'));
      if (neg) id = (i32)(0u - (u32)id);
      i32 lv = levelOf(e, id);
      return lv >= 0 ? vobj(D(e, lv)->obj) : V_UNDEF;
    }
  }
  if (isClip(e, dd)) {
    i32 c = childByName(e, dd, ln);
    if (c >= 0) {
      if (D(e, c)->obj >= 0) return vobj(D(e, c)->obj);
      i32 p = D(e, c)->parent;
      return (p >= 0 && D(e, p)->obj >= 0) ? vobj(D(e, p)->obj) : V_UNDEF;
    }
  }
  if (magic) { i32 idx = displayIndex(ln); if (idx >= 0) return getDisplayProperty(e, dd, idx); }
  return NOT_FOUND;
}
HD bool getLocalStored(Env *e, i32 obj, i32 name, V *out) {
  i32 p = findProp(e, obj, lowerOf(e, name));
  if (p >= 0) { *out = e->props[p].value; return true; }
  i32 dd = dobjOf(e, obj);
  if (dd >= 0) { V r = stageGetProperty(e, dd, name); if (r != NOT_FOUND) { *out = r; return true; } }
  return false;
}
HD V getProp(Env *e, i32 obj, i32 name) {
  i32 p = obj;
  for (i32 depth = 0; p >= 0 && depth < 255; depth++) {
    V v; if (getLocalStored(e, p, name, &v)) return v;
    p = e->objs[p].proto;
  }
  return V_UNDEF;
}
HDI bool hasOwnProperty(Env *e, i32 obj, i32 name) { return findProp(e, obj, lowerOf(e, name)) >= 0; }
HD bool hasDisplayObjectProperty(Env *e, i32 dd, i32 name) {
  i32 ln = lowerOf(e, name);
  bool magic = strLen(e, name) > 0 && strPtr(e, name)[0] == '_';
  if (magic && displayIndex(ln) >= 0) return true;
  if (isClip(e, dd) && childByName(e, dd, ln) >= 0) return true;
  if (magic) {
    i32 n = strLen(e, ln); const u8 *s = strPtr(e, ln);
    bool lev = n >= 6 && ((s[1] == 'l' && s[2] == 'e' && s[3] == 'v' && s[4] == 'e' && s[5] == 'l') || (s[1] == 'f' && s[2] == 'l' && s[3] == 'a' && s[4] == 's' && s[5] == 'h'));
    if (ln == N__root || ln == N__parent || ln == N__global || lev) return stageGetProperty(e, dd, name) != NOT_FOUND;
  }
  return false;
}
HD bool vmHasProperty(Env *e, i32 obj, i32 name) {
  i32 dd = dobjOf(e, obj);
  if (dd < 0 || !D(e, dd)->removed) {
    if (hasOwnProperty(e, obj, name)) return true;
    if (e->objs[obj].proto >= 0 && vmHasProperty(e, e->objs[obj].proto, name)) return true;
  }
  return dd >= 0 && hasDisplayObjectProperty(e, dd, name);
}
HD bool propertyNumber(Env *e, V v, double *out) {
  if (v != V_UNDEF && v != V_NULL) { double n = toNumber(e, v); if (!isNaN(n)) { *out = n; return true; } }
  return false;
}
HD V getDisplayProperty(Env *e, i32 dd, i32 idx) {
  DObj *d = D(e, dd);
  switch (idx) {
    case 0: return vnum(d->tx / 20.0);
    case 1: return vnum(d->ty / 20.0);
    case 2: cacheScaleRotation(e, d); return vnum(d->scaleXPct);
    case 3: cacheScaleRotation(e, d); return vnum(d->scaleYPct);
    case 4: return d->kind == DK_CLIP ? vnum(d->currentFrame) : V_UNDEF;
    case 5: return d->kind == DK_CLIP ? vnum(spriteRow(e, d->sprite)[0]) : V_UNDEF;
    case 6: return vnum((d->cx[3] / 256.0) * 100);
    case 7: return vbool(d->visible != 0);
    case 8: return vnum(widthOf(e, dd));
    case 9: return vnum(heightOf(e, dd));
    case 10: cacheScaleRotation(e, d); return vnum(d->rotationDeg);
    case 12: { if (d->kind != DK_CLIP) return V_UNDEF; i32 a = spriteFrames(e, d->sprite), b = spriteRow(e, d->sprite)[0]; return vnum(a < b ? a : b); }
    case 13: return vstr(d->name < 0 ? N_EMPTY : d->name);
    case 19: return vstr(e->quality == 0 ? N_LOW : e->quality == 1 ? N_MEDIUM : e->quality == 2 ? N_HIGH : N_BEST);
    default: fail(e, 13, idx); return V_UNDEF;
  }
}
HD void setDisplayProperty(Env *e, i32 dd, i32 idx, V v) {
  double n;
  DObj *d = D(e, dd);
  switch (idx) {
    case 0: if (propertyNumber(e, v, &n)) { D(e, dd)->tx = twipsFromPixels(isFinite(n) ? n : -1.0 / 0.0); D(e, dd)->transformedByScript = 1; } return;
    case 1: if (propertyNumber(e, v, &n)) { D(e, dd)->ty = twipsFromPixels(isFinite(n) ? n : -1.0 / 0.0); D(e, dd)->transformedByScript = 1; } return;
    case 2: if (propertyNumber(e, v, &n)) setScaleX(e, D(e, dd), n); return;
    case 3: if (propertyNumber(e, v, &n)) setScaleY(e, D(e, dd), n); return;
    case 6: if (propertyNumber(e, v, &n)) D(e, dd)->alpha = isFinite(n) ? n / 100 : 0; return;
    case 7: if (propertyNumber(e, v, &n)) D(e, dd)->visible = n != 0; return;
    case 10:
      if (propertyNumber(e, v, &n)) {
        n = fmod(n, 360.0);
        if (n < -180) n += 360; else if (n > 180) n -= 360;
        setRotation(e, D(e, dd), n);
      }
      return;
    case 13: setName(e, dd, toStr(e, v)); return;
    case 19: {
      i32 q = lowerOf(e, toStr(e, v));
      if (q == N_low) e->quality = 0; else if (q == N_medium) e->quality = 1; else if (q == N_high) e->quality = 2; else if (q == N_best) e->quality = 3;
      return;
    }
    case 4: case 5: case 11: case 12: case 14: case 15: case 20: case 21: return;
    default: (void)d; fail(e, 14, idx); return;
  }
}
HD void setProp(Env *e, i32 obj, i32 name, V value) {
  if (strLen(e, name) == 0) return;
  i32 dd = dobjOf(e, obj);
  i32 ln = lowerOf(e, name);
  i32 p = findProp(e, obj, ln);
  if (dd >= 0 && p < 0) { i32 idx = displayIndex(ln); if (idx >= 0) { setDisplayProperty(e, dd, idx, value); return; } }
  if (p >= 0) { if (!(e->props[p].attrs & READ_ONLY)) e->props[p].value = value; }
  else addProp(e, obj, ln, name, value, 0);
}

// ------------------------------------------------------------------------------------------- calls
#include "combo_events.h"
HD V callNative(Env *e, i32 id, i32 self, V *args, i32 nargs, i32 fnObj);
HD V execFunction(Env *e, i32 fnObj, V thisV, V *args, i32 nargs);
HD V call(Env *e, i32 fnObj, V thisV, V *args, i32 nargs) {
  Obj *f = &e->objs[fnObj];
  if (f->kind != K_FUNC) return V_UNDEF;
  if (f->d > 0) return callNative(e, f->d, coerceToObject(e, thisV), args, nargs, fnObj);
  if (!e->combo.enabled) return execFunction(e, fnObj, thisV, args, nargs);
  i32 comboName=e->P->sec[S_FUNCS][f->a*8];
  if(comboName!=N_f_Punch&&comboName!=N_f_PunchHit&&comboName!=N_f_PunchReset&&comboName!=N_f_Damage)
    return execFunction(e,fnObj,thisV,args,nargs);
  ComboCall event=comboBefore(e,fnObj,args,nargs);
  V result=execFunction(e,fnObj,thisV,args,nargs);
  comboAfter(e,event);
  return result;
}
HD V callMethod(Env *e, i32 obj, i32 name, V *args, i32 nargs) {
  i32 dd = dobjOf(e, obj);
  if (dd >= 0 && D(e, dd)->removed) return V_UNDEF;
  i32 p = obj; V fn = V_UNDEF; bool found = false;
  for (i32 depth = 0; p >= 0 && depth < 255; depth++) {
    if (getLocalStored(e, p, name, &fn)) { found = true; break; }
    p = e->objs[p].proto;
  }
  if (!found || VTAG(fn) != T_OBJ) return V_UNDEF;
  return call(e, VID(fn), vobj(obj), args, nargs);
}
HD i32 makeArray(Env *e, V *items, i32 n);
HD V construct(Env *e, i32 ctor, V *args, i32 nargs) {
  Obj *c = &e->objs[ctor];
  if (c->kind != K_FUNC) return V_UNDEF;
  V proto = getProp(e, ctor, N_prototype);
  i32 obj = newObj(e, VTAG(proto) == T_OBJ ? VID(proto) : -1, K_PLAIN);
  defineValue(e, obj, N___constructor__, vobj(ctor), DONT_ENUM);
  c = &e->objs[ctor];
  if (c->d > 0) {
    i32 nid = c->d;
    if (nid == NF_OBJECT) { if (nargs > 0 && VTAG(args[0]) == T_OBJ) return args[0]; return vobj(obj); }
    if (nid == NF_ARRAY) return vobj(makeArray(e, (nargs == 1 && isNum(args[0])) ? args : args, (nargs == 1 && isNum(args[0])) ? 0 : nargs));
    if (nid == NF_SOUND) { e->objs[obj].kind = K_SOUND; return vobj(obj); }
    if (nid == NF_COLOR) { e->objs[obj].kind = K_COLOR; return vobj(obj); }
    return vobj(obj);
  }
  execFunction(e, ctor, vobj(obj), args, nargs);
  return vobj(obj);
}

HD i32 makeFunctionObj(Env *e, i32 fn, i32 scope, i32 pool, i32 baseRef, i32 native) {
  i32 o = newObj(e, e->pFunction, K_FUNC);
  e->objs[o].a = fn; e->objs[o].b = scope; e->objs[o].c = pool; e->objs[o].d = native; e->objs[o].num = (double)baseRef;
  i32 proto = newObj(e, e->pObject, K_PLAIN);
  defineValue(e, proto, N_constructor, vobj(o), DONT_ENUM);
  defineValue(e, o, N_prototype, vobj(proto), DONT_ENUM);
  return o;
}
HD i32 makeArray(Env *e, V *items, i32 n) {
  i32 a = newObj(e, e->pArray, K_ARRAY);
  for (i32 i = 0; i < n; i++) defineValue(e, a, numberToStr(e, i), items[i], 0);
  defineValue(e, a, N_length, vnum(n), DONT_ENUM);
  return a;
}
