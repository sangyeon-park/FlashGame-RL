// Activation: bytecode loop, variables, scope chain, function calls (avm.cjs Activation).
#pragma once
#include "vm.h"

HDI V *regSlot(Env *e, Act *a, i32 id) {
  if (a->regCount >= 0) return id < a->regCount ? &e->regStack[a->regBase + id] : 0;
  return id < 4 ? &e->registers[id] : 0;
}
HDI i32 targetClipOrRoot(Env *e, Act *a) { return a->targetClip >= 0 ? a->targetClip : avm1Root(e, a->baseClip); }
HD i32 scopeAlloc(Env *e, Act *a, i32 parent, i32 cls, i32 values) { return newScope(e, parent, cls, values); }
HD i32 newTargetScope(Env *e, Act *a, i32 parent, i32 clipObj) {
  Scope p = e->scopes[parent];
  i32 s = scopeAlloc(e, a, p.parent, p.cls, p.values);
  if (p.cls == SC_TARGET) e->scopes[s].values = clipObj;
  else if (p.parent >= 0) { i32 np = newTargetScope(e, a, p.parent, clipObj); e->scopes[s].parent = np; }
  return s;
}
HDI i32 objectOf(Env *e, i32 dd) { return D(e, dd)->obj >= 0 ? D(e, dd)->obj : newObj(e, -1, K_PLAIN); }

HD i32 parseLevelId(Env *e, const u8 *s, i32 n) {
  i32 i = 0; bool neg = false;
  if (i < n && s[i] == '-') { neg = true; i++; }
  i32 id = 0;
  for (; i < n && s[i] >= '0' && s[i] <= '9'; i++) id = (i32)((u32)id * 10u + (u32)(s[i] - '0'));
  return neg ? (i32)(0u - (u32)id) : id;
}
HD i32 resolveTargetPath(Env *e, Act *a, i32 root, i32 start, i32 pathStr, bool firstElement, bool handleThis) {
  i32 n = strLen(e, pathStr);
  if (n == 0) return start;
  i32 object = start;
  bool isSlash = false;
  i32 pos = 0;
  if (strPtr(e, pathStr)[0] == '/') { pos = 1; firstElement = false; object = objectOf(e, root); isSlash = true; }
  while (pos < n) {
    const u8 *s = strPtr(e, pathStr);
    while (pos < n && s[pos] == ':') pos++;
    if (pos >= n) break;
    V val;
    i32 rem = n - pos;
    bool parent = (rem == 2 && s[pos] == '.' && s[pos + 1] == '.') ||
                  (rem >= 3 && s[pos] == '.' && s[pos + 1] == '.' && (s[pos + 2] == '/' || s[pos + 2] == ':'));
    if (parent) {
      if (rem >= 3 && s[pos + 2] == '/') isSlash = true;
      pos += 3;
      i32 dd = dobjOf(e, object);
      if (dd >= 0 && D(e, dd)->parent >= 0) val = vobj(D(e, D(e, dd)->parent)->obj);
      else return -1;
    } else {
      i32 k = pos;
      for (; k < n; k++) {
        u8 c = s[k];
        if (c == ':') break;
        if (c == '.' && !isSlash) break;
        if (c == '/') { isSlash = true; break; }
      }
      i32 name = intern(e, s + pos, k - pos);
      s = strPtr(e, pathStr);
      i32 nl = k - pos;
      pos = k + 1;
      i32 lower = lowerOf(e, name);
      const u8 *ls = strPtr(e, lower);
      bool lev = nl >= 6 && ls[0] == '_' && ((ls[1] == 'l' && ls[2] == 'e' && ls[3] == 'v' && ls[4] == 'e' && ls[5] == 'l') || (ls[1] == 'f' && ls[2] == 'l' && ls[3] == 'a' && ls[4] == 's' && ls[5] == 'h'));
      if (handleThis && strEqBytes(e, name, "this")) val = a->thisV;
      else if (firstElement && strEqBytes(e, name, "_root")) val = vobj(D(e, avm1Root(e, a->baseClip))->obj);
      else if (firstElement && lev) {
        i32 lv = levelOf(e, parseLevelId(e, strPtr(e, name) + 6, nl - 6));
        val = lv >= 0 ? vobj(D(e, lv)->obj) : V_UNDEF;
      } else {
        i32 dd = dobjOf(e, object);
        i32 child = (dd >= 0 && isClip(e, dd)) ? childByName(e, dd, lower) : -1;
        if (child >= 0) {
          if (D(e, child)->obj >= 0) val = vobj(D(e, child)->obj);
          else { i32 p = D(e, child)->parent; val = (p >= 0 && D(e, p)->obj >= 0) ? vobj(D(e, p)->obj) : V_UNDEF; }
        } else val = getProp(e, object, name);
      }
    }
    firstElement = false;
    i32 o = asObject(e, val);
    if (o < 0) return -1;
    object = o;
  }
  return object;
}
HD i32 resolveTargetDisplayObject(Env *e, Act *a, i32 start, V target, bool allowEmpty) {
  if (VTAG(target) == T_OBJ && dobjOf(e, VID(target)) >= 0) return dobjOf(e, VID(target));
  i32 path = toStr(e, target);
  if (!allowEmpty && strLen(e, path) == 0) return -1;
  i32 o = resolveTargetPath(e, a, avm1Root(e, start), objectOf(e, start), path, true, false);
  return o >= 0 ? dobjOf(e, o) : -1;
}
// CallableValue: holder >= 0 means Callable(holder, value).
struct CV { i32 holder; V value; };
HD CV scopeResolve(Env *e, Act *a, i32 scope, i32 name, bool topLevel) {
  CV r; Scope *s = &e->scopes[scope];
  if (vmHasProperty(e, s->values, name)) { r.holder = s->values; r.value = getProp(e, s->values, name); return r; }
  if (s->parent >= 0) {
    i32 values = s->values;
    CV res = scopeResolve(e, a, s->parent, name, false);
    if (topLevel && res.holder < 0 && res.value == V_UNDEF && hasOwnProperty(e, values, name)) {
      r.holder = values; r.value = getProp(e, objectOf(e, avm1Root(e, a->baseClip)), name); return r;
    }
    return res;
  }
  r.holder = -1; r.value = V_UNDEF; return r;
}
HD CV resolveName(Env *e, Act *a, i32 name) {
  if (lowerOf(e, name) == N_this) { CV r; r.holder = -1; r.value = a->thisV; return r; }
  return scopeResolve(e, a, a->scope, name, true);
}
HD i32 lastSep(Env *e, i32 path) {
  i32 n = strLen(e, path); const u8 *s = strPtr(e, path);
  for (i32 i = n - 1; i >= 0; i--) if (s[i] == ':' || s[i] == '.') return i;
  return -1;
}
HD bool hasSlash(Env *e, i32 path) { i32 n = strLen(e, path); const u8 *s = strPtr(e, path); for (i32 i = 0; i < n; i++) if (s[i] == '/') return true; return false; }
HD CV getVariable(Env *e, Act *a, i32 path) {
  CV r; r.holder = -1; r.value = V_UNDEF;
  i32 start = targetClipOrRoot(e, a);
  i32 sep = lastSep(e, path);
  if (sep >= 0) {
    if (sep == 0) return r;
    i32 head = intern(e, strPtr(e, path), sep);
    i32 var = intern(e, strPtr(e, path) + sep + 1, strLen(e, path) - sep - 1);
    for (i32 s = a->scope; s >= 0; s = e->scopes[s].parent) {
      i32 obj = resolveTargetPath(e, a, avm1Root(e, start), e->scopes[s].values, head, true, true);
      if (obj >= 0 && vmHasProperty(e, obj, var)) { r.holder = obj; r.value = getProp(e, obj, var); return r; }
    }
    return r;
  }
  if (hasSlash(e, path)) {
    for (i32 s = a->scope; s >= 0; s = e->scopes[s].parent) {
      i32 obj = resolveTargetPath(e, a, avm1Root(e, start), e->scopes[s].values, path, false, false);
      if (obj >= 0) { r.value = vobj(obj); return r; }
    }
  }
  return resolveName(e, a, path);
}
HD void scopeSet(Env *e, i32 scope, i32 name, V value) {
  Scope *s = &e->scopes[scope];
  i32 dd = dobjOf(e, s->values);
  bool removed = dd >= 0 ? D(e, dd)->removed : false;
  if (!removed && (s->cls == SC_TARGET || vmHasProperty(e, s->values, name))) setProp(e, s->values, name, value);
  else if (s->parent >= 0) scopeSet(e, s->parent, name, value);
  else setProp(e, s->values, name, value);
}
HD void setVariable(Env *e, Act *a, i32 path, V value) {
  i32 start = targetClipOrRoot(e, a);
  if (strLen(e, path) == 0) return;
  if (strEqBytes(e, path, "this")) { a->thisV = value; return; }
  i32 sep = lastSep(e, path);
  if (sep >= 0) {
    i32 head = intern(e, strPtr(e, path), sep);
    i32 var = intern(e, strPtr(e, path) + sep + 1, strLen(e, path) - sep - 1);
    for (i32 s = a->scope; s >= 0; s = e->scopes[s].parent) {
      i32 obj = resolveTargetPath(e, a, avm1Root(e, start), e->scopes[s].values, head, true, true);
      if (obj >= 0) { setProp(e, obj, var, value); return; }
    }
    return;
  }
  scopeSet(e, a->scope, path, value);
}
HD void defineLocal(Env *e, Act *a, i32 name, V value) {
  if (e->scopes[a->scope].cls != SC_LOCAL && lastSep(e, name) >= 0) { setVariable(e, a, name, value); return; }
  setProp(e, e->scopes[a->scope].values, name, value);
}
HD void setTarget(Env *e, Act *a, i32 target) {
  i32 base = a->baseClip, clip;
  if (strLen(e, target) == 0) clip = base;
  else {
    i32 o = resolveTargetPath(e, a, avm1Root(e, base), objectOf(e, base), target, true, false);
    clip = (o >= 0 && dobjOf(e, o) >= 0 && !D(e, base)->removed) ? dobjOf(e, o) : -1;
  }
  a->targetClip = clip;
  a->scope = newTargetScope(e, a, a->scope, objectOf(e, targetClipOrRoot(e, a)));
}
HD i32 popArgs(Env *e, i32 n, V *out) {
  i32 count = n < e->sp ? n : e->sp;
  for (i32 i = 0; i < count; i++) {
    V v = e->stack[--e->sp];
    if (VTAG(v) == T_REF) { i32 o = resolveRef(e, VID(v)); out[i] = o >= 0 ? vobj(o) : v; } else out[i] = v;
  }
  return count;
}
HD void gotoFrameValue(Env *e, Act *a, i32 clip, V value, bool stop, i32 sceneOffset);
HD void removeDisplayObject(Env *e, i32 dd) {
  DObj *d = D(e, dd);
  if (d->depth >= AVM_DEPTH_BIAS && d->depth < AVM_MAX_REMOVE_DEPTH && !d->removed) {
    if (d->parent >= 0 && isClip(e, d->parent)) removeChild(e, d->parent, dd);
  }
}
HD i32 traceLine(Env *e, i32 s) {
  if (!e->traceBuf) return 0;
  i32 n = strLen(e, s); const u8 *p = strPtr(e, s);
  if (e->traceLen + n + 1 > e->traceCap) { fail(e, 15, n); return 0; }
  for (i32 i = 0; i < n; i++) e->traceBuf[e->traceLen++] = (char)p[i];
  e->traceBuf[e->traceLen++] = '\n';
  e->traceCount++;
  return 1;
}
HD u32 rngNext(Env *e);

HD V runBlock(Env *e, Act *a, i32 block);
HD V execFunction(Env *e, i32 fnObj, V thisV, V *args, i32 nargs) {
  Act *caller = (Act *)e->current;
  Obj f = e->objs[fnObj];
  const i32 *fn = e->P->sec[S_FUNCS] + f.a * 8;
  i32 flags = fn[4], registerCount = fn[3];
  i32 thisObj = VTAG(thisV) == T_OBJ ? VID(thisV) : -1;
  i32 target = caller ? targetClipOrRoot(e, caller) : e->root;
  i32 thisDo = (thisObj >= 0 && dobjOf(e, thisObj) >= 0) ? dobjOf(e, thisObj) : target;
  i32 resolved = resolveRef(e, (i32)f.num);
  i32 baseClip = resolved >= 0 ? dobjOf(e, resolved) : thisDo;
  Act act;
  act.caller = caller;
  act.scopeMark = 0; act.escaped = false;
  i32 locals = newObj(e, -1, K_PLAIN);
  act.scope = scopeAlloc(e, &act, f.b, SC_LOCAL, locals);
  act.pool = f.c; act.baseClip = baseClip; act.targetClip = baseClip; act.callee = fnObj;
  act.thisV = (flags & 3) ? (caller ? caller->thisV : V_UNDEF) : thisV;
  if (e->regTop + registerCount > e->cap.regs) { fail(e, 16, e->regTop); return V_UNDEF; }
  act.regBase = e->regTop; act.regCount = registerCount;
  e->regTop += registerCount;
  for (i32 i = 0; i < registerCount; i++) e->regStack[act.regBase + i] = V_UNDEF;
  i32 r = 1;
  if (flags & 0x1) { if (r < registerCount) e->regStack[act.regBase + r] = (flags & 0x2) ? V_UNDEF : thisV; r++; }
  if (!(flags & 0x8) || (flags & 0x4)) {
    if (fn[7] || (flags & 0x4)) {
      i32 arr = makeArray(e, args, nargs);
      defineValue(e, arr, N_callee, vobj(fnObj), DONT_ENUM);
      defineValue(e, arr, N_caller, (caller && caller->callee >= 0) ? vobj(caller->callee) : V_NULL, DONT_ENUM);
      if (flags & 0x4) { if (r < registerCount) e->regStack[act.regBase + r] = vobj(arr); r++; }
      else defineValue(e, locals, N_arguments, vobj(arr), 0);
    } else if (flags & 0x4) r++;
  }
  if (flags & 0x10) { if (r < registerCount) e->regStack[act.regBase + r] = V_UNDEF; r++; }
  if (flags & 0x40) { if (r < registerCount) e->regStack[act.regBase + r] = vobj(D(e, avm1Root(e, baseClip))->obj); r++; }
  if (flags & 0x80) { i32 p = D(e, baseClip)->parent; if (p >= 0) { if (r < registerCount) e->regStack[act.regBase + r] = vobj(D(e, p)->obj); r++; } }
  if (flags & 0x100) { if (r < registerCount) e->regStack[act.regBase + r] = vobj(e->globals); r++; }
  const i32 *params = e->P->sec[S_PARAMS] + fn[2] * 2;
  for (i32 i = 0; i < fn[1]; i++) {
    V v = i < nargs ? args[i] : V_UNDEF;
    i32 reg = params[i * 2];
    if (reg) { if (reg < registerCount) e->regStack[act.regBase + reg] = v; }
    else defineValue(e, locals, params[i * 2 + 1], v, 0);
  }
  V result = runBlock(e, &act, fn[5]);
  e->regTop = act.regBase;
  if (!act.escaped) {
    // Nothing captured the local scope: release it now (GC would find it unreachable).
    freeObj(e, locals);
  }
  return result;
}
