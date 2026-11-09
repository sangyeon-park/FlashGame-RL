// The bytecode loop (avm.cjs Activation.exec).
#pragma once
#include "interp.h"

#define ARGS_MAX 64
HD V runBlock(Env *e, Act *a, i32 block) {
  void *prevCurrent = e->current;
  e->current = a;
  const i32 *b = e->P->sec[S_BLOCKS] + block * 2;
  const i32 *ins = e->P->sec[S_INS] + b[0] * 4;
  i32 n = b[1], pc = 0;
  V result = V_UNDEF;
  V args[ARGS_MAX];
  while (pc < n && !e->error) {
    const i32 *I = ins + pc * 4;
    pc++;
    i32 op = I[0];
    switch (op) {
      case 0x00: goto done;
      case 0x96: {
        const i32 *pv = e->P->sec[S_PUSHVALS] + I[1] * 2;
        for (i32 k = 0; k < I[2]; k++) {
          i32 t = pv[k * 2], v = pv[k * 2 + 1];
          V x = V_UNDEF;
          switch (t) {
            case 0: x = vstr(v); break;
            case 1: x = vnum(((const double *)e->P->sec[S_DOUBLES])[v]); break;
            case 2: x = V_NULL; break;
            case 3: x = V_UNDEF; break;
            case 4: { V *r = regSlot(e, a, v); x = r ? *r : V_UNDEF; break; }
            case 5: x = vbool(v != 0); break;
            case 8: {
              if (a->pool >= 0) {
                const i32 *pool = e->P->sec[S_POOLS] + a->pool * 2;
                x = v < pool[1] ? vstr(e->P->sec[S_POOLSTRS][pool[0] + v]) : V_UNDEF;
              }
              break;
            }
          }
          stackPush(e, x);
        }
        break;
      }
      case 0x17: pop(e); break;
      case 0x88: e->constantPool = I[1]; a->pool = I[1]; break;
      case 0x87: { V v = pop(e); push(e, v); V *r = regSlot(e, a, I[1]); if (r) *r = v; break; }
      case 0x99: pc = I[1]; break;
      case 0x9d: if (toBool(e, pop(e))) pc = I[1]; break;
      case 0x0b: { double x = toNumber(e, pop(e)), y = toNumber(e, pop(e)); push(e, vnum(y - x)); break; }
      case 0x0c: { V x = pop(e), y = pop(e); double yy = toNumber(e, y), xx = toNumber(e, x); push(e, vnum(yy * xx)); break; }
      case 0x0d: { double x = toNumber(e, pop(e)), y = toNumber(e, pop(e)); push(e, vnum(y / x)); break; }
      case 0x3f: { double x = toNumber(e, pop(e)), y = toNumber(e, pop(e)); push(e, vnum(fmod(y, x))); break; }
      case 0x50: push(e, vnum(toNumber(e, pop(e)) + 1)); break;
      case 0x51: push(e, vnum(toNumber(e, pop(e)) - 1)); break;
      case 0x18: push(e, vnum((double)toI32(e, pop(e)))); break;
      case 0x47: {
        V x = toPrimitive(e, pop(e)), y = toPrimitive(e, pop(e));
        if (VTAG(x) == T_STR || VTAG(y) == T_STR) {
          i32 sy = VTAG(y) == T_STR ? VID(y) : toStr(e, y);
          i32 sx = VTAG(x) == T_STR ? VID(x) : toStr(e, x);
          push(e, vstr(concatStr(e, sy, sx)));
        } else { double yy = toNumber(e, y); double xx = toNumber(e, x); push(e, vnum(yy + xx)); }
        break;
      }
      case 0x10: { V x = pop(e), y = pop(e); bool by = toBool(e, y), bx = toBool(e, x); push(e, vbool(by && bx)); break; }
      case 0x11: { V x = pop(e), y = pop(e); bool by = toBool(e, y), bx = toBool(e, x); push(e, vbool(by || bx)); break; }
      case 0x12: push(e, vbool(!toBool(e, pop(e)))); break;
      case 0x48: { V x = pop(e), y = pop(e); i32 r = abstractLt(e, y, x); push(e, r < 0 ? V_UNDEF : vbool(r)); break; }
      case 0x67: { V x = pop(e), y = pop(e); i32 r = abstractLt(e, x, y); push(e, r < 0 ? V_UNDEF : vbool(r)); break; }
      case 0x49: { V x = pop(e), y = pop(e); push(e, vbool(abstractEq(e, y, x))); break; }
      case 0x60: { i32 x = toI32(e, pop(e)), y = toI32(e, pop(e)); push(e, vnum(x & y)); break; }
      case 0x61: { i32 x = toI32(e, pop(e)), y = toI32(e, pop(e)); push(e, vnum(x | y)); break; }
      case 0x62: { i32 x = toI32(e, pop(e)), y = toI32(e, pop(e)); push(e, vnum(y ^ x)); break; }
      case 0x63: { i32 x = toI32(e, pop(e)) & 31, y = toI32(e, pop(e)); push(e, vnum((i32)((u32)y << x))); break; }
      case 0x64: { i32 x = (i32)((u32)toI32(e, pop(e)) & 31u), y = toI32(e, pop(e)); push(e, vnum(y >> x)); break; }
      case 0x65: { u32 x = (u32)toI32(e, pop(e)) & 31u; u32 y = (u32)toI32(e, pop(e)); push(e, vnum((double)(y >> x))); break; }
      case 0x4c: { V v = pop(e); push(e, v); push(e, v); break; }
      case 0x30: {
        i32 mx = asI32(toNumber(e, pop(e)));
        push(e, vnum(mx > 0 ? (double)(rngNext(e) % (u32)mx) : 0));
        break;
      }
      case 0x1c: { i32 path = toStr(e, pop(e)); CV cv = getVariable(e, a, path); stackPush(e, cv.value); break; }
      case 0x1d: { V value = pop(e); i32 path = toStr(e, pop(e)); setVariable(e, a, path, value); break; }
      case 0x3c: { V value = pop(e); i32 name = toStr(e, pop(e)); defineLocal(e, a, name, value); break; }
      case 0x4e: { i32 name = toStr(e, pop(e)); i32 obj = coerceToObject(e, pop(e)); stackPush(e, getProp(e, obj, name)); break; }
      case 0x4f: { V value = pop(e); i32 name = toStr(e, pop(e)); i32 obj = coerceToObject(e, pop(e)); setProp(e, obj, name, value); break; }
      case 0x3d: {
        i32 fnName = toStr(e, pop(e));
        u32 numArgs = toUint32(toNumber(e, pop(e)));
        if (numArgs > ARGS_MAX) { fail(e, 17, (i32)numArgs); break; }
        i32 nargs = popArgs(e, (i32)numArgs, args);
        CV cv = getVariable(e, a, fnName);
        V res = V_UNDEF;
        if (VTAG(cv.value) == T_OBJ) {
          i32 t = targetClipOrRoot(e, a);
          res = call(e, VID(cv.value), cv.holder >= 0 ? vobj(cv.holder) : (D(e, t)->obj >= 0 ? vobj(D(e, t)->obj) : V_UNDEF), args, nargs);
        }
        stackPush(e, res);
        if (D(e, a->baseClip)->removed) goto done;
        break;
      }
      case 0x52: {
        V methodName = pop(e), objVal = pop(e);
        u32 numArgs = toUint32(toNumber(e, pop(e)));
        if (numArgs > ARGS_MAX) { fail(e, 17, (i32)numArgs); break; }
        i32 nargs = popArgs(e, (i32)numArgs, args);
        if (objVal == V_UNDEF || objVal == V_NULL) { stackPush(e, V_UNDEF); break; }
        i32 obj = coerceToObject(e, objVal);
        i32 name = methodName == V_UNDEF ? N_EMPTY : toStr(e, methodName);
        V res = strLen(e, name) == 0 ? call(e, obj, V_UNDEF, args, nargs) : callMethod(e, obj, name, args, nargs);
        stackPush(e, res);
        if (D(e, a->baseClip)->removed) goto done;
        break;
      }
      case 0x40: {
        i32 fnName = toStr(e, pop(e));
        u32 numArgs = toUint32(toNumber(e, pop(e)));
        if (numArgs > ARGS_MAX) { fail(e, 17, (i32)numArgs); break; }
        i32 nargs = popArgs(e, (i32)numArgs, args);
        i32 ctor = coerceToObject(e, resolveName(e, a, fnName).value);
        stackPush(e, construct(e, ctor, args, nargs));
        if (D(e, a->baseClip)->removed) goto done;
        break;
      }
      case 0x43: {
        double num = toNumber(e, pop(e));
        V res = V_UNDEF;
        if (!(num < 0 || num > 2147483647.0)) {
          i32 obj = newObj(e, e->pObject, K_PLAIN);
          i32 cnt = (i32)trunc(num);
          for (i32 k = 0; k < cnt; k++) { V value = pop(e); i32 name = toStr(e, pop(e)); setProp(e, obj, name, value); }
          res = vobj(obj);
        }
        stackPush(e, res);
        break;
      }
      case 0x3e: result = pop(e); goto done;
      case 0x9b: case 0x8e: {
        const i32 *fn = e->P->sec[S_FUNCS] + I[1] * 8;
        i32 bc = objectOf(e, a->baseClip);
        i32 baseRef = newRef(e, dobjPath(e, a->baseClip), bc);
        for (Act *x = a; x; x = x->caller) x->escaped = true;
        i32 fo = makeFunctionObj(e, I[1], a->scope, a->pool, baseRef, -1);
        if (strLen(e, fn[0])) defineLocal(e, a, fn[0], vobj(fo)); else push(e, vobj(fo));
        break;
      }
      case 0x81: { i32 c = a->targetClip; if (c >= 0 && isClip(e, c)) gotoFrame(e, c, I[1] + 1, true); break; }
      case 0x8c: {
        i32 c = a->targetClip;
        if (c >= 0 && isClip(e, c)) { i32 f = frameLabelToNumber(e, c, I[1]); if (f >= 0) gotoFrame(e, c, f, true); }
        break;
      }
      case 0x9f: { i32 c = targetClipOrRoot(e, a); if (isClip(e, c)) { V frame = pop(e); gotoFrameValue(e, a, c, frame, !I[1], I[2]); } break; }
      case 0x04: { i32 c = a->targetClip; if (c >= 0 && isClip(e, c)) { DObj *d = D(e, c); if (d->currentFrame < spriteRow(e, d->sprite)[0]) gotoFrame(e, c, d->currentFrame + 1, true); } break; }
      case 0x06: { i32 c = a->targetClip; if (c >= 0 && isClip(e, c)) D(e, c)->playing = 1; break; }
      case 0x07: { i32 c = a->targetClip; if (c >= 0 && isClip(e, c)) D(e, c)->playing = 0; break; }
      case 0x09: break;
      case 0x26: { V v = pop(e); traceLine(e, v == V_UNDEF ? N_undefined : toStr(e, v)); break; }
      case 0x83: break;
      case 0x9a: pop(e); pop(e); break;
      case 0x8b: setTarget(e, a, I[1]); break;
      case 0x20: {
        V target = pop(e);
        if (D(e, a->baseClip)->removed) { a->targetClip = -1; break; }
        if (target == V_UNDEF) a->targetClip = a->baseClip;
        else { setTarget(e, a, toStr(e, target)); break; }
        a->scope = newTargetScope(e, a, a->scope, objectOf(e, a->targetClip >= 0 ? a->targetClip : a->baseClip));
        break;
      }
      case 0x22: {
        double idx = toNumber(e, pop(e)); V path = pop(e);
        i32 clip = a->targetClip >= 0 ? resolveTargetDisplayObject(e, a, a->targetClip, path, true) : resolveTargetDisplayObject(e, a, a->baseClip, path, false);
        V res = V_UNDEF;
        if (clip >= 0 && isFinite(idx) && idx > -1 && trunc(idx) < 22) res = getDisplayProperty(e, clip, (i32)trunc(idx));
        stackPush(e, res);
        break;
      }
      case 0x23: {
        V value = pop(e); double idx = toNumber(e, pop(e)); V path = pop(e);
        i32 clip = a->targetClip >= 0 ? resolveTargetDisplayObject(e, a, a->targetClip, path, true) : resolveTargetDisplayObject(e, a, a->baseClip, path, false);
        if (clip >= 0 && isFinite(idx) && idx > -1 && trunc(idx) < 22) setDisplayProperty(e, clip, (i32)trunc(idx), value);
        break;
      }
      case 0x25: {
        V target = pop(e);
        i32 clip = resolveTargetDisplayObject(e, a, targetClipOrRoot(e, a), target, true);
        if (clip >= 0) {
          removeDisplayObject(e, clip);
          if (a->targetClip >= 0 && D(e, a->targetClip)->removed) {
            a->targetClip = a->baseClip;
            a->scope = newTargetScope(e, a, a->scope, objectOf(e, targetClipOrRoot(e, a)));
          }
        }
        break;
      }
      default: fail(e, 18, op); break;
    }
  }
done:
  e->current = prevCurrent;
  return result;
}
