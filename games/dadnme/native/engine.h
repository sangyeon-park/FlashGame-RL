// Data model: program image, per-environment arena, values, strings, objects, display objects, GC.
// Mirrors flash.cjs / avm.cjs / movieclip.cjs (which mirror Ruffle cac5c99).
#pragma once
#include "core.h"

// ------------------------------------------------------------------------------------------- program
enum { S_STROFF, S_STRBYTES, S_STRLOWER, S_STRHASH, S_CHARS, S_SPRITES, S_LABELFRAMES, S_FRAMES, S_TAGS, S_CLIPACTIONS,
  S_BLOCKS, S_INS, S_PUSHVALS, S_DOUBLES, S_POOLS, S_POOLSTRS, S_FUNCS, S_PARAMS, S_EXPORTS, S_BUTTONRECS, S_LABELS,
  S_LABELCLASS, S_META, S_COUNT };
enum { CH_NONE, CH_SHAPE, CH_MORPH, CH_TEXT, CH_BITMAP, CH_EDITTEXT, CH_BUTTON, CH_SPRITE, CH_SOUND, CH_FONT };
enum { TG_PLACE = 1, TG_REMOVE = 2, TG_ACTION = 3 };
#define TAG_STRIDE 24
#define CHAR_STRIDE 8
#define SPRITE_STRIDE 6

struct Prog {
  const i32 *sec[S_COUNT];
  i32 len[S_COUNT];
  i32 nStr, nChars, nSprites, nBlocks, nFuncs, hashSize, swfBytes, rootSprite, nNames;
};
HD void progBind(Prog *p, const i32 *image) {
  for (int s = 0; s < S_COUNT; s++) { p->sec[s] = image + image[2 + 2 * s]; p->len[s] = image[3 + 2 * s]; }
  const i32 *m = p->sec[S_META];
  p->nStr = m[0]; p->nChars = m[1]; p->nSprites = m[2]; p->nBlocks = m[3]; p->nFuncs = m[4]; p->hashSize = m[5];
  p->swfBytes = m[6]; p->rootSprite = m[7]; p->nNames = m[8];
}

// ------------------------------------------------------------------------------------------- values
typedef u64 V;
enum { T_UNDEF = 0xfffa, T_NULL = 0xfffb, T_BOOL = 0xfffc, T_STR = 0xfffd, T_OBJ = 0xfffe, T_REF = 0xffff };
#define VTAG(v) ((u32)((v) >> 48))
#define MKV(t, x) (((u64)(t) << 48) | (u64)(u32)(x))
#define V_UNDEF MKV(T_UNDEF, 0)
#define V_NULL MKV(T_NULL, 0)
#define V_TRUE MKV(T_BOOL, 1)
#define V_FALSE MKV(T_BOOL, 0)
#define VID(v) ((i32)(u32)(v))
HDI V vnum(double d) { return d != d ? 0x7ff8000000000000ULL : dbits(d); }
HDI bool isNum(V v) { return VTAG(v) < 0xfffa; }
HDI double numOf(V v) { return bitsd(v); }
HDI V vbool(bool b) { return b ? V_TRUE : V_FALSE; }
HDI V vstr(i32 id) { return MKV(T_STR, id); }
HDI V vobj(i32 id) { return MKV(T_OBJ, id); }

// ------------------------------------------------------------------------------------------- arena structs
enum { K_FREE, K_PLAIN, K_CLIP, K_FUNC, K_BOXED, K_ARRAY, K_SOUND, K_COLOR, K_EDITTEXT, K_BUTTON };
struct Obj { i32 proto, kind, a, b, c, d, firstProp, mark; double num; };
struct Prop { i32 owner, key, name, attrs, next, pad; V value; };
struct Scope { i32 parent, cls, values, mark; };
enum { SC_GLOBAL, SC_TARGET, SC_LOCAL };
struct Ref { i32 path, cached, mark, next; };
enum { DK_FREE, DK_GRAPHIC, DK_EDITTEXT, DK_BUTTON, DK_CLIP };
struct DObj {
  i32 kind, charId, sprite, uid, parent, depth, name, lname, obj;
  float a, b, c, d; i32 tx, ty;
  i32 cx[8];
  i32 ratio, clipDepth, placeFrame;
  u8 scaleRotCached, transformedByScript, placedByScript, instantiatedByTimeline, removed, pendingRemoval, hasExplicitName, isLevel;
  u8 visible, playing, initialized, postInstantiated, inExecList, hasPendingRemovals, loopQueued, mark;
  double rotationDeg, scaleXPct, scaleYPct, skew, alpha;
  i32 currentFrame, tagPos, clipActionsFirst, clipActionsCount, nextExec;
  i32 render, renderCount, renderCap, depthArr, depthCount, depthCap;
  i32 pathStr, pathEpoch, ref, freeNext;
};
struct QA { i32 clip, type, block, obj, name, isUnload; };
enum { QA_NORMAL, QA_INIT, QA_CONSTRUCT, QA_METHOD };

struct Caps { i32 objs, props, propHash, scopes, refs, dobjs, ints, dstrs, dstrBytes, dstrHash, stack, queue, regs; };

enum { COMBO_K=9, COMBO_HISTORY=12, COMBO_ALPHABET=7,
       COMBO_FEATURES=2*COMBO_K+3+COMBO_HISTORY*COMBO_ALPHABET+COMBO_K+1+1,
       // v3: counts, damage shares (+unrecognised), time since use, history, pending, idle, chain damage.
       COMBO3_FEATURES=COMBO_K+(COMBO_K+1)+COMBO_K+COMBO_HISTORY*COMBO_ALPHABET+COMBO_K+1+1+1,
       COMBO4_FEATURES=COMBO3_FEATURES+COMBO_K+1+COMBO_K,
       COMBO5_FEATURES=COMBO3_FEATURES+COMBO_K };
struct ComboState {
  bool enabled; i32 version, context, actor, length, tokens[COMBO_HISTORY], pending, pendingLength, lastAttack;
  i32 counts[COMBO_K], completions, accepted, attributedHits, lastUse[COMBO_K];
  double budget, decay, paid;
  // v3: bonus = scale * chain damage * (1 - family share of the last ~window hp dealt).
  double scale, window, chainDamage, damage, memory[COMBO_K+1];
  // v4: a fixed bonus * decay^(sections already credited to that family) for the first chain of a
  // family in each checkpoint section (at most cap families per section, chain >= minDamage hp).
  // `decay` is shared with v2. Damage memory is kept for the observation only.
  double bonus, minDamage; i32 cap, segment, segCredited, segUsed[COMBO_K], credited[COMBO_K];
  // v5: every chain (>= minDamage hp) of family k earns bonus * min(gap, rotation) / rotation, where gap counts
  // the qualifying chains since k's previous one (rotation for its first). Repeating one family earns bonus/rotation.
  // lengthWeight > 0 scales that by max(1, lengthWeight * matched pattern length), so one long combo is not
  // worth less than the short combos it contains.
  i32 rotation, chainIndex, lastChain[COMBO_K]; double lengthWeight;
  // Extra base reward for clearing the level (on top of the fixed 5), so the bonus scale does not drown it.
  double clearBonus;
  // Multiplier on the v5 bonus while a boss is alive (0: the boss fight earns no combo bonus).
  double bossScale; bool bossActive;
  // Penalty per full health bar the player loses while a boss is alive (immediate signal; the clear is far away).
  double bossHurt;
  // Partial credit for the two 7-input families: a chain that lands the opening of a juggle (exactly AAAA then S)
  // or a knife loop (AAAS then A) without finishing it earns prefixBonus * bonus * that family's rotation factor.
  // Openings rotate like families: the gap counts from the later of the family's last chain and its last opening.
  // prefixLadder: openings also count one input deeper (AAAAS S, AAASA S) at twice the credit, and a finished
  // 7-input combo keeps its opening credit, so every extra input pays more than stopping.
  // juggleStart: with the ladder, four As that land (no family yet) already open a juggle at half credit.
  double prefixBonus; i32 prefixJuggle, prefixKnife, prefixLadder, juggleStart, lastOpening[2];  // depths: 0, 4, 5 or 6 inputs
};
struct Env {
  const Prog *P;
  ComboState combo;
  Caps cap;
  Obj *objs; Prop *props; i32 *propHash; Scope *scopes; Ref *refs; DObj *dobjs; i32 *ints;
  i32 *dstrOff, *dstrLen, *dstrLower, *dstrHash; u8 *dstrBytes;
  V *stack; QA *queue[3]; V *regStack;
  u8 *scratch; u64 scratchTop;
  i32 nObjs, freeObj, liveObjs, nProps, freeProp, liveProps, nScopes, freeScope, liveScopes, nRefs, freeRef, liveRefs;
  i32 nDobjs, freeDobj, liveDobjs, nInts, intFree[16], nDstr, dstrUsed, regTop;
  i32 sp, qHead[3], qTail[3];
  V registers[4];
  i32 constantPool;  // pool id or -1
  i32 globals, globalScope;
  i32 pObject, pFunction, pArray, pNumber, pString, pBoolean, pMovieClip, pSound, pColor;
  i32 root, execHead, instanceCounter, quality, uidCounter, pathEpoch;
  u32 keys[8];
  u32 rngU, rngCalls;
  i32 frameCount, error, errorDetail;
  i32 propsSinceGc;
  void *current;  // Activation*
  // trace output (host validation): last line written to a caller buffer
  char *traceBuf; i32 traceCap, traceLen, traceCount;
};
HD void fail(Env *e, int code, int detail) { if (!e->error) { e->error = code; e->errorDetail = detail; } }

// ------------------------------------------------------------------------------------------- strings
HDI const Prog *P(Env *e) { return e->P; }
HD i32 strLen(Env *e, i32 id) {
  if (id < e->P->nStr) return e->P->sec[S_STROFF][id + 1] - e->P->sec[S_STROFF][id];
  return e->dstrLen[id - e->P->nStr];
}
HD const u8 *strPtr(Env *e, i32 id) {
  if (id < e->P->nStr) return (const u8 *)e->P->sec[S_STRBYTES] + e->P->sec[S_STROFF][id];
  return e->dstrBytes + e->dstrOff[id - e->P->nStr];
}
HDI u32 fnv(const u8 *b, i32 n) { u32 h = 0x811c9dc5u; for (i32 i = 0; i < n; i++) { h ^= b[i]; h *= 0x01000193u; } return h; }
HD bool bytesEq(const u8 *a, const u8 *b, i32 n) { for (i32 i = 0; i < n; i++) if (a[i] != b[i]) return false; return true; }
HD i32 lowerOf(Env *e, i32 id);
// Intern bytes: constant table first, then this environment's dynamic table.
HD i32 intern(Env *e, const u8 *b, i32 n) {
  const Prog *p = e->P;
  u32 h = fnv(b, n);
  i32 mask = p->hashSize - 1;
  for (i32 i = h & mask;; i = (i + 1) & mask) {
    i32 id = p->sec[S_STRHASH][i];
    if (id < 0) break;
    if (strLen(e, id) == n && bytesEq(strPtr(e, id), b, n)) return id;
  }
  i32 dmask = e->cap.dstrHash - 1;
  for (i32 i = h & dmask;; i = (i + 1) & dmask) {
    i32 id = e->dstrHash[i];
    if (id < 0) {
      if (e->nDstr >= e->cap.dstrs || e->dstrUsed + n > e->cap.dstrBytes || e->nDstr * 2 >= e->cap.dstrHash) { fail(e, 1, n); return 0; }
      i32 k = e->nDstr++;
      e->dstrOff[k] = e->dstrUsed; e->dstrLen[k] = n;
      for (i32 j = 0; j < n; j++) e->dstrBytes[e->dstrUsed + j] = b[j];
      e->dstrUsed += n;
      i32 nid = p->nStr + k;
      e->dstrHash[i] = nid;
      e->dstrLower[k] = -1;
      return nid;
    }
    if (strLen(e, id) == n && bytesEq(strPtr(e, id), b, n)) return id;
  }
}
HD i32 lowerOf(Env *e, i32 id) {
  if (id < e->P->nStr) return e->P->sec[S_STRLOWER][id];
  i32 k = id - e->P->nStr;
  if (e->dstrLower[k] >= 0) return e->dstrLower[k];
  i32 n = strLen(e, id);
  const u8 *s = strPtr(e, id);
  bool same = true;
  for (i32 i = 0; i < n; i++) if (s[i] >= 'A' && s[i] <= 'Z') { same = false; break; }
  i32 r;
  if (same) r = id;
  else {
    u8 buf[256];
    if (n > 256) { fail(e, 2, n); return id; }
    for (i32 i = 0; i < n; i++) buf[i] = (s[i] >= 'A' && s[i] <= 'Z') ? s[i] + 32 : s[i];
    r = intern(e, buf, n);
  }
  e->dstrLower[id - e->P->nStr] = r;
  return r;
}
HD i32 concatStr(Env *e, i32 a, i32 b) {
  i32 na = strLen(e, a), nb = strLen(e, b);
  if (nb == 0) return a;
  if (na == 0) return b;
  // Build in the byte arena tail, then intern (re-using the tail when new).
  if (e->dstrUsed + na + nb > e->cap.dstrBytes) { fail(e, 1, na + nb); return 0; }
  u8 *t = e->dstrBytes + e->dstrUsed;
  const u8 *pa = strPtr(e, a), *pb = strPtr(e, b);
  for (i32 i = 0; i < na; i++) t[i] = pa[i];
  for (i32 i = 0; i < nb; i++) t[na + i] = pb[i];
  i32 used = e->dstrUsed;
  e->dstrUsed += na + nb;          // reserve so intern can copy within its own region
  i32 id = intern(e, t, na + nb);
  if (id >= e->P->nStr && e->dstrOff[id - e->P->nStr] == used + na + nb) {
    // new string copied after the reserved tail: move it down
    i32 k = id - e->P->nStr;
    for (i32 i = 0; i < na + nb; i++) e->dstrBytes[used + i] = e->dstrBytes[e->dstrOff[k] + i];
    e->dstrOff[k] = used;
    e->dstrUsed = used + na + nb;
  } else e->dstrUsed = used;
  return id;
}
HD bool strEqBytes(Env *e, i32 id, const char *s) {
  i32 n = 0; while (s[n]) n++;
  return strLen(e, id) == n && bytesEq(strPtr(e, id), (const u8 *)s, n);
}

// Number -> string exactly as Ruffle's f64_to_string (avm1_values.cjs numberToString).
HD double decimalShift(double value, i32 exp) {
  double base = 10.0;
  if (exp > 0) { while (exp > 0) { if (exp & 1) value *= base; exp >>= 1; base *= base; } }
  else { u32 x = (u32)(-(i64)exp); while (x > 0) { if (x & 1) value /= base; x >>= 1; base *= base; } }
  return value;
}
HDI u8 digitStep(double *m) { i32 d = (i32)*m; *m -= (double)d; *m *= 10.0; return (u8)('0' + d); }
HD i32 numberToStr(Env *e, double n) {
  u8 buf[48]; i32 len = 0;
  if (isNaN(n)) return intern(e, (const u8 *)"NaN", 3);
  if (n == 1.0 / 0.0) return intern(e, (const u8 *)"Infinity", 8);
  if (n == -1.0 / 0.0) return intern(e, (const u8 *)"-Infinity", 9);
  if (n == 0) return intern(e, (const u8 *)"0", 1);
  if (n >= -2147483648.0 && n <= 2147483647.0 && trunc(n) == n) {
    i64 v = (i64)n; bool neg = v < 0; u64 u = neg ? (u64)(-v) : (u64)v;
    u8 tmp[24]; i32 k = 0;
    do { tmp[k++] = '0' + (u8)(u % 10); u /= 10; } while (u);
    if (neg) buf[len++] = '-';
    while (k) buf[len++] = tmp[--k];
    return intern(e, buf, len);
  }
  bool negative = n < 0;
  if (negative) { n = -n; buf[len++] = '-'; }
  i32 expBase2 = (i32)((dbits(n) >> 52) & 0x7ff) - 1023;
  if (expBase2 == -1023) expBase2 = (i32)((dbits(n * 1.801439850948198e16) >> 52) & 0x7ff) - 1023 - 54;
  i32 exp = (i32)rustRound((double)expBase2 * 0.301029995663981);
  double mantissa = decimalShift(n, -exp);
  if ((i32)mantissa == 0) { exp -= 1; mantissa = decimalShift(n, -exp); }
  if ((i32)mantissa >= 10) { exp += 1; mantissa = decimalShift(n, -exp); }
#define DIGIT() digitStep(&mantissa)
  const i32 MAXP = 15;
  if (exp >= 15) {
    buf[len++] = DIGIT(); buf[len++] = '.';
    for (i32 i = 0; i < MAXP - 1; i++) buf[len++] = DIGIT();
  } else if (exp >= 0) {
    buf[len++] = '0';
    for (i32 i = 0; i <= exp; i++) buf[len++] = DIGIT();
    buf[len++] = '.';
    for (i32 i = 0; i < MAXP - exp - 1; i++) buf[len++] = DIGIT();
    exp = 0;
  } else if (exp >= -5) {
    buf[len++] = '0'; buf[len++] = '0'; buf[len++] = '.';
    for (i32 i = 0; i < -exp - 1; i++) buf[len++] = '0';
    for (i32 i = 0; i < MAXP; i++) buf[len++] = DIGIT();
    exp = 0;
  } else {
    buf[len++] = '0';
    u8 d = DIGIT();
    if (d != '0') buf[len++] = d;
    buf[len++] = '.';
    for (i32 i = 0; i < MAXP - 1; i++) buf[len++] = DIGIT();
  }
  if (DIGIT() >= '5') {
    for (i32 i = len - 1; i >= 0; i--) {
      if (buf[i] == '9') buf[i] = '0';
      else if (buf[i] >= '0') { buf[i] += 1; break; }
    }
  }
#undef DIGIT
  while (len && buf[len - 1] == '0') len--;
  if (len && buf[len - 1] == '.') len--;
  u8 *out = buf; i32 olen = len;
  u8 o2[48];
  if (exp != 0) {
    i32 pos = 0; while (pos < olen && out[pos] == '0') pos++;
    i32 k = 0; for (i32 i = pos; i < olen; i++) o2[k++] = out[i];
    olen = k; out = o2;
    if (!olen) { out[0] = '1'; olen = 1; exp += 1; }
    else {
      i32 r = 0; for (i32 i = olen - 1; i >= 0; i--) if (out[i] != '0') { r = i; break; }
      if (r == 0) { exp += olen - 1; olen = 1; }
    }
    out[olen++] = 'e'; out[olen++] = exp >= 0 ? '+' : '-';
    u32 ue = exp >= 0 ? (u32)exp : (u32)(-exp); u8 tmp[12]; i32 k2 = 0;
    do { tmp[k2++] = '0' + ue % 10; ue /= 10; } while (ue);
    while (k2) out[olen++] = tmp[--k2];
  }
  i32 i = negative ? 1 : 0, start = 0;
  if (out[i] == '0' && (i + 1 >= olen || out[i + 1] != '.')) { if (i > 0) out[i] = out[i - 1]; start = 1; }
  return intern(e, out + start, olen - start);
}

// String -> number (Ruffle string_to_f64 for SWF6).
HD double parseFloatImpl(const u8 *s, i32 n, bool strict) {
  i32 i = 0;
  while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r' || s[i] == 11 || s[i] == 12)) i++;
  bool negative = false;
  if (i < n && s[i] == '-') { negative = true; i++; } else if (i < n && s[i] == '+') i++;
  i32 afterSign = i;
  while (i < n && s[i] >= '0' && s[i] <= '9') i++;
  i32 exp = (i - afterSign) - 1;
  if (i < n && s[i] == '.') { i++; while (i < n && s[i] >= '0' && s[i] <= '9') i++; }
  if (i == afterSign) return 0.0 / 0.0;
  if (i < n && (s[i] == 'e' || s[i] == 'E')) {
    i++;
    bool en = false;
    if (i < n && s[i] == '-') { en = true; i++; } else if (i < n && s[i] == '+') i++;
    i32 x = 0;
    while (i < n && s[i] >= '0' && s[i] <= '9') { x = (i32)((u32)x * 10u + (u32)(s[i] - '0')); i++; }
    if (en) x = (i32)(0u - (u32)x);
    exp = (i32)((u32)exp + (u32)x);
  }
  if (strict && i < n) return 0.0 / 0.0;
  double result = 0.0;
  for (i32 j = afterSign; j < n; j++) {
    u8 c = s[j];
    if (c >= '0' && c <= '9') { result += decimalShift((double)(c - '0'), exp); exp = (i32)((u32)exp - 1u); }
    else if (c == '.') {}
    else break;
  }
  return negative ? -result : result;
}
HD double stringToNumber(Env *e, i32 id) {
  i32 n = strLen(e, id); const u8 *s = strPtr(e, id);
  i32 b0 = (n && (s[0] == '+' || s[0] == '-')) ? 1 : 0;
  i32 radix = 10;
  if (b0 < n && s[b0] == '0') {
    if (b0 + 1 < n && (s[b0 + 1] == 'x' || s[b0 + 1] == 'X')) radix = 16;
    else { bool oct = true; for (i32 i = b0 + 1; i < n; i++) if (s[i] < '0' || s[i] > '7') { oct = false; break; } if (oct) radix = 8; }
  }
  if (radix != 10) {
    i32 k = radix == 16 ? 2 : 0;  // Ruffle strips the first two characters for hex
    bool neg = false;
    if (k < n && s[k] == '-') { neg = true; k++; } else if (k < n && s[k] == '+') k++;
    if (k >= n) return 0.0 / 0.0;
    i32 v = 0;
    for (; k < n; k++) {
      u8 c = s[k]; i32 d;
      if (c >= '0' && c <= '9') d = c - '0'; else if (c >= 'a' && c <= 'z') d = c - 'a' + 10; else if (c >= 'A' && c <= 'Z') d = c - 'A' + 10; else return 0.0 / 0.0;
      if (d >= radix) return 0.0 / 0.0;
      v = (i32)((u32)v * (u32)radix + (u32)d);
    }
    return neg ? (double)(i32)(0u - (u32)v) : (double)v;
  }
  return parseFloatImpl(s, n, true);
}
