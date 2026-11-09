"""Struggling (고군분투): jump windows, ledge snap and solvability of every map pattern, normal and secret mode.

Single-world port of games/struggling/simulator/engine.py with the original SetGame.as addspeed scaling:
jump dy=30a, gravity 3.5a^2 (spin 5.25a^2), spin dy=30+15a, rope dy=15a, rope pull/release 3.5a^2,
scroll speed*a. The rope tip speed (+45,-35), dy floor -20 and rope limits +-30 are not scaled, as in the original.
Secret mode a=1.5. It has not been cross-checked against Ruffle: normal mode follows the validated engine,
the secret mode only follows the ActionScript.
"""
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/video/data"
OUT.mkdir(parents=True, exist_ok=True)
DATA = json.loads((ROOT / "games/struggling/assets/struggling.json").read_text(encoding="utf-8-sig"))
MAPS = {int(k): v for k, v in DATA["map_patterns"].items()}
SPEEDS = [15, 18, 21, 23, 25, 27]
LIMITS = [50, 100, 150, 200, 250, 300]
RUN, JUMP, SHOOT, ROPE, SPIN = range(5)


def block_track(pattern, speed, a, phase=0.0, frames=400):
    """Block list per frame. Deterministic, it does not depend on the cat."""
    s = speed * a
    types, xs = [2] * 6, [float(i * 150) for i in range(6)]
    queue = list(pattern) + [2] * 400
    nextway = phase
    track = []
    index_of_last = None
    spawned = 0
    for frame in range(frames):
        nextway += s
        xs = [x - s for x in xs]
        if nextway >= 150:
            types = types[1:] + [queue.pop(0)]
            xs = xs[1:] + [900 - nextway]
            nextway -= 150
            spawned += 1
        track.append((tuple(types), tuple(xs)))
    return track, s


def on_ground(y, blocks):
    types, xs = blocks
    if not (y + 2.05 >= 353.3 and y - 1.95 <= 403.3):
        return False
    return any(t in (2, 4) and x + 100 >= 198 and x - 100 <= 202 for t, x in zip(types, xs))


def step(state, press, blocks, s, a):
    y, dy, mode, char, rope, button, click, tx, ty = state
    down, up = press and not button, button and not press
    button = press
    if down:
        click = True
    if up:
        click = False
    if down and mode == RUN:
        mode, char, dy = JUMP, 2, 30.0 * a
    elif down and mode == JUMP:
        mode, rope, tx, ty = SHOOT, 1, 212.5, y - 54.4
    dead = False
    snapped = 0.0
    if char == 1:
        dead = not on_ground(y, blocks)
    elif char in (2, 3):
        g = (3.5 if char == 2 else 5.25) * a * a
        if dy > -20:
            dy -= g
        y -= dy
        if dy < 0:
            if mode != SHOOT:
                mode = JUMP
            if y >= 365 and on_ground(y, blocks):
                snapped = y - 365
                y = 365.0
                mode, char, rope, click = RUN, 1, 0, False
            if y > 470:
                dead = True
    rope_cb = rope
    if rope_cb == 1 and not dead:
        if ty > 0:
            tx += 45
            ty -= 35
            caught = 85 <= ty <= 135 and any(
                t == 3 and x - 110 <= tx <= x + 100 for t, x in zip(*blocks))
            if caught:
                mode, char, rope, dy = ROPE, 0, 2, 15.0 * a
                if ty < 125:
                    tx -= 125 - ty - 5
                ty = 125.0
        else:
            rope, mode = 0, JUMP
    if rope_cb == 2 and not dead:
        if y > 550:
            dead = True
        else:
            tx -= s
            rot = math.degrees(math.atan2(ty - (y - 55.95), tx - 214.3)) + 70
            rot = ((rot + 180) % 360) - 180
            spin = False
            if click:
                if dy > -30:
                    dy -= 3.5 * a * a
                if y < 175:
                    spin = True
            elif dy < 30:
                dy += 3.5 * a * a
            if spin:
                mode, char, rope, dy = SPIN, 3, 0, 30.0 + 15.0 * a
            y += dy
            if rot < -70 or tx < 70:
                mode, char, rope, dy = SPIN, 3, 0, 30.0 + 15.0 * a
    return (y, dy, mode, char, rope, button, click, tx, ty), dead, snapped


START = (365.0, 0.0, RUN, 1, 0, False, False, 0.0, 0.0)


def key(state):
    y, dy, mode, char, rope, button, click, tx, ty = state
    return (round(y, 3), round(dy, 3), mode, char, rope, button, click, round(tx, 2), round(ty, 2))


def solve(pattern, speed, a, phase=0.0):
    """Layered search over the held/released button. Returns solved flag, and the share of all reachable
    states of each layer that survive, as a tightness measure."""
    track, s = block_track(pattern, speed, a, phase)
    # Last pattern block index: finished when the first post-pattern ground under the cat is reached.
    frames_needed = int((len(pattern) * 150 + 800) / s) + 45
    layer = {key(START): START}
    min_alive = 10 ** 9
    for frame in range(min(frames_needed, len(track))):
        nxt = {}
        for state in layer.values():
            for press in (False, True):
                n, dead, _ = step(state, press, track[frame], s, a)
                if not dead:
                    nxt[key(n)] = n
        layer = nxt
        min_alive = min(min_alive, len(layer))
        if not layer:
            return False, frame, 0
        if len(layer) > 40000:
            # Keep runners first, then a spread sample. Pruning can only under-report solvability.
            items = list(layer.items())
            items.sort(key=lambda kv: (kv[1][2] != RUN, kv[0]))
            layer = dict(items[:40000])
    solved = any(st[2] == RUN for st in layer.values())
    return solved, frames_needed, min_alive


def jump_window(gaps, speed, a):
    """Press once at frame f, never again. Which f clear a gap of `gaps` empty blocks?"""
    pattern = [2, 2] + [1] * gaps + [2] * 8
    track, s = block_track(pattern, speed, a)
    good, snaps = [], []
    for f in range(0, min(len(track) - 60, int(1200 / s))):
        st = START
        alive = True
        press_frame_done = False
        crossed = False
        worst_snap = 0.0
        for frame in range(int((len(pattern) * 150 + 800) / s)):
            press = frame == f
            st, dead, snapped = step(st, press, track[frame], s, a)
            worst_snap = max(worst_snap, snapped)
            if dead:
                alive = False
                break
        if alive and f < int((900 + 150 * 2) / s):
            good.append(f)
            snaps.append(worst_snap)
    # The first frames jump on safe ground, landing on ground before the gap and dying after it unless
    # the jump really crosses, so every surviving f is a genuine crossing.
    return good, snaps


def main():
    report = {}
    total_frames = sum(l * 150 / s for l, s in zip(LIMITS, SPEEDS))
    report["full_run_frames_estimate"] = round(total_frames)
    report["full_run_minutes"] = round(total_frames / 30 / 60, 2)
    rows = []
    for a, label in ((1.0, "normal"), (1.5, "secret")):
        for speed in SPEEDS:
            for gaps in (1, 2, 3):
                good, snaps = jump_window(gaps, speed, a)
                rows.append({"mode": label, "speed": speed * a, "gaps": gaps, "edge_gap_px": gaps * 150 + 150 - 200,
                             "window_frames": len(good), "window_ms": round(len(good) * 1000 / 30),
                             "max_ledge_snap_px": round(max(snaps), 2) if snaps else None})
    report["jump_windows"] = rows
    for r in rows:
        print(r, flush=True)
    jump_physics = {}
    for a, label in ((1.0, "normal"), (1.5, "secret")):
        for kind, v0, g in (("jump", 30.0 * a, 3.5 * a * a), ("spin", 30.0 + 15.0 * a, 5.25 * a * a)):
            d, y, top, frames = v0, 0.0, 0.0, 0
            while True:
                if d > -20:
                    d -= g
                y += d
                top = max(top, y)
                frames += 1
                if y <= 0 and d < 0:
                    break
            jump_physics[f"{label}_{kind}"] = {"peak_px": round(top, 1), "air_frames": frames}
    report["jump_physics"] = jump_physics
    print(jump_physics, flush=True)
    solvability = []
    for a, label in ((1.0, "normal"), (1.5, "secret")):
        for level, speed in enumerate(SPEEDS):
            pools = [MAPS[0]] + [MAPS[level + 1]]
            seen = set()
            for pool in pools:
                for pattern in pool:
                    t = tuple(pattern)
                    if t in seen:
                        continue
                    seen.add(t)
                    solved, frame, tight = solve(pattern, speed, a)
                    row = {"mode": label, "level": level, "speed": speed * a, "pattern": pattern, "solved": solved,
                           "fail_frame": None if solved else frame, "min_states": tight}
                    solvability.append(row)
                    print(row, flush=True)
    report["solvability"] = solvability
    (OUT / "struggling.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
