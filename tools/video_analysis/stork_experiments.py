"""Walk the Stork: reproducible numbers for the video.

Physics is the exact frame order of the original onClipEvent(enterFrame):
    xx += xs; xs = bi*3; bi += .002; bs += +-bi; (death test on old angle);
    bs += (b/3)*bi/100; b = wrap(b+bs)
Everything here is a simulation of that arithmetic, not a Ruffle run.
"""
import json
import math
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/video/data"
OUT.mkdir(parents=True, exist_ok=True)
FPS = 30.0
SAFE_LO, SAFE_HI = -110.0, 80.0


def wrap(a):
    a = math.fmod(a, 360.0)
    if a < -180.0:
        a += 360.0
    elif a > 180.0:
        a -= 360.0
    return a


class Stork:
    __slots__ = ("b", "v", "q", "xx", "xs", "frame", "dead")

    def __init__(self):
        self.b, self.v, self.q, self.xx, self.xs, self.frame, self.dead = 0.0, 1.0, 1.0, 0.0, 0.0, 0, False

    def copy(self):
        s = Stork.__new__(Stork)
        s.b, s.v, s.q, s.xx, s.xs, s.frame, s.dead = self.b, self.v, self.q, self.xx, self.xs, self.frame, self.dead
        return s

    def step(self, a):
        self.xx += self.xs
        self.xs = self.q * 3
        self.q += 0.002
        self.v += a * self.q
        if self.b < SAFE_LO or self.b > SAFE_HI:
            self.dead = True
            return
        self.v += (self.b / 3.0) * self.q / 100.0
        self.b = wrap(self.b + self.v)
        self.frame += 1

    @property
    def metres(self):
        return math.floor(self.xx * 3 / 550)


def distance_at(frames):
    s = Stork()
    for _ in range(frames):
        s.xx += s.xs
        s.xs = s.q * 3
        s.q += 0.002
    return s.xx * 3 / 550


def distance_closed(frames):
    # xx = sum_{t=0}^{frames-2} 3*(1+.002 t), the first xs is zero
    n = frames - 1
    return 3 * (n + 0.002 * n * (n - 1) / 2) * 3 / 550


def fixed_input(a):
    s = Stork()
    while not s.dead and s.frame < 100000:
        s.step(a)
    return s.frame, s.metres


def tap_table():
    """How many polls does a tap of d ms hit? Polls every 1000/30 ms, uniform phase."""
    t = 1000 / 30
    rows = []
    for d in (10, 16, 20, 30, 33.34, 40, 50, 60, 66.67, 80, 100, 120):
        k = math.floor(d / t)
        p_high = d / t - k
        rows.append({"tap_ms": d, "frames_low": k, "p_low": round(1 - p_high, 3), "frames_high": k + 1, "p_high": round(p_high, 3)})
    return rows


def difficulty_table():
    rows = []
    for q in (1, 1.5, 2, 3, 5, 10, 20, 50, 100, 180, 190, 360):
        frames = round((q - 1) / 0.002)
        grow = math.sqrt(q / 300)
        rows.append({
            "q": q,
            "frame": frames,
            "minutes": round(frames / FPS / 60, 2),
            "distance_m": round(distance_closed(frames), 1),
            "walk_speed_m_per_s": round(q * 3 * 3 / 550 * FPS, 3),
            "one_frame_tap_deg_per_s": round(q * FPS, 1),
            "efold_ms": round(1000 / FPS / grow, 1),
            "torque_share_at_edge": round(80 / 300, 3),
        })
    return rows


def collapse_check():
    """At q=180k left and right coincide modulo 360; at q=360k all three actions coincide."""
    out = []
    for target in (180, 360, 540, 720):
        frame = round((target - 1) / 0.002)
        q = 1 + frame * 0.002
        base_b, base_v = 10.0, 3.0
        results = {}
        for a, name in ((-1, "left"), (0, "none"), (1, "right")):
            v = base_v + a * q + (base_b / 3) * q / 100
            results[name] = round(wrap(base_b + v), 6)
        out.append({"q": round(q, 6), "frame": frame, "minutes": round(frame / FPS / 60, 1), "distance_m": round(distance_closed(frame)), "next_angle": results})
    return out


def ballistic_margin(s, horizon):
    """Angle reached if no key is pressed for the next horizon frames (no wrap handling needed at low q)."""
    b, v, q = s.b, s.v, s.q
    for _ in range(horizon):
        q += 0.002
        v += (b / 3) * q / 100
        b = b + v
    return b


class Hand:
    """A finger: fixed reaction latency, tap length with jitter, random press phase against 30 Hz polling."""

    def __init__(self, rng, latency_ms, tap_ms, tap_sigma_ms, gap_ms):
        self.rng, self.latency_ms, self.tap_ms, self.sigma, self.gap_ms = rng, latency_ms, tap_ms, tap_sigma_ms, gap_ms

    def tap_frames(self):
        t = 1000 / FPS
        d = max(1.0, self.rng.gauss(self.tap_ms, self.sigma))
        phase = self.rng.random() * t
        # polls at k*t, press interval [phase, phase+d)
        return math.ceil((phase + d) / t) - math.ceil(phase / t)


def run_human_model(hand, k=0.5, target=0.0, cap=2000000):
    """Perfect brain, imperfect hand.

    The brain watches the unstable coordinate e = b + v/h, h = sqrt(q/300), which is exact for the
    linearised falling mode. A one-frame tap moves e by sqrt(300 q). It taps when |e| exceeds k times
    that step. The brain sees the state `latency` frames ago and rolls it forward with what it commanded,
    so a noiseless hand fully cancels the delay. The finger's error stays unobserved until the delay passes.
    """
    t = 1000 / FPS
    latency = int(round(hand.latency_ms / t))
    s = Stork()
    history = []
    commanded = []
    applied_left = applied_dir = cooldown = pending_expected = pending_dir = 0
    expected_frames = max(1, round(hand.tap_ms / t))
    gap_frames = max(1, round(hand.gap_ms / t))
    while not s.dead and s.frame < cap:
        history.append((s.b, s.v, s.q))
        if len(history) > latency + 1:
            history.pop(0)
        if cooldown == 0 and applied_left == 0:
            b, v, q = history[0]
            for a in (commanded[-latency:] if latency else []):
                q += 0.002
                v += a * q
                v += (b / 3) * q / 100
                b = wrap(b + v)
            h = math.sqrt(q / 300)
            error = (b - target) + math.remainder(v, 360) / h
            step = math.sqrt(300 * q)
            if abs(error) > k * step * expected_frames:
                direction = -1 if error > 0 else 1
                applied_left = hand.tap_frames()
                applied_dir = direction
                pending_expected = expected_frames
                pending_dir = direction
                cooldown = gap_frames
        a = applied_dir if applied_left > 0 else 0
        if applied_left > 0:
            applied_left -= 1
        commanded.append(pending_dir if pending_expected > 0 else 0)
        if len(commanded) > latency + 2:
            commanded.pop(0)
        if pending_expected > 0:
            pending_expected -= 1
        if cooldown > 0:
            cooldown -= 1
        s.step(a)
    return s


def survival_stats(label, runs, seed, **hand_kwargs):
    best = None
    for k in (0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.3):
        values = []
        for i in range(runs):
            rng = random.Random(seed * 1000 + i)
            s = run_human_model(Hand(rng, **hand_kwargs), k=k, cap=1000000)
            values.append(s.xx * 3 / 550)
        values.sort()
        median = values[len(values) // 2]
        if best is None or median > best["median_m"]:
            best = {
                "label": label,
                "k": k,
                "median_m": round(median, 1),
                "p10_m": round(values[len(values) // 10], 1),
                "p90_m": round(values[len(values) * 9 // 10], 1),
                "max_m": round(values[-1], 1),
                **hand_kwargs,
            }
    return best


def one_frame_error_table():
    rows = []
    for q in (1, 2, 3, 5, 10, 15, 21.33, 30, 40.33, 50, 100):
        frame = round((q - 1) / 0.002)
        rows.append({"q": q, "seconds": round(frame / FPS, 1), "distance_m": round(distance_closed(frame), 1),
                     "one_frame_error_deg": round(math.sqrt(300 * q), 1)})
    return rows


def beam_search(frames, width=64, seed_state=None):
    """Frame-perfect planner: beam over the three real actions, score by smallest safety margin and low speed."""
    start = seed_state or Stork()
    beam = [start]
    for _ in range(frames):
        next_beam = []
        for s in beam:
            for a in (-1, 0, 1):
                n = s.copy()
                n.step(a)
                if not n.dead and SAFE_LO <= n.b <= SAFE_HI:
                    next_beam.append(n)
        if not next_beam:
            return beam[0], False
        next_beam.sort(key=lambda n: abs(n.b + 15) + 4 * abs(math.remainder(n.v, 360)))
        kept, seen = [], set()
        for n in next_beam:
            key = (round(n.b, 3), round(math.remainder(n.v, 360), 3))
            if key in seen:
                continue
            seen.add(key)
            kept.append(n)
            if len(kept) >= width:
                break
        beam = kept
    return beam[0], True


def main():
    report = {}
    report["no_input"] = dict(zip(("frames", "metres"), fixed_input(0)))
    report["always_left"] = dict(zip(("frames", "metres"), fixed_input(-1)))
    report["always_right"] = dict(zip(("frames", "metres"), fixed_input(1)))
    report["tap_table"] = tap_table()
    report["difficulty"] = difficulty_table()
    report["collapse"] = collapse_check()
    report["one_frame_error"] = one_frame_error_table()

    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    hands = [
        ("frame-exact finger, no delay (control)", dict(latency_ms=0, tap_ms=33.34, tap_sigma_ms=0, gap_ms=33.34)),
        ("frame-exact finger, one tap per 3 frames", dict(latency_ms=0, tap_ms=33.34, tap_sigma_ms=0, gap_ms=100)),
        ("no delay, 50 ms tap +-8", dict(latency_ms=0, tap_ms=50, tap_sigma_ms=8, gap_ms=100)),
        ("no delay, 80 ms tap +-15", dict(latency_ms=0, tap_ms=80, tap_sigma_ms=15, gap_ms=130)),
        ("200 ms delay, frame-exact tap", dict(latency_ms=200, tap_ms=33.34, tap_sigma_ms=0, gap_ms=33.34)),
        ("200 ms delay, 50 ms tap +-8", dict(latency_ms=200, tap_ms=50, tap_sigma_ms=8, gap_ms=100)),
        ("200 ms delay, 80 ms tap +-15", dict(latency_ms=200, tap_ms=80, tap_sigma_ms=15, gap_ms=130)),
        ("250 ms delay, 100 ms tap +-20", dict(latency_ms=250, tap_ms=100, tap_sigma_ms=20, gap_ms=160)),
    ]
    report["human_model"] = []
    for i, (label, kwargs) in enumerate(hands):
        row = survival_stats(label, runs, i + 1, **kwargs)
        report["human_model"].append(row)
        print(row, flush=True)

    # One-pixel-style butterfly: same policy, a single tap one frame longer
    (OUT / "stork.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("no_input", "always_left", "always_right", "collapse")}, indent=0))
    for row in report["difficulty"]:
        print(row)
    for row in report["tap_table"]:
        print(row)


if __name__ == "__main__":
    main()
