"""1920x1080 charts for video editing, drawn with PIL because matplotlib savefig crashes in this conda env."""
import json
import math
import pathlib

from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/video/data"
OUT = ROOT / "docs/video/figures"
OUT.mkdir(parents=True, exist_ok=True)
SURFACE, INK, MUTED, GRID = "#1a1a19", "#f0efec", "#c3c2b7", "#3a3936"
BLUE, ORANGE = "#3987e5", "#d95926"
FONT = "C:/Windows/Fonts/malgun.ttf"
BOLD = "C:/Windows/Fonts/malgunbd.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def canvas(title, subtitle):
    img = Image.new("RGB", (1920, 1080), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((90, 56), title, font=font(52, True), fill=INK)
    d.text((90, 132), subtitle, font=font(28), fill=MUTED)
    return img, d


def bar(d, x0, y0, x1, y1, color):
    d.rounded_rectangle([x0, y0, x1, y1], radius=4, fill=color)


def stork_hands():
    rows = json.loads((DATA / "stork.json").read_text(encoding="utf-8"))["human_model"]
    names = {
        "frame-exact finger, no delay (control)": "지연 0 · 정확히 1프레임 입력",
        "200 ms delay, frame-exact tap": "지연 200ms · 정확히 1프레임 입력",
        "no delay, 50 ms tap +-8": "지연 0 · 50±8ms 탭",
        "no delay, 80 ms tap +-15": "지연 0 · 80±15ms 탭",
        "200 ms delay, 80 ms tap +-15": "지연 200ms · 80±15ms 탭",
        "250 ms delay, 100 ms tap +-20": "지연 250ms · 100±20ms 탭",
    }
    chosen = [next(r for r in rows if r["label"] == k) for k in names]
    img, d = canvas("반응 속도보다 손가락 입력 오차가 더 치명적이다",
                    "같은 규칙 제어기, 조건별 40회 시뮬레이션의 중앙값. 가로축은 로그 눈금 (모델 실험, 실제 사람 기록 아님)")
    left, right, top = 680, 1760, 230
    lo, hi = 10, 100000
    sx = lambda v: left + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (right - left)
    for tick in (10, 100, 1000, 10000, 100000):
        x = sx(tick)
        d.line([x, top - 10, x, 1000], fill=GRID, width=2)
        d.text((x, 1005), f"{tick:,}m", font=font(24), fill=MUTED, anchor="ma")
    h = 92
    gap = 36
    for i, r in enumerate(chosen):
        y = top + i * (h + gap)
        d.text((left - 24, y + h / 2), names[r["label"]], font=font(30), fill=INK, anchor="rm")
        exact = r["tap_sigma_ms"] == 0
        bar(d, left, y, sx(r["median_m"]), y + h, BLUE if exact else ORANGE)
        d.text((sx(r["median_m"]) + 14, y + h / 2), f"{r['median_m']:,.0f}m", font=font(32, True), fill=INK, anchor="lm")
    d.rectangle([90, 190, 112, 212], fill=BLUE)
    d.text((122, 200), "입력 오차 없음", font=font(24), fill=MUTED, anchor="lm")
    d.rectangle([300, 190, 322, 212], fill=ORANGE)
    d.text((332, 200), "입력 오차 있음", font=font(24), fill=MUTED, anchor="lm")
    img.save(OUT / "stork_hand_vs_reaction.png")


def stork_error():
    img, d = canvas("1프레임 실수의 크기: √(300q)도",
                    "키를 1프레임 더 누르면 황새가 쓰러지는 방향의 좌표가 이만큼 밀린다. 오른쪽 안전 한계는 80도")
    left, right, top, bottom = 170, 1780, 230, 960
    q_max = 60
    deg_max = 140
    sx = lambda q: left + q / q_max * (right - left)
    sy = lambda v: bottom - v / deg_max * (bottom - top)
    for v in range(0, 141, 20):
        d.line([left, sy(v), right, sy(v)], fill=GRID, width=2)
        d.text((left - 16, sy(v)), f"{v}°", font=font(24), fill=MUTED, anchor="rm")
    for q in (1, 10, 21.33, 30, 40, 50, 60):
        frame = (q - 1) / 0.002
        n = frame - 1
        dist = 3 * (n + 0.002 * n * (n - 1) / 2) * 3 / 550
        d.text((sx(q), bottom + 14), f"{max(dist, 0):,.0f}m", font=font(24), fill=MUTED, anchor="ma")
    d.text((1000, bottom + 56), "이동 거리 (난이도 q는 거리와 함께 커진다)", font=font(26), fill=MUTED, anchor="ma")
    points = [(sx(q / 10), sy(math.sqrt(300 * q / 10))) for q in range(10, 601)]
    d.line(points, fill=BLUE, width=5, joint="curve")
    d.line([left, sy(80), right, sy(80)], fill=ORANGE, width=3)
    d.text((right - 8, sy(80) - 12), "오른쪽 안전 한계 80°", font=font(28), fill=INK, anchor="rs")
    x, y = sx(21.33), sy(80)
    d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=INK, outline=SURFACE, width=2)
    d.text((x + 20, y + 22), "q 약 21, 약 1,900m 지점", font=font(32, True), fill=INK)
    d.text((x + 20, y + 66), "1프레임 실수가 오른쪽 안전 범위 80°와 같아진다", font=font(28), fill=MUTED)
    img.save(OUT / "stork_one_frame_error.png")


def pikachu():
    original = json.loads((DATA / "pikachu_original.json").read_text(encoding="utf-8"))
    symmetric = json.loads((DATA / "pikachu_symmetric.json").read_text(encoding="utf-8"))
    img, d = canvas("피카츄 배구: 오른쪽 벽 20픽셀이 승률을 바꾼다",
                    "내장 AI끼리 300,000랠리. 왼쪽 AI의 승률 (양쪽 AI 코드는 동일)")
    left, right, top = 480, 1760, 300
    sx = lambda v: left + v * (right - left)
    for v in (0, 0.25, 0.5, 0.75, 1):
        d.line([sx(v), top - 20, sx(v), 840], fill=GRID, width=2)
        d.text((sx(v), 850), f"{int(v * 100)}%", font=font(26), fill=MUTED, anchor="ma")
    rows = [("원본 (오른쪽 벽 x=432)", original["leftWinRate"], ORANGE),
            ("수정 (오른쪽 벽 x=412)", symmetric["leftWinRate"], BLUE)]
    for i, (name, value, color) in enumerate(rows):
        y = top + i * 270
        d.text((left - 24, y + 75), name, font=font(32), fill=INK, anchor="rm")
        bar(d, left, y, sx(value), y + 150, color)
        d.text((sx(value) + 16, y + 75), f"{value * 100:.1f}%", font=font(48, True), fill=INK, anchor="lm")
    share = original["landingX"]["beyondPlayerReachRight"] / original["wins"]["left"]
    d.text((90, 930), f"원본에서 왼쪽이 얻은 점수의 {share * 100:.0f}%는 공이 x>412, 즉 대칭이었다면 존재하지 않을 20픽셀 띠에 떨어져서 나왔다.",
           font=font(30), fill=INK)
    img.save(OUT / "pikachu_wall_asymmetry.png")


def struggling():
    rows = json.loads((DATA / "struggling.json").read_text(encoding="utf-8"))["jump_windows"]
    normal = [r for r in rows if r["mode"] == "normal"]
    img, d = canvas("고군분투: 빨라질수록 점프 타이밍은 오히려 넉넉해진다",
                    "한 번 눌러 구멍을 넘을 수 있는 프레임 수 (일반 모드, 시작 위상 0 기준)")
    left, right, top, bottom = 170, 1780, 240, 950
    speeds = [15, 18, 21, 23, 25, 27]
    v_max = 16
    sx = lambda i: left + 90 + i * (right - left - 300) / 5
    sy = lambda v: bottom - v / v_max * (bottom - top)
    for v in range(0, 17, 4):
        d.line([left, sy(v), right, sy(v)], fill=GRID, width=2)
        d.text((left - 16, sy(v)), f"{v}", font=font(24), fill=MUTED, anchor="rm")
    for i, s in enumerate(speeds):
        d.text((sx(i), bottom + 14), f"속도 {s}", font=font(26), fill=MUTED, anchor="ma")
    labels = {1: ("구멍 1칸", BLUE), 2: ("구멍 2칸", ORANGE), 3: ("구멍 3칸", "#199e70")}
    for gaps, (label, color) in labels.items():
        vals = [next(r["window_frames"] for r in normal if r["speed"] == s and r["gaps"] == gaps) for s in speeds]
        pts = [(sx(i), sy(v)) for i, v in enumerate(vals)]
        d.line(pts, fill=color, width=5, joint="curve")
        for (x, y), v in zip(pts, vals):
            d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=color, outline=SURFACE, width=2)
        x, y = pts[-1]
        d.text((x + 22, y), f"{label}", font=font(30, True), fill=INK, anchor="lm")
        d.text((pts[0][0], pts[0][1] - 18), f"{vals[0]}", font=font(28), fill=INK, anchor="ms")
        d.text((x, y - 18), f"{vals[-1]}", font=font(28), fill=INK, anchor="ms")
    d.text((90, 1020), "1프레임 = 33ms. 구멍 3칸은 속도 21까지 줄 없이 넘을 수 없다.", font=font(26), fill=MUTED)
    img.save(OUT / "struggling_jump_windows.png")


stork_hands()
stork_error()
pikachu()
if (DATA / "struggling.json").exists():
    struggling()
print("done")
