"""Human-readable training status for terminals and redirected logs alike."""
import math
import os
import shutil
import sys
import textwrap
import time
from pathlib import Path


def live_terminal(stream):
    """Enable VT cursor control for a real Windows console, never for a file."""
    if not getattr(stream, 'isatty', lambda: False)():
        return False
    if os.name != 'nt':
        return True
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        handle = msvcrt.get_osfhandle(stream.fileno())
        mode = wintypes.DWORD()
        return bool(kernel.GetConsoleMode(handle, ctypes.byref(mode))
                    and kernel.SetConsoleMode(handle, mode.value | 0x0004))
    except (AttributeError, OSError, ValueError):
        return False


def number(value, digits=2):
    if value is None:
        return "-"
    value = float(value)
    return f"{value:.{digits}f}" if math.isfinite(value) else "-"


def duration(seconds):
    if seconds is None or not math.isfinite(float(seconds)):
        return "-"
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def evaluation_summary(metrics):
    if not metrics:
        return "pending"
    fields = []
    step = metrics.get("global_step")
    if step is not None:
        fields.append(f"step={int(step):,}")
    fields.append(f"return={number(metrics.get('ep_return'))}")
    if "distance_m" in metrics:
        fields.append(f"distance={number(metrics['distance_m'])}m")
    if "mean_step_reward" in metrics:
        fields.append(f"reward/frame={number(metrics['mean_step_reward'], 4)}")
    if metrics.get('match_win_rate') is not None:
        fields.append(f"match-win={number(100 * metrics['match_win_rate'], 1)}%")
        fields.append(f"levels={metrics.get('levels_swept', 0)}/13")
    elif metrics.get("clear_rate") is not None:
        fields.append(f"clean={number(100 * metrics['clear_rate'], 1)}%")
    if metrics.get("finish_time_seconds") is not None:
        fields.append(f"finish={number(metrics['finish_time_seconds'])}s (30Hz)")
    elif metrics.get("frames") is not None:
        fields.append(f"frames={number(metrics['frames'], 0)}")
    episodes = metrics.get("episodes", [])
    reasons = sorted({e.get("termination_reason") for e in episodes if e.get("termination_reason")})
    if reasons:
        fields.append("end=" + ",".join(reasons))
    return " | ".join(fields)


def format_progress(status):
    step, total = int(status.get("global_step", 0)), int(status.get("total_timesteps", 0))
    fraction = min(1., max(0., step / total)) if total else 0.
    bar = "#" * int(20 * fraction) + "-" * (20 - int(20 * fraction))
    elapsed = status.get("elapsed_seconds", 0.)
    speed = status.get("timesteps_per_second")
    if speed is None:
        speed = step / elapsed if elapsed and elapsed > 0 else 0.
    eta = status.get("remaining_seconds_estimate")
    if eta is None and speed > 0:
        eta = max(0, total - step) / speed
    lines = [f"[{status.get('algorithm', 'train').upper()} {status.get('state', 'running')}] "
             f"[{bar}] {100*fraction:.1f}% | {step:,}/{total:,} steps | "
             f"elapsed={duration(elapsed)} | ETA={duration(eta)} | {number(speed, 0)} steps/s"]
    lines.append("  Latest eval: " + evaluation_summary(status.get("latest_eval")))
    lines.append("  Best model:  " + evaluation_summary(status.get("best_eval")))
    if status.get('best_fast_eval'):
        lines.append("  Best fast:   " + evaluation_summary(status['best_fast_eval']))
    if status.get("observed_clean_episodes") is not None:
        count = status.get("episodes", status.get("episode_count", 0))
        lines.append(f"  Training completions (clean landing / ended episodes): {status['observed_clean_episodes']:,}/{count:,}")
    return "\n".join(lines)


class TrainingProgress:
    def __init__(self, output, interval=10., *, enabled=True, stream=None, clock=None, live=None):
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("progress interval must be finite and positive")
        self.output = Path(output)
        self.interval = interval
        self.enabled = enabled
        self.stream = stream if stream is not None else sys.stdout
        self.clock = clock or time.monotonic
        self.last_print = None
        self.live = live_terminal(self.stream) if live is None else live
        self.display_rows = 0
        self.latest_status = None

    def due(self):
        return self.enabled and (self.last_print is None or self.clock() - self.last_print >= self.interval)

    def phase(self, state, **changes):
        """Replace the panel while evaluation runs, without adding log clutter."""
        if self.latest_status is not None:
            self.publish(dict(self.latest_status, state=state, **changes), force=True)

    def _render(self, text):
        if not self.live:
            print(text, file=self.stream, flush=True)
            return
        try:
            width = os.get_terminal_size(self.stream.fileno()).columns
        except (AttributeError, OSError, ValueError):
            width = shutil.get_terminal_size().columns
        # Wrap explicitly so cursor movement counts physical rows correctly.
        lines = []
        for line in text.splitlines():
            lines.extend(textwrap.wrap(line, width=max(10, width - 1),
                                       replace_whitespace=False, subsequent_indent='  ') or [''])
        if self.display_rows:
            self.stream.write(f'\033[{self.display_rows}F\033[J')
        self.stream.write('\n'.join(lines) + '\n')
        self.stream.flush()
        self.display_rows = len(lines)

    def publish(self, status, *, force=False, new_best=False):
        if not self.enabled:
            return
        now = self.clock()
        if not force and not new_best and self.last_print is not None and now - self.last_print < self.interval:
            return
        panel = format_progress(status)
        if self.live and status.get('best_eval'):
            panel += f"\n  Best checkpoint: {(self.output / 'best.pt').resolve()}"
        elif new_best:
            panel += f"\n  New best checkpoint: {(self.output / 'best.pt').resolve()}"
        self._render(panel)
        self.last_print = now
        self.latest_status = dict(status)
