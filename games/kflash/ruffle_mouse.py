"""Run an instrumented SWF (games/kflash/harness.cjs) in Ruffle web 0.6.0 with mouse input on an ideal clock.

The page shows the stage at 1:1 (player element = stage size, devicePixelRatio 1) and drives Ruffle's
requestAnimationFrame from a virtual clock (capture_clock.js): every iteration advances exactly one
frame duration, so each Ruffle tick runs one frame. Mouse events are synthetic primary-pointer events
dispatched synchronously on Ruffle's canvas between ticks; the harness reports one line per frame via
FSCommand, which Ruffle delivers synchronously to the page. Events scheduled for tick t are delivered
after the frame that reported S<t> - the same contract as games/kflash/run_engine.cjs.
"""
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from games.dadnme.ruffle_trace import RUFFLE_WEB

HERE = Path(__file__).resolve().parent
# Chromium's restricted ports (net/base/port_util.cc).
UNSAFE_PORTS = {1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95, 101, 102, 103, 104, 109,
                110, 111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526, 530,
                531, 532, 540, 548, 554, 556, 563, 587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045,
                4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080}
CLOCK_JS = HERE/'capture_clock.js'


def swf_header(data):
    """(width, height, frame_rate) of a SWF (FWS or CWS)."""
    import zlib
    body = data if data[:3] == b'FWS' else data[:8] + zlib.decompress(data[8:])
    nbits = body[8] >> 3
    bits = ''.join(f'{b:08b}' for b in body[8:8 + (5 + 4*nbits + 7)//8])
    vals = [int(bits[5 + i*nbits:5 + (i+1)*nbits], 2) for i in range(4)]
    vals = [v - (1 << nbits) if v >= 1 << (nbits - 1) else v for v in vals]
    pos = 8 + (5 + 4*nbits + 7)//8
    rate = body[pos + 1] + body[pos]/256
    return (vals[1] - vals[0])//20, (vals[3] - vals[2])//20, rate


class RuffleSession:
    """A Ruffle web page playing one movie on the virtual clock. Use as a context manager."""

    def __init__(self, movie_bytes, *, seed_clock=1_700_000_000_000, frame_rate=None, capture_audio=False,
                 renderer=None, timeout=90, remote_files=None, pin_date=True, scale=1):
        self.movie = movie_bytes
        # {absolute URL: bytes} served in place of the (blocked) network, e.g. a resource SWF the game
        # loads from its original host; every other external request is refused.
        self.remote_files = dict(remote_files or {})
        self.pin_date = pin_date
        self.width, self.height, rate = swf_header(movie_bytes)
        self.frame_rate = frame_rate or rate
        self.seed_clock = seed_clock
        self.capture_audio = capture_audio
        self.renderer = renderer
        self.timeout = timeout
        # devicePixelRatio: the canvas (and PNG captures) get scale x the stage pixels; events stay in
        # CSS pixels = stage pixels.
        self.scale = scale
        self.lines = []
        self.console = []

    def __enter__(self):
        files = {'/movie.swf': (self.movie, 'application/x-shockwave-flash')}
        for f in RUFFLE_WEB.iterdir():
            if f.suffix in ('.js', '.wasm'):
                files['/ruffle/'+f.name] = (f.read_bytes(), 'application/wasm' if f.suffix == '.wasm' else 'text/javascript')
        options = dict(url='/movie.swf', autoplay='on', unmuteOverlay='hidden', splashScreen=False, letterbox='off',
                       contextMenu='off', openUrlMode='deny', publicPath='/ruffle/', polyfills=False, logLevel='info',
                       maxExecutionDuration=120, frameRate=self.frame_rate, allowScriptAccess=True)
        if self.renderer:
            options['preferredRenderer'] = self.renderer
        html = ('<!doctype html><html><head><meta charset="utf-8"><script src="/ruffle/ruffle.js"></script></head>'
                '<body style="margin:0;background:black"><script>window.player=RufflePlayer.newest().createPlayer();'
                f'player.style.width="{self.width}px";player.style.height="{self.height}px";player.style.display="block";'
                'document.body.appendChild(player);'
                'player.onFSCommand=(c,a)=>{if(c==="rl")rlLines.push(a);else rlOther.push(c+"|"+a);};'
                f'player.ruffle().load({json.dumps(options)});</script></body></html>')
        files['/'] = (html.encode(), 'text/html')

        class Files(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                data, kind = files.get(self.path.split('?')[0], (b'', 'text/plain'))
                self.send_response(200 if data else 404)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        # Chrome refuses some ports (net::ERR_UNSAFE_PORT); the OS may hand one out (2049 was seen).
        for _ in range(20):
            self.http = ThreadingHTTPServer(('127.0.0.1', 0), Files)
            if self.http.server_port not in UNSAFE_PORTS:
                break
            self.http.server_close()
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(channel='chrome', headless=True, args=[
            '--autoplay-policy=no-user-gesture-required', '--disable-background-timer-throttling',
            '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows'])
        self.tab = self.browser.new_page(viewport=dict(width=self.width, height=self.height), device_scale_factor=self.scale)
        self.tab.add_init_script(f'window.rlSeedClock={int(self.seed_clock)};window.rlCaptureAudio={str(self.capture_audio).lower()};'
                                 f'window.rlPinDate={str(self.pin_date).lower()};')
        self.tab.add_init_script(path=str(CLOCK_JS))
        local = f'http://127.0.0.1:{self.http.server_port}/'
        remote = self.remote_files

        def handle(route):
            url = route.request.url
            if url.startswith(local):
                route.continue_()
            elif url in remote:
                route.fulfill(status=200, body=remote[url], headers={'Content-Type': 'application/x-shockwave-flash'})
            else:
                route.abort()
        self.tab.route('**/*', handle)
        self.tab.on('console', lambda m: self.console.append(f'{m.type}: {m.text}') if len(self.console) < 500 else None)
        self.tab.on('pageerror', lambda e: self.console.append('PAGEERROR '+str(e)))
        self.tab.goto(local)
        self.tab.wait_for_function('window.rlRaf.size>0', polling=50, timeout=self.timeout*1000)
        return self

    def step(self, events=(), capture=False):
        """Deliver mouse/key events ([type, x, y] / ['keydown'|'keyup', keyCode]), advance one frame duration;
        returns (new trace lines, packet)."""
        ms = 1000/self.frame_rate + 0.00001
        packet = self.tab.evaluate(
            '([events, ms, capture]) => {for (const e of events) { if (e[0] === "keydown" || e[0] === "keyup") rlKey(e[0], e[1]); else rlMouse(e[0], e[1], e[2]); }'
            'const b = rlLines.length; rlAdvance(ms); const r = rlRead(capture); r.lines = rlLines.slice(b); return r;}',
            [list(map(list, events)), ms, capture])
        self.lines.extend(packet['lines'])
        return packet['lines'], packet

    def __exit__(self, *exc):
        try:
            self.console.extend('FSCOMMAND '+x for x in self.tab.evaluate('rlOther'))
        except Exception:
            pass
        self.browser.close()
        self.pw.stop()
        self.http.shutdown()


def root_frame(line):
    return float(line.split(',', 2)[1])


def renumber(line, base):
    head, rest = line.split(',', 1)
    return f'S{int(head[1:]) - base},{rest}'


def run(movie_bytes, ticks, schedule, *, sync_frame=0, start_timeout=120, on_frame=None, load_wait_ms=10, info=None,
        allow_holds=False, on_packet=None, **kw):
    """Play until `ticks` trace lines; schedule = {tick: [[type, x, y], ...]}.

    Without sync_frame, tick t is S<t> (tick 0 is not allowed: no events before the first traced
    frame). With sync_frame, ticks count from the first line whose root frame is >= sync_frame and the
    lines are renumbered from S0 (run_engine.cjs does the same), so a preloader held by Ruffle's
    streaming load lines up with the engine.

    Until the first frame runs, every tick is followed by `load_wait_ms` of real time so that the
    movie's (and its imports') fetches finish between the same ticks every run; `info` (a dict) gets
    `launch_ticks`, the ticks before the one that ran the first traced frame (the engine's Player
    launchTicks).

    allow_holds: a movie with a timeline ("stream") sound is kept in sync with its audio track by Ruffle
    (Player::tick adds AudioManager::audio_skew_time to the frame accumulator once the skew reaches the
    web backend's position resolution, i.e. one audio buffer), so an occasional tick runs no frame. With
    allow_holds such ticks are accepted and recorded in info['hold_after_lines']; events stay keyed by
    trace line (each schedule entry is delivered once, after its line), so the line sequence is still
    comparable with the engine, which runs one frame per tick.

    on_packet(tick, packet): called after every tick from the one that ran the sync frame on (tick 0),
    including ticks that ran no frame, with the tick's PNG capture and PCM chunks (for recordings);
    packet['lines'] holds the trace lines that tick produced. Ticks before tick 0 report tick None.
    """
    if not sync_frame and (schedule.get('0') or schedule.get(0)):
        raise ValueError('events before the first traced frame are not supported')
    with RuffleSession(movie_bytes, **kw) as s:
        idle, t0, steps = 0, time.time(), 0
        base = None if sync_frame else 0
        delivered, holds, sync_step = set(), [], None

        def report(packet):
            if on_packet:
                on_packet(None if sync_step is None else steps - 1 - sync_step, packet)
        while base is None or len(s.lines) - base < ticks:
            key = len(s.lines) - base if base is not None and s.lines else None
            events = schedule.get(str(key), []) if key is not None and key not in delivered else []
            if key is not None:
                delivered.add(key)
            new, packet = s.step(events, capture=bool(on_frame or on_packet))
            steps += 1
            if not new:
                if s.lines and allow_holds and len(holds) < 10000 and holds[-50:].count(len(s.lines)) < 50:
                    holds.append(len(s.lines))
                    if info is not None:
                        info['hold_after_lines'] = holds
                    report(packet)
                    continue
                if s.lines:
                    raise AssertionError(f'no frame ran in a tick after S{len(s.lines)}')
                idle += 1
                report(packet)
                s.tab.wait_for_timeout(load_wait_ms)   # the movie is still being fetched and parsed
                if time.time() - t0 > start_timeout:
                    raise AssertionError('movie never started')
                continue
            if len(new) != 1:
                raise AssertionError(f'{len(new)} frames ran in one tick after S{len(s.lines) - len(new)}')
            if info is not None and 'launch_ticks' not in info:
                info['launch_ticks'] = steps - 1
                info['first_line_clock'] = packet['clock']
            if base is None and root_frame(new[0]) >= sync_frame:
                base = len(s.lines)
            if base is not None and sync_step is None:
                sync_step = steps - 1
            report(packet)
            if on_frame and base is not None:
                on_frame(len(s.lines) - base, packet)
        lines = s.lines if base == 0 else [renumber(x, base) for x in s.lines[base - 1:]]
        return lines[:ticks], s.console


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('movie')
    p.add_argument('ticks', type=int)
    p.add_argument('output')
    p.add_argument('--schedule')
    a = p.parse_args()
    schedule = json.loads(Path(a.schedule).read_text()) if a.schedule else {}
    t0 = time.time()
    lines, console = run(Path(a.movie).read_bytes(), a.ticks, schedule)
    Path(a.output).write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    Path(a.output + '.console.txt').write_text('\n'.join(console)+'\n', encoding='utf-8')
    print(f'{len(lines)} lines in {time.time()-t0:.1f}s; {len(console)} console messages')


if __name__ == '__main__':
    main()
