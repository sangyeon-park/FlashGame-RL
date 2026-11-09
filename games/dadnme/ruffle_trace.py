"""Run an instrumented Dad 'n Me SWF in Ruffle web 0.6.0 (headless Chrome) and save its trace lines.

The harness SWF (games/dadnme/harness.cjs, variant 'ruffle') traces one state line per frame;
this collects the first N of them from the browser console.
"""
import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from runtime.paths import PROJECT_ROOT

RUFFLE_WEB = PROJECT_ROOT/'.proof-deps/ruffle-web-0.6.0/pkg/package'
LINE = re.compile(r'(S\d+,\S*)')


def collect(movie, frames, *, frame_rate=None, timeout=1800, log=None, init_script=None, block_external=False):
    files = {'/movie.swf': (Path(movie).read_bytes(), 'application/x-shockwave-flash')}
    for path in RUFFLE_WEB.iterdir():
        if path.suffix in ('.js', '.wasm'):
            files['/ruffle/'+path.name] = (path.read_bytes(), 'application/wasm' if path.suffix == '.wasm' else 'text/javascript')
    options = dict(url='/movie.swf', autoplay='on', unmuteOverlay='hidden', splashScreen=False, letterbox='off',
                   contextMenu='off', openUrlMode='deny', publicPath='/ruffle/', polyfills=False, logLevel='info',
                   maxExecutionDuration=120)
    if frame_rate:
        options['frameRate'] = frame_rate
    page = ('<!doctype html><html><head><meta charset="utf-8"><script src="/ruffle/ruffle.js"></script></head>'
            '<body style="margin:0"><script>const p=window.RufflePlayer.newest().createPlayer();'
            'p.style.width="640px";p.style.height="480px";document.body.appendChild(p);'
            f'p.ruffle().load({json.dumps(options)});</script></body></html>').encode()
    files['/'] = (page, 'text/html')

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

    from playwright.sync_api import sync_playwright
    http = ThreadingHTTPServer(('127.0.0.1', 0), Files)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    lines, other = [], []
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel='chrome', headless=True,
                args=['--disable-background-timer-throttling', '--disable-renderer-backgrounding',
                      '--disable-backgrounding-occluded-windows', '--autoplay-policy=no-user-gesture-required'])
            tab = browser.new_page(viewport={'width': 640, 'height': 480})

            def on_console(message):
                match = LINE.search(message.text)
                if match:
                    lines.append(match.group(1))
                elif len(other) < 200:
                    other.append(f'{message.type}: {message.text}')
            tab.on('console', on_console)
            if init_script:
                tab.add_init_script(init_script)
            if block_external:
                local = f'http://127.0.0.1:{http.server_port}/'
                tab.route('**/*', lambda route: route.continue_() if route.request.url.startswith(local) else route.abort())
            tab.goto(f'http://127.0.0.1:{http.server_port}/')
            start = time.time()
            while len(lines) < frames and time.time() - start < timeout:
                tab.wait_for_timeout(250)
            browser.close()
    finally:
        http.shutdown()
    if log:
        Path(log).write_text('\n'.join(other)+'\n', encoding='utf-8')
    return lines[:frames], other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('movie')
    parser.add_argument('frames', type=int)
    parser.add_argument('output')
    parser.add_argument('--frame-rate', type=float)
    args = parser.parse_args()
    lines, other = collect(args.movie, args.frames, frame_rate=args.frame_rate, log=args.output+'.console.txt')
    Path(args.output).write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
    print(f'{len(lines)} trace lines; {len(other)} other console messages')


if __name__ == '__main__':
    main()
