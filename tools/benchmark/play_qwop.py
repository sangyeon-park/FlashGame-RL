"""Play original QWOP with the shared in-game elapsed-time display."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

from runtime.paths import resource_path


def make_handler():
    source = resource_path('games/qwop/html/assets/QWOP.min.js').read_text(encoding='utf-8')
    # Wait for the native start input instead of accumulating pre-start torque.
    boot = '''globalThis.registry=i;
      const nativeUpdate=i.Main.prototype.update;
      i.Main.prototype.update=function(dt){
        if(this.firstClick&&this.playTimer)return nativeUpdate.call(this,dt);
      };
      u.main();globalThis.app=u'''
    if source.count('u.main()') != 1:
        raise RuntimeError('Cannot locate the original QWOP startup')
    source = source.replace('u.main()', boot)
    game_html = b'''<!doctype html><html><head><meta charset="utf-8">
      <title>QWOP - manual play</title>
      <style>html,body{margin:0;padding:0;background:#111;overflow:hidden}</style>
      </head><body><div id="gameContent"></div>
      <script src="/howler.js"></script><script src="/play_timer.js"></script>
      <script src="/QWOP.min.js"></script>
      <script>
      // The bundled Howler predates modern autoplay restrictions.
      function resumeAudio(){
        const ctx=globalThis.Howler?.ctx;
        if(ctx?.state==='suspended')ctx.resume();
      }
      window.addEventListener('pointerdown',resumeAudio,true);
      window.addEventListener('keydown',resumeAudio,true);
      (function ready(){
        const game=globalThis.app?._game;
        if(game?.doneLoading)installQWOPPlayTimer(game,registry);
        else setTimeout(ready,20);
      })();</script></body></html>'''
    # Scale the containing frame, keeping the game's own viewport and input
    # coordinates at 640x400. Native renderer/physics need no resize patch.
    html = b'''<!doctype html><html><head><meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1">
      <title>QWOP - manual play</title>
      <style>
        html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#111}
        body{display:grid;place-items:center}
        #stage{position:relative}
        iframe{position:absolute;left:0;top:0;width:640px;height:400px;
          border:0;transform-origin:0 0;display:block}
      </style></head><body><div id="stage">
      <iframe name="qwop" title="QWOP" src="/game" allow="autoplay; fullscreen"></iframe>
      </div><script>
        function fit(){
          const scale=Math.min(innerWidth/640,innerHeight/400);
          const stage=document.getElementById('stage');
          stage.style.width=(640*scale)+'px';stage.style.height=(400*scale)+'px';
          stage.firstElementChild.style.transform='scale('+scale+')';
        }
        addEventListener('resize',fit);fit();
      </script></body></html>'''
    routes = {
        '/': (html, 'text/html; charset=utf-8'),
        '/game': (game_html, 'text/html; charset=utf-8'),
        '/QWOP.min.js': (source.encode('utf-8'), 'text/javascript'),
        '/play_timer.js': (resource_path('games/qwop/html/runtimes/play_timer.js').read_bytes(), 'text/javascript'),
        '/howler.js': (resource_path('RL/measurements/qwop_timing_20261005/howler.js').read_bytes(), 'text/javascript'),
        '/assets/assetbundle.parcel': (resource_path('games/qwop/html/assets/assetbundle.parcel').read_bytes(), 'application/octet-stream'),
        '/config.json': (b'{}', 'application/json'),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            value = routes.get(self.path.split('?', 1)[0])
            if value is None:
                self.send_error(404)
                return
            data, kind = value
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=0, help='Local port; 0 selects an available port')
    parser.add_argument('--no-browser', action='store_true', help='Print the URL without opening a browser')
    args = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', args.port), make_handler()) as server:
        # The unmodified game permits localhost/foddy hosts, but not 127.0.0.1.
        url = f'http://localhost:{server.server_port}/'
        print(f'QWOP manual play: {url}', flush=True)
        print('Click the game to start. Q/W/O/P: legs. R: restart. Space: restart after the result screen.', flush=True)
        print('Timer: real elapsed seconds, fixed background. Keep this terminal open; Ctrl+C stops the server.', flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
