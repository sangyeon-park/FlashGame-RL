"""Record CLOP from the original SWF in Ruffle desktop (the training reference) with original sound.

Frames: the original CLOP.swf runs in Ruffle desktop 0.6.0, the same emulator and
physics the CLOP backends were validated against. The original FlxGame.step chain
runs (reference mode: input, sounds, plugins, state update, cameras), and the
original renderer draws each 30 fps Flash frame (FlxGame.draw, then
BitmapData.draw of the game sprite). Steps are scheduled by the game's own
fixed-step accumulator under ideal 30 fps frame timing, i.e. what the game shows
on a machine that keeps up in real time.

Clock: getTimer-driven code (TweenNano tweens and delayed calls) and sound
completion run on that ideal clock instead of the host wall clock, because
offline stepping is slower than real time.

Sound: FlxSound keeps its original logic, but its Flash SoundChannel is replaced
by a logged virtual channel (play/stop/volume/pan/completion at game time). The
log is mixed offline from the SWF's own embedded sounds (FFDec WAV export) with
the Flash SoundTransform pan law. The audio is a reconstruction, not a capture.

Model: live greedy decisions from the recorded game observations; every
observation is compared bit-for-bit with the training backend in lockstep.

Runtime: the emulator follows the checkpoint's physics. math=desktop runs Ruffle
desktop (Windows UCRT); math=web runs Ruffle web 0.6.0 (same commit, wasm Rust libm)
in headless Chrome, where the same bridge's Flash Socket is carried over Ruffle's
WebSocket socket proxy.
"""
import argparse
import hashlib
import json
import math
import struct
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from envs.registry import make
from games.clop.build import ROOT as CLOP, SHA256 as ORIGINAL_SHA256, insert, replace_once
from games.clop.runtime import ClopRunner
from models.mlp import build_model
from runtime.paths import PROJECT_ROOT
from training.checkpoints import checkpoint_env_config

def _ffmpeg():
    """ffmpeg from the FFMPEG environment variable or PATH; no machine-specific default."""
    import os, shutil
    return Path(os.environ.get('FFMPEG') or shutil.which('ffmpeg') or 'ffmpeg')


FFMPEG = _ffmpeg()
FPS, STEP_MS, MAX_ACCUMULATION = 30, 16, 2000/30-1   # FlxGame(…, 60, 30): _step=uint(1000/60)
WIDTH, HEIGHT, RATE = 640, 480, 44100
RUFFLE_WEB = PROJECT_ROOT/'.proof-deps/ruffle-web-0.6.0/pkg/package'
FLASH_PORT = 47021  # only a key in Ruffle's socket-proxy table


class RuffleWebRunner(ClopRunner):
    """The recording bridge in Ruffle web 0.6.0; Flash Socket bytes travel over a WebSocket."""

    def __init__(self, movie, *, limit=18000, log_dir=None):
        import queue
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from playwright.sync_api import sync_playwright
        from websockets.sync.server import serve
        self.num_envs, self.autoreset = 1, False
        self.process = self.connection = self._pw = self._browser = self._http = self._ws = None
        self._buffer, self._console, self._closed = bytearray(), [], threading.Event()
        self.directory = Path(log_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        if not (RUFFLE_WEB/'ruffle.js').exists():
            raise RuntimeError(f'Ruffle web 0.6.0 is required: {RUFFLE_WEB}')
        connected = queue.Queue()

        def accept(connection):
            connected.put(connection)
            self._closed.wait()
        try:
            self._ws = serve(accept, '127.0.0.1', 0, max_size=None, compression=None)
            threading.Thread(target=self._ws.serve_forever, daemon=True).start()
            ws_port = self._ws.socket.getsockname()[1]
            options = dict(url='/clop_record.swf', autoplay='on', unmuteOverlay='hidden', splashScreen=False,
                           letterbox='off', contextMenu='off', preferredRenderer='wgpu-webgl', openUrlMode='deny',
                           publicPath='/ruffle/', polyfills=False, logLevel='warn', maxExecutionDuration=120,
                           parameters=dict(rlPort=str(FLASH_PORT), rlLimit=str(limit), rlReference='1'),
                           socketProxy=[dict(host='127.0.0.1', port=FLASH_PORT, proxyUrl=f'ws://127.0.0.1:{ws_port}')])
            page = ('<!doctype html><html><head><meta charset="utf-8"><script src="/ruffle/ruffle.js"></script></head>'
                    '<body style="margin:0"><script>const p=window.RufflePlayer.newest().createPlayer();'
                    'p.style.width="640px";p.style.height="480px";document.body.appendChild(p);'
                    f'p.ruffle().load({json.dumps(options)});</script></body></html>').encode()
            files = {'/': (page, 'text/html'), '/clop_record.swf': (Path(movie).read_bytes(), 'application/x-shockwave-flash')}
            for path in RUFFLE_WEB.iterdir():
                if path.suffix in ('.js', '.wasm'):
                    files['/ruffle/'+path.name] = (path.read_bytes(), 'application/wasm' if path.suffix == '.wasm' else 'text/javascript')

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
            self._http = ThreadingHTTPServer(('127.0.0.1', 0), Files)
            threading.Thread(target=self._http.serve_forever, daemon=True).start()
            self._pw = sync_playwright().start()
            self._browser = self._pw.chromium.launch(channel='chrome', headless=True,
                args=['--disable-background-timer-throttling', '--disable-renderer-backgrounding'])
            tab = self._browser.new_page(viewport={'width': WIDTH, 'height': HEIGHT})
            tab.on('console', lambda m: self._console.append(f'{m.type}: {m.text}'))
            tab.goto(f'http://127.0.0.1:{self._http.server_port}/')
            self.connection = connected.get(timeout=90)
            self.initial = self._observations(self.request(struct.pack('<III', 0, 1, 0)))
        except BaseException as error:
            self.close()
            raise RuntimeError(f'Ruffle web startup failed: {error}\n'+'\n'.join(self._console[-20:])) from error

    def _read(self, size):
        while len(self._buffer) < size:
            message = self.connection.recv(timeout=300)
            self._buffer += message if isinstance(message, bytes) else message.encode()
        data = bytes(self._buffer[:size])
        del self._buffer[:size]
        return data

    def request(self, data):
        self.connection.send(struct.pack('<I', len(data))+data)
        size, = struct.unpack('<I', self._read(4))
        if size == 0xffffffff:
            error_size, = struct.unpack('<I', self._read(4))
            raise RuntimeError(self._read(error_size).decode('utf-8', errors='replace'))
        return self._read(size)

    def close(self):
        self._closed.set()
        for step in (lambda: self.connection and self.connection.close(), lambda: self._browser and self._browser.close(),
                     lambda: self._pw and self._pw.stop(), lambda: self._ws and self._ws.shutdown(),
                     lambda: self._http and self._http.shutdown()):
            try:
                step()
            except Exception:
                pass
        self.connection = self._browser = self._pw = self._ws = self._http = None
        if self._console:
            (self.directory/'console.log').write_text('\n'.join(self._console), encoding='utf-8')

SOUND_CHANNEL = r'''
      public static var rlClockMs:Number = 0;
      public static var rlLog:Array = [];
      public static var rlLive:Array = [];
      public static var rlNextId:int = 0;
      protected function rlPlay(offset:Number, loops:int, transform:SoundTransform):Object {
         var ch:Object = {id:rlNextId++,start:rlClockMs,offset:offset,loops:loops,length:this._sound.length,
            onComplete:null,volume:transform.volume,pan:transform.pan};
         rlLog.push(["play",ch.id,getQualifiedClassName(this._sound),rlClockMs,offset,loops,ch.length,ch.volume,ch.pan]);
         rlLive.push(ch);
         return ch;
      }
      protected static function rlStop(ch:Object):void {
         var i:int = rlLive.indexOf(ch);
         if(i >= 0) { rlLive.splice(i,1); rlLog.push(["stop",ch.id,rlClockMs]); }
      }
      protected function rlTransform(ch:Object):void {
         if(ch.volume != this._transform.volume || ch.pan != this._transform.pan) {
            ch.volume = this._transform.volume;
            ch.pan = this._transform.pan;
            rlLog.push(["set",ch.id,rlClockMs,ch.volume,ch.pan]);
         }
      }
      protected static function rlPosition(ch:Object):Number {
         var pass:Number = ch.length - ch.offset;
         return pass > 0 ? ch.offset + (rlClockMs - ch.start) % pass : ch.offset;
      }
      public static function rlDispatch():void {
         var live:Array = rlLive.slice();
         for each(var ch:Object in live) {
            var end:Number = ch.start + (ch.length - ch.offset) * (ch.loops + 1);
            if(rlClockMs >= end && rlLive.indexOf(ch) >= 0) {
               rlLive.splice(rlLive.indexOf(ch),1);
               rlLog.push(["end",ch.id,end]);
               if(ch.onComplete != null) { ch.onComplete(null); }
            }
         }
      }
'''

RECORD_COMMANDS = r'''} else if(command == 9) {
                  // Begin an ideal-clock Flash frame: sound completion events first.
                  FlxSound.rlClockMs = request.readDouble();
                  FlxSound.rlDispatch();
                  reply.writeUnsignedInt(0);
               } else if(command == 8) {
                  // Aftermath step after the model episode: original step, no keys, state switches allowed.
                  e = rlWorlds[0];
                  FlxG.keys.rlMask(0,e.mask);
                  e.mask = 0;
                  step();
                  reply.writeUnsignedInt(_state == e.state ? 0 : 1);
               } else if(command == 7) {
                  // End of the Flash frame: FlxGame.draw, then TweenNano's enterFrame, then the rendered stage.
                  TweenNano.rlClockMs = request.readDouble();
                  FlxBasic._VISIBLECOUNT = 0;
                  draw();
                  TweenNano.updateAll();
                  var capture:BitmapData = new BitmapData(640,480,false,0);
                  capture.draw(this);
                  reply.writeBytes(capture.getPixels(capture.rect));
                  capture.dispose();
               } else if(command == 10) {
                  // Ruffle 0.6.0 has no AVM2 JSON class; events hold only strings and numbers.
                  var parts:Array = [];
                  for each(var rlEvent:Array in FlxSound.rlLog) {
                     var fields:Array = [];
                     for each(var value:* in rlEvent) { fields.push(value is String ? '"'+value+'"' : String(value)); }
                     parts.push("["+fields.join(",")+"]");
                  }
                  reply.writeUTFBytes("["+parts.join(",")+"]");
                  FlxSound.rlLog = [];
               } else { throw new Error("Unknown CLOP command "+command); }'''


def build_movie(output, tools):
    import re
    java = next((tools/'jre').glob('**/bin/java.exe'))
    original = CLOP/'assets/CLOP.swf'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == ORIGINAL_SHA256
    scripts, patches = CLOP/'assets/original/scripts', output/'record_sources'
    paths = ('org/flixel/FlxGame.as', 'org/flixel/system/input/Input.as', 'PlayState.as', 'Horse.as',
             'org/flixel/FlxSound.as', 'com/greensock/TweenNano.as')
    for relative in paths:
        source = (scripts/relative).read_text(encoding='utf-8')
        if relative.endswith('FlxGame.as'):
            source = source.replace('   import flash.utils.getTimer;',
                '   import flash.utils.getTimer;\n   import flash.net.Socket;\n   import flash.utils.ByteArray;\n'
                '   import flash.utils.Endian;\n   import flash.utils.getDefinitionByName;\n   import com.greensock.TweenNano;')
            source = replace_once(source, 'addEventListener(Event.ENTER_FRAME,this.onEnterFrame);', 'rlSetup();')
            source = re.sub(r'(?m)^\s*stage.addEventListener\([^;]+;', '', source)
            bridge = (CLOP/'bridge.as').read_text(encoding='utf-8')
            bridge = replace_once(bridge, '} else { throw new Error("Unknown CLOP command "+command); }', RECORD_COMMANDS)
            source = insert(source, bridge)
        elif relative.endswith('Input.as'):
            source = insert(source, '''
      public function rlMask(mask:int, previous:int):void {
         reset();
         var codes:Array = [72,74,75,76];
         for(var i:int=0;i<4;i++) {
            var down:Boolean = (mask & (1 << i)) != 0;
            var before:Boolean = (previous & (1 << i)) != 0;
            var key:Object = _map[codes[i]];
            this[key.name] = down;
            key.current = down ? (before ? 1 : 2) : (before ? -1 : 0);
            key.last = 0;
         }
      }
''')
        elif relative == 'PlayState.as':
            source = source.replace('   import flash.utils.getDefinitionByName;',
                '   import flash.utils.getDefinitionByName;\n   import flash.utils.ByteArray;')
            # Original delayed reset and result screen are kept; only a success flag is added.
            source = replace_once(source, 'TweenNano.delayedCall(0.5,this.showEndGame);',
                                  'rlSuccess = true;\n            TweenNano.delayedCall(0.5,this.showEndGame);')
            source = insert(source, (CLOP/'state_bridge.as').read_text(encoding='utf-8'))
        elif relative == 'Horse.as':
            source = insert(source, '''
      public function rlBodies():Array { return bodyArray; }
      public function rlStandTimers():Array { return _standTimers; }
''')
        elif relative.endswith('FlxSound.as'):
            source = source.replace('   import flash.net.URLRequest;',
                                    '   import flash.net.URLRequest;\n   import flash.utils.getQualifiedClassName;')
            source = replace_once(source, 'protected var _channel:SoundChannel;', 'protected var _channel:Object;')
            for old, new in (('this._sound.play(', 'this.rlPlay('),
                             ('this._channel.addEventListener(Event.SOUND_COMPLETE,this.looped);', 'this._channel.onComplete = this.looped;'),
                             ('this._channel.addEventListener(Event.SOUND_COMPLETE,this.stopped);', 'this._channel.onComplete = this.stopped;'),
                             ('this._channel.removeEventListener(Event.SOUND_COMPLETE,this.looped);', 'this._channel.onComplete = null;'),
                             ('this._channel.removeEventListener(Event.SOUND_COMPLETE,this.stopped);', 'this._channel.onComplete = null;'),
                             ('this._channel.stop();', 'rlStop(this._channel);'),
                             ('this._position = this._channel.position;', 'this._position = rlPosition(this._channel);'),
                             ('this._channel.soundTransform = this._transform;', 'this.rlTransform(this._channel);'),
                             ('this._channel.leftPeak', '0'), ('this._channel.rightPeak', '0')):
                if old not in source:
                    raise ValueError('Missing FlxSound anchor: '+old)
                source = source.replace(old, new)
            source = insert(source, SOUND_CHANNEL)
        else:
            source = source.replace('getTimer() * 0.001', 'rlClockMs * 0.001')
            source = replace_once(source, '_shape.addEventListener(Event.ENTER_FRAME,updateAll,false,0,true);', '')
            source = insert(source, '      public static var rlClockMs:Number = 0;\n')
        target = patches/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding='utf-8')
    movie = output/'clop_record.swf'
    with (output/'build.log').open('w', encoding='utf-8') as log:
        subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-importScript', str(original), str(movie), str(patches)],
                       check=True, stdout=log, stderr=log)
        sounds = output/'sounds'
        subprocess.run([str(java), '-jar', str(tools/'ffdec.jar'), '-format', 'sound:wav', '-export', 'sound', str(sounds), str(original)],
                       check=True, stdout=log, stderr=log)
    return movie, sounds


def load_sounds(directory):
    """Class name -> stereo float32 at 44.1 kHz (Flash resamples lower rates linearly)."""
    result = {}
    for path in directory.glob('*.wav'):
        with wave.open(str(path)) as w:
            channels, width, rate, count = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            assert width == 2
            data = np.frombuffer(w.readframes(count), dtype='<i2').astype(np.float32).reshape(-1, channels)/32768
        if channels == 1:
            data = np.repeat(data, 2, axis=1)
        if rate != RATE:
            position = np.arange(int(round(len(data)*RATE/rate)))*rate/RATE
            data = np.stack([np.interp(position, np.arange(len(data)), data[:, c]) for c in range(2)], 1).astype(np.float32)
        result[path.stem.split('_', 2)[-1] if 'Assets_' not in path.stem else path.stem[path.stem.index('Assets_'):]] = data
    return result


def mix(events, sounds, seconds):
    out = np.zeros((int(math.ceil(seconds*RATE)), 2), dtype=np.float64)
    channels = {}
    for event in events:
        if event[0] == 'play':
            _, cid, name, start, offset, loops, length, volume, pan = event
            channels[cid] = dict(name=name.split('::')[-1], start=start, offset=offset, loops=loops, length=length,
                                 changes=[(start, volume, pan)], end=None)
        elif event[0] in ('stop', 'end'):
            channel = channels[event[1]]
            channel['end'] = event[2] if channel['end'] is None else min(channel['end'], event[2])
        elif event[0] == 'set':
            channels[event[1]]['changes'].append((event[2], event[3], event[4]))
    for channel in channels.values():
        data = sounds.get(channel['name'])
        if data is None:
            raise KeyError(f'No exported sound for {channel["name"]}')
        offset = int(round(channel['offset']/1000*RATE))
        passage = data[offset:]
        if len(passage) == 0:
            continue
        natural = channel['start'] + (channel['length']-channel['offset'])*(channel['loops']+1)
        end = min(channel['end'] if channel['end'] is not None else natural, natural, seconds*1000)
        first, last = int(round(channel['start']/1000*RATE)), int(round(end/1000*RATE))
        if last <= first:
            continue
        index = np.arange(last-first) % len(passage)
        samples = passage[index].astype(np.float64)
        gains = np.empty((last-first, 2))
        changes = channel['changes'] + [(end, None, None)]
        for (time, volume, pan), (next_time, _, _) in zip(changes, changes[1:]):
            a = max(0, int(round(time/1000*RATE))-first)
            b = min(last-first, max(0, int(round(next_time/1000*RATE))-first))
            # flash.media.SoundTransform pan law: attenuate only the opposite side.
            gains[a:b, 0] = volume*(1-pan if pan > 0 else 1)
            gains[a:b, 1] = volume*(1+pan if pan < 0 else 1)
        out[first:last] += samples*gains
    return out, channels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tools', type=Path, default=PROJECT_ROOT/'.proof-deps/ffdec')
    parser.add_argument('--death-tail', type=float, default=4.5, help='Seconds recorded after a fall (original reset fade)')
    parser.add_argument('--goal-tail', type=float, default=6.0, help='Seconds recorded after reaching the goal')
    parser.add_argument('--restart-tail', type=float, default=1.0, help='Seconds kept after the game restarts itself')
    parser.add_argument('--runtime', choices=('auto', 'desktop', 'web'), default='auto',
                        help='Ruffle build; auto follows the checkpoint math (desktop UCRT or web Rust libm)')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint_env_config(ckpt)
    model = build_model(ckpt['config']).eval()
    model.load_state_dict(ckpt['model_state_dict'])
    runtime = getattr(config, 'math', 'desktop') if args.runtime == 'auto' else args.runtime
    movie, sound_dir = build_movie(output, args.tools)
    sounds = load_sounds(sound_dir)
    print('recording SWF built; sounds:', sorted(sounds), flush=True)

    silent = output/'video_only.mp4'
    encoder = subprocess.Popen([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                '-s', f'{WIDTH}x{HEIGHT}', '-r', str(FPS), '-i', '-', '-c:v', 'h264_nvenc', '-preset', 'p6',
                                '-cq', '16', '-pix_fmt', 'yuv420p', str(silent)], stdin=subprocess.PIPE)
    runner = env = None
    events, actions, rows = [], [], []
    mismatch_steps, first_mismatch = 0, None
    try:
        if runtime == 'web':
            runner = RuffleWebRunner(movie, log_dir=output/'ruffle')
        else:
            runner = ClopRunner(1, autoreset=False, reference=True, movie=movie,
                                movie_sha256=hashlib.sha256(movie.read_bytes()).hexdigest(), log_dir=output/'ruffle')
        env = make('clop', config=replace(config, max_episode_steps=config.eval_max_steps))
        obs = runner.initial[0]
        native, _ = env.reset(seed=10001)
        if not np.array_equal(obs, native):
            mismatch_steps, first_mismatch = 1, 0
        controlled, end_ms, end_kind, switch_ms = True, None, None, None
        accumulator, frame, mask = STEP_MS, 0, 0
        while True:
            now = math.floor(frame*1000/FPS)
            runner.request(struct.pack('<Id', 9, float(now)))
            accumulator += math.floor((frame+1)*1000/FPS) - now
            accumulator = min(accumulator, MAX_ACCUMULATION)
            while accumulator > STEP_MS:
                accumulator -= STEP_MS
                if controlled:
                    with torch.no_grad():
                        mask = int(model(torch.from_numpy(obs)[None]).argmax(-1).item())
                    actions.append(mask)
                    raw, final, stats = runner.step(np.array([mask]))
                    obs = final[0]
                    native, reward, terminated, truncated, info = env.step(mask)
                    if not np.array_equal(obs, native):
                        mismatch_steps += 1
                        first_mismatch = len(actions) if first_mismatch is None else first_mismatch
                    rows.append(dict(step=len(actions), frame=frame, ms=now, action=mask, distance=float(stats[0, 5]),
                                     score=float(stats[0, 6]), success=bool(stats[0, 7])))
                    if stats[0, 1] or stats[0, 2]:
                        controlled, end_ms = False, now
                        end_kind = 'goal' if stats[0, 7] else ('fall' if stats[0, 1] else 'limit')
                        backend = dict(terminated=bool(terminated), truncated=bool(truncated),
                                       distance=float(info['episode_distance']), score=float(info['episode_score']),
                                       success=bool(info['episode_success']))
                        print('episode end', end_kind, len(actions), json.dumps(rows[-1]), flush=True)
                else:
                    switched, = struct.unpack('<I', runner.request(struct.pack('<I', 8)))
                    if switched and switch_ms is None:
                        switch_ms = now
            pixels = runner.request(struct.pack('<Id', 7, float(now)))
            argb = np.frombuffer(pixels, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
            encoder.stdin.write(np.ascontiguousarray(argb[:, :, 1:4]).tobytes())
            events += json.loads(bytes(runner.request(struct.pack('<I', 10))).decode('utf-8') or '[]')
            if frame % 300 == 0:
                print(f'frame {frame} t={now/1000:.1f}s steps={len(actions)} mismatches={mismatch_steps}', flush=True)
            frame += 1
            if not controlled:
                tail = args.goal_tail if end_kind == 'goal' else args.death_tail
                if (switch_ms is not None and now-switch_ms >= args.restart_tail*1000) or now-end_ms >= tail*1000:
                    break
    finally:
        if runner:
            runner.close()
        if env:
            env.close()
        encoder.stdin.close()
        encoder.wait()
    seconds = frame/FPS
    audio, channels = mix(events, sounds, seconds)
    peak = float(np.abs(audio).max())
    pcm = (np.clip(audio, -1, 1)*32767).astype('<i2')
    wav = output/'audio.wav'
    with wave.open(str(wav), 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm.tobytes())
    video = output/'clop_original.mp4'
    subprocess.run([str(FFMPEG), '-hide_banner', '-loglevel', 'error', '-y', '-i', str(silent), '-i', str(wav),
                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-shortest', '-movflags', '+faststart', str(video)], check=True)
    silent.unlink()
    (output/'sound_events.json').write_text(json.dumps(events), encoding='utf-8')
    (output/'trajectory.json').write_text(json.dumps(rows), encoding='utf-8')
    names = {}
    for channel in channels.values():
        names[channel['name']] = names.get(channel['name'], 0)+1
    report = dict(checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        original_swf_sha256=ORIGINAL_SHA256, recording_swf_sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),
        emulator=('Ruffle web 0.6.0 (cac5c99) in headless Chrome, wasm Rust libm' if runtime == 'web' else
                  'Ruffle desktop 0.6.0 (cac5c99), Windows UCRT'), checkpoint_math=getattr(config, 'math', 'desktop'), model_steps=len(actions), end=end_kind,
        game_final=rows[-1] if rows else None, backend_lockstep=dict(backend=config.backend, **backend),
        observation_mismatch_steps=mismatch_steps, first_mismatch_step=first_mismatch,
        video_frames=frame, video_seconds=seconds, fps=FPS, sound_plays=names, audio_peak=peak, video=str(video),
        start='Rebuilt PlayState(true), as after the game\'s R restart (same initial state as training); no title screen',
        timing='Original fixed-step accumulator (16 ms steps) under ideal 30 fps frames; tweens and sound completion on that clock',
        audio='Reconstructed: original FlxSound logic with logged virtual channels, mixed from the SWF\'s embedded sounds',
        patch='Socket bridge (reference FlxGame.step chain), model key mask in Input, read-only observation accessors, '
              'success flag beside original showEndGame, virtual sound channel and tween clock. Physics/rendering unchanged.')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
