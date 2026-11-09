"""Verify recorded inputs through Ruffle's native Key object and browser key events."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image
from games.dadnme.ruffle_trace import RUFFLE_WEB
from tools.benchmark.record_dadnme_ruffle import FFMPEG

KEYS=[('a',1),('s',2),('ArrowLeft',4),('ArrowUp',8),('ArrowRight',16),('ArrowDown',32)]


def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,default=Path('measurements/dadnme_flight_20261101'))
    p.add_argument('--cases',nargs='+');p.add_argument('--clips',action='store_true');a=p.parse_args();out=a.folder.resolve()
    cases=json.loads((out/'cases.json').read_text());cases=[c for c in cases if not a.cases or c['name'] in a.cases]
    files={}
    for f in RUFFLE_WEB.iterdir():
        if f.suffix in ('.js','.wasm'):files['/ruffle/'+f.name]=(f.read_bytes(),'application/wasm' if f.suffix=='.wasm' else 'text/javascript')
    for c in cases:files['/'+c['name']+'.swf']=((out/(c['name']+'_keys.swf')).read_bytes(),'application/x-shockwave-flash')
    class Files(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            data,kind=files.get(self.path.split('?')[0],(b'','text/plain'));self.send_response(200 if data else 404)
            self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    http=ThreadingHTTPServer(('127.0.0.1',0),Files);threading.Thread(target=http.serve_forever,daemon=True).start()
    from playwright.sync_api import sync_playwright
    report_file=out/'real_keys_report.json'
    reports=json.loads(report_file.read_text()) if report_file.exists() else []
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel='chrome',headless=True,args=['--autoplay-policy=no-user-gesture-required','--disable-background-timer-throttling','--disable-renderer-backgrounding'])
            for case in cases:
                name=case['name'];masks=json.loads((out/(name+'_masks.json')).read_text());trace=[];other=[];encoder=None;capture_count=0;started=time.perf_counter()
                tab=browser.new_page(viewport=dict(width=640,height=480))
                tab.add_init_script(path=str(Path(__file__).with_name('dadnme_capture_clock.js')))
                options=dict(url='/'+name+'.swf',autoplay='on',unmuteOverlay='hidden',splashScreen=False,letterbox='off',contextMenu='off',
                             publicPath='/ruffle/',polyfills=False,logLevel='info',frameRate=45,maxExecutionDuration=120)
                html=('<html><head><script src="/ruffle/ruffle.js"></script></head><body style="margin:0"><script>'
                      'window.player=RufflePlayer.newest().createPlayer();player.style.width="640px";player.style.height="480px";document.body.appendChild(player);'
                      f'player.ruffle().load({json.dumps(options)});</script></body></html>')
                files['/']=(html.encode(),'text/html')
                def console(message):
                    m=re.search(r'(S\d+,\S*)',message.text)
                    if m:trace.append(m[1])
                    elif len(other)<100:other.append(message.text)
                tab.on('console',console);tab.goto(f'http://127.0.0.1:{http.server_port}/')
                tab.wait_for_function('window.rlRaf.size>0',polling=50,timeout=90000)
                # Focus the Ruffle element without advancing the manually held frame clock.
                tab.locator('ruffle-player').click(position=dict(x=320,y=240),force=True,no_wait_after=True)
                held=0
                for iteration in range(case['frames']+1200):
                    tick=int(trace[-1].split(',')[0][1:]) if trace else -1
                    next_tick=tick+1 if tick>=0 else 0
                    wanted=masks[next_tick] if next_tick<len(masks) else 0
                    for key,bit in KEYS:
                        if held&bit and not wanted&bit:tab.keyboard.up(key)
                    for key,bit in KEYS:
                        if wanted&bit and not held&bit:tab.keyboard.down(key)
                    held=wanted
                    capture=a.clips and ((name=='policy' and (3150<=next_tick<=3350 or 5260<=next_tick<=5430)) or (name.startswith('half_') and 3150<=next_tick<=3350))
                    before=len(trace)
                    packet=tab.evaluate('(capture)=>{rlAdvance(1000/45+0.00001);return rlRead(capture);}',capture)
                    if len(trace)==before:
                        if trace:raise AssertionError(f'{name}: missing frame after {len(trace)}')
                        if iteration%50==0:tab.wait_for_timeout(20)
                        continue
                    if len(trace)!=before+1:raise AssertionError(f'{name}: skipped frame')
                    if capture and packet['png']:
                        # Two disjoint policy windows are separate clips, so each one has a useful continuous clock.
                        label='vertical' if next_tick>=5260 else 'flight'
                        path=out/f'{name}_{label}_native_keys.mp4'
                        if encoder is None:
                            encoder=subprocess.Popen([str(FFMPEG),'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r','45','-i','-',
                                                      '-c:v','h264_nvenc','-preset','p4','-cq','20','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
                        encoder.stdin.write(Image.open(BytesIO(base64.b64decode(packet['png']))).convert('RGB').tobytes());capture_count+=1
                    elif encoder is not None:
                        encoder.stdin.close();encoder.wait();encoder=None
                    if len(trace)%1000==0:print(name,'frame',len(trace),'wall',round(time.perf_counter()-started,1),flush=True)
                    if len(trace)>=case['frames']:break
                if encoder:encoder.stdin.close();encoder.wait()
                tab.close()
                (out/(name+'_native_keys.txt')).write_text('\n'.join(trace)+'\n',encoding='utf-8',newline='\n')
                expected_path=out/(name+'_expected.txt');exact=None
                if expected_path.exists():
                    expected=expected_path.read_text(encoding='utf-8').splitlines();exact=trace==expected
                    if not exact:
                        for i,(x,y) in enumerate(zip(expected,trace)):
                            if x!=y:print('FIRST MISMATCH',name,i+1,x,y,flush=True);break
                report=dict(name=name,frames=len(trace),seeded_rng=case['seeded'],native_keyboard=True,key_object_replaced=False,exact=exact,clip_frames=capture_count,seconds=time.perf_counter()-started)
                reports=[r for r in reports if r['name']!=name]+[report]
                report_file.write_text(json.dumps(reports,indent=2));print(json.dumps(report),flush=True)
            browser.close()
    finally:http.shutdown()


if __name__=='__main__':main()
