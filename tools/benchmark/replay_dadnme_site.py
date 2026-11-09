"""Replay the fastest recorded input on the actual site's WAFlash, with a training-SWF control."""
from pathlib import Path
import json,time
from playwright.sync_api import sync_playwright
out=Path('measurements/dadnme_site_full_20261101'); assets=Path('measurements/dadnme_vidkidz_20261101')
src=(assets/'runtime.js').read_text(encoding='utf-8').replace("return _0x3b3b18(),_0x2f448f['ready'];","window.__probeModule=_0x2f448f;return _0x3b3b18(),_0x2f448f['ready'];")
masks=json.loads(Path('measurements/dadnme_best_ten_20261101/masks.json').read_text())
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome',headless=True,args=['--autoplay-policy=no-user-gesture-required','--disable-background-timer-throttling','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows'])
 tabs={};started=time.monotonic()
 for kind in __import__('sys').argv[1:] or ['training','website']:
  t=b.new_page(viewport=dict(width=1000,height=900));tabs[kind]=t;t.add_init_script('window.__states=[];window.__errors=[]')
  t.route('**/waflash.min.js*',lambda r:r.fulfill(body=src,content_type='text/javascript'))
  data=(out/(kind+'.swf')).read_bytes()
  t.route('**/*.swf?*',lambda r,request,data=data:r.fulfill(body=data,content_type='application/x-shockwave-flash'))
  t.goto('https://vidkidz.tistory.com/605',wait_until='domcontentloaded');t.locator('#waflash-play-button').dispatch_event('click');t.wait_for_function('window.__probeModule?.WAFLASH',timeout=90000)
  t.evaluate("""(masks)=>{let held=0;const keys=[[65,'a','KeyA',1],[83,'s','KeyS',2],[37,'ArrowLeft','ArrowLeft',4],[38,'ArrowUp','ArrowUp',8],[39,'ArrowRight','ArrowRight',16],[40,'ArrowDown','ArrowDown',32]];__probeModule.canvas.focus();__probeModule.WAFLASH.hal.url_transformNavigateUrl=(u,...a)=>{if(u?.startsWith('https://dad-probe.invalid/S')){__states.push({wall:performance.now(),state:u.split('invalid/')[1]});let tick=+u.split('/S')[1].split(',')[0],wanted=masks[tick+1]||0;for(let [keyCode,key,code,bit] of keys)if((wanted&bit)!=(held&bit)){__probeModule.canvas.dispatchEvent(new KeyboardEvent((wanted&bit)?'keydown':'keyup',{key,code,keyCode,which:keyCode,bubbles:true,cancelable:true}))}held=wanted;if(tick>=7884)__probeModule.pauseMainLoop();}return null}}""",masks)
 while tabs and time.monotonic()-started<400:
  for kind,t in list(tabs.items()):
   count=t.evaluate('__states.length');print(kind,count,flush=True)
   if count>=7884:
    d=t.evaluate('({states:__states,url:location.href,version:__probeModule.WAFLASH.version})');(out/(kind+'.json')).write_text(json.dumps(d));(out/(kind+'.txt')).write_text('\n'.join(x['state']for x in d['states'])+'\n');t.locator('#canvas').screenshot(path=str(out/(kind+'.png')));t.close();del tabs[kind]
  if tabs:next(iter(tabs.values())).wait_for_timeout(15000)
 for kind,t in tabs.items():
  (out/(kind+'_incomplete.json')).write_text(json.dumps(t.evaluate('({states:__states,url:location.href})')))
 b.close()


