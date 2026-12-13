"""Lightweight installed-Chrome owner loop; no PyTorch import in physics children."""

from runtime.paths import PROJECT_ROOT, resource_path
import json
import time
from pathlib import Path
import queue
import threading
import urllib.request
import psutil

class ChromeRuntime:
    def __init__(self):
        self.requests = queue.Queue()
        self.ready = queue.Queue()
        self.closed = False
        self._owned_processes = []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        try:
            ok, value = self.ready.get(timeout=60)
        except queue.Empty as error:
            self.close()
            raise RuntimeError('QWOP Chrome startup did not finish within 60 seconds') from error
        if not ok:
            raise RuntimeError('Cannot start QWOP Chrome runtime') from value
        self.version = value

    def _run(self):
        announced = False
        try:
            from playwright.sync_api import sync_playwright
            import websocket
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel='chrome', headless=True,
                    args=['--no-proxy-server', '--remote-debugging-port=0', '--disable-background-timer-throttling',
                          '--disable-renderer-backgrounding'])
                socket = None
                try:
                    page = browser.new_page()
                    page.route('http://localhost/**', lambda r: r.fulfill(
                        content_type='text/html', body='<!doctype html><title>QWOP physics</title>'))
                    page.goto('http://localhost/')
                    session = page.context.new_cdp_session(page)
                    browser_session = browser.new_browser_cdp_session()
                    arguments = browser_session.send('Browser.getBrowserCommandLine')['arguments']
                    browser_pid = next(int(p['id']) for p in
                        browser_session.send('SystemInfo.getProcessInfo')['processInfo'] if p['type']=='browser')
                    root = psutil.Process(browser_pid)
                    self._owned_processes = [root]
                    # One sync_playwright context launches its own Node driver.
                    driver = root.parent()
                    if driver is not None and driver.name().lower() in ('node.exe','node'):
                        self._owned_processes.append(driver)
                    profile = next(a.split('=',1)[1] for a in arguments if a.startswith('--user-data-dir='))
                    # Chrome writes this file after it starts listening; on a slow
                    # machine it can still be missing (or half written) here.
                    port_file, deadline = Path(profile)/'DevToolsActivePort', time.monotonic()+30
                    while True:
                        try:
                            port = int(port_file.read_text().splitlines()[0])
                            break
                        except (OSError, ValueError, IndexError):
                            if time.monotonic() > deadline:
                                raise
                            time.sleep(.05)
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(f'http://127.0.0.1:{port}/json/list',timeout=15) as response:
                        targets = json.load(response)
                    target_id = session.send('Target.getTargetInfo')['targetInfo']['targetId']
                    url = next(t['webSocketDebuggerUrl'] for t in targets if t['id']==target_id)
                    socket = websocket.create_connection(url,timeout=60,suppress_origin=True,
                        http_no_proxy=['127.0.0.1','localhost'],enable_multithread=False,
                        # recv() still decodes UTF-8 strictly in C; avoid a second
                        # byte-by-byte Python validation of large base64 batches.
                        skip_utf8_validation=True)
                    self.ready.put((True, browser.version))
                    announced = True
                    request_id = 0
                    while True:
                        request = self.requests.get()
                        if request is None:
                            break
                        code, response = request
                        try:
                            # Avoid the Playwright/Node bridge for every physics batch.
                            request_id += 1
                            socket.send(json.dumps(dict(id=request_id,method='Runtime.evaluate',
                                params={'expression':code,'returnByValue':True,'awaitPromise':True})))
                            while True:
                                reply = json.loads(socket.recv())
                                if reply.get('id') == request_id:
                                    break
                            if 'error' in reply:
                                raise RuntimeError(str(reply['error']))
                            result = reply['result']
                            if 'exceptionDetails' in result:
                                raise RuntimeError(str(result['exceptionDetails']))
                            response.put((True, result['result'].get('value')))
                        except BaseException as error:
                            response.put((False, error))
                finally:
                    if socket is not None:
                        socket.close()
                    browser.close()
        except BaseException as error:
            if not announced:
                self.ready.put((False, error))

    def eval(self, code):
        if self.closed or not self.thread.is_alive():
            raise RuntimeError('QWOP Chrome runtime is closed')
        response = queue.Queue(maxsize=1)
        self.requests.put((code, response))
        try:
            ok, value = response.get(timeout=60)
        except queue.Empty as error:
            raise RuntimeError('QWOP Chrome runtime did not respond within 60 seconds') from error
        if not ok:
            raise RuntimeError('QWOP Chrome evaluation failed') from value
        return value

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Preserve PID + creation-time identities before roots can exit. Never
        # terminate Chrome/Node by image name or collect unrelated process trees.
        owned = list(self._owned_processes)
        for process in self._owned_processes:
            try:
                if process.is_running():owned.extend(process.children(recursive=True))
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        self.requests.put(None)
        self.thread.join(timeout=15)
        survivors=[]
        for process in reversed(owned):
            try:
                if process.is_running():
                    process.terminate();survivors.append(process)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        _,alive=psutil.wait_procs(survivors,timeout=2)
        for process in alive:
            try:process.kill()
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        psutil.wait_procs(alive,timeout=2)
        self._owned_processes=[]
        if self.thread.is_alive():
            self.thread.join(timeout=1)
        if self.thread.is_alive():
            raise RuntimeError('QWOP Chrome owner thread did not stop after owned-process cleanup')


PACKER = '''
globalThis.qwopPack=function(includeFinal){
 const length=obs.byteLength+metrics.byteLength+(includeFinal?finalObs.byteLength:0);
 const data=new Uint8Array(length);let offset=0;
 for(const array of includeFinal?[obs,metrics,finalObs]:[obs,metrics]){
   data.set(new Uint8Array(array.buffer),offset);offset+=array.byteLength;
 }
 let binary='';for(let i=0;i<data.length;i+=32768)
   binary+=String.fromCharCode(...data.subarray(i,i+32768));
 return (includeFinal?'1':'0')+btoa(binary);
};void 0;
'''
