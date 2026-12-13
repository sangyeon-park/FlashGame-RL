"""Lightweight physics subprocess entry point, intentionally without torch.

stdin/stdout carry commands and acknowledgments. Arrays occupy disjoint regions
of one shared-memory block. Closing stdin also gracefully closes the browser.
"""

from runtime.paths import PROJECT_ROOT, resource_path
from games.qwop.html.runtimes import adapter_source
import base64
import hashlib
import json
from multiprocessing import shared_memory
import os
import sys
import traceback
import zlib

import numpy as np

from games.qwop.html.runtimes.chrome import ChromeRuntime, PACKER
from games.qwop.html.simulator.source import ROOT, SOURCE_SHA, ASSET_SHA


def main():
    ctx = memory = None
    obs = metrics = final = actions = active = None
    failed = False
    try:
        setup = json.loads(sys.stdin.readline())
        total, offset, size = (setup[k] for k in ('total','offset','size'))
        memory = shared_memory.SharedMemory(name=setup['memory_name'])
        if os.name == 'posix':
            # Python < 3.13 registers an attached block with this process's
            # resource tracker, which unlinks it when the worker exits
            # (bpo-39959). The parent owns the block and unlinks it on close.
            from multiprocessing import resource_tracker
            resource_tracker.unregister(memory._name, 'shared_memory')
        obs_bytes = total*288*4
        metric_bytes = total*9*8
        obs = np.ndarray((total,288),dtype='<f4',buffer=memory.buf)
        metrics = np.ndarray((total,9),dtype='<f8',buffer=memory.buf,offset=obs_bytes)
        final = np.ndarray((total,288),dtype='<f4',buffer=memory.buf,offset=obs_bytes+metric_bytes)
        actions = np.ndarray((total,),dtype='<i8',buffer=memory.buf,offset=2*obs_bytes+metric_bytes)
        active = np.ndarray((total,),dtype='u1',buffer=memory.buf,offset=2*obs_bytes+metric_bytes+total*8)
        source = (resource_path('RL/assets/qwop/QWOP.min.js')).read_bytes()
        asset = (resource_path('RL/assets/qwop/assetbundle.parcel')).read_bytes()
        if hashlib.sha256(source).hexdigest()!=SOURCE_SHA or hashlib.sha256(asset).hexdigest()!=ASSET_SHA:
            raise RuntimeError('QWOP source/assets changed; inspect before using this backend')
        script=source.decode('utf8')
        if script.count('u.main()')!=1:
            raise RuntimeError('Unexpected QWOP bootstrap')
        ctx=ChromeRuntime()
        ctx.eval(script.replace('u.main()','globalThis.registry=i,globalThis.rendering=o')+';void 0;')
        ctx.eval('globalThis.qwopAssetText='+json.dumps(zlib.decompress(asset).decode('utf8'))+';')
        ctx.eval(adapter_source())
        ctx.eval(f"qwopInit({size},{json.dumps(setup['limit'])},{json.dumps(setup['death_reward'])},{json.dumps(setup.get('reward_options',{}))})")
        ctx.eval(PACKER)
        def publish(packed):
            include_final=packed[0]=='1'
            data=base64.b64decode(packed[1:])
            local_obs_bytes=size*288*4
            local_metric_bytes=size*9*8
            if len(data)!=local_obs_bytes+local_metric_bytes+(local_obs_bytes if include_final else 0):
                raise RuntimeError('Invalid QWOP process binary batch size')
            obs[offset:offset+size]=np.frombuffer(data,dtype='<f4',count=size*288).reshape(size,288)
            metrics[offset:offset+size]=np.frombuffer(data,dtype='<f8',count=size*9,offset=local_obs_bytes).reshape(size,9)
            if include_final:
                final[offset:offset+size]=np.frombuffer(data,dtype='<f4',count=size*288,
                    offset=local_obs_bytes+local_metric_bytes).reshape(size,288)
        publish(ctx.eval('qwopPack(false)'))
        print(json.dumps(dict(ok=True,pid=os.getpid(),engine_version='Chrome '+ctx.version,
                              torch_loaded='torch' in sys.modules)),flush=True)
        for line in sys.stdin:
            command=line.strip()
            if command=='close':
                break
            if command=='step':
                values=actions[offset:offset+size].tolist()
                mask=active[offset:offset+size].tolist()
                code=f'actions.set({json.dumps(values)});qwopStep({json.dumps(mask)});qwopPack(games.some((g,i)=>!!metrics[i*9+1]||!!metrics[i*9+2]))'
            elif command=='reset':
                code='qwopReset();qwopPack(false)'
            elif command in ('autoreset:0','autoreset:1'):
                ctx.eval('globalThis.qwopAutoReset=' + ('true' if command.endswith('1') else 'false') + ';true')
                print('{"ok":true}',flush=True)
                continue
            else:
                raise ValueError(f'Unknown QWOP process command: {command}')
            publish(ctx.eval(code))
            print('{"ok":true}',flush=True)
    except BaseException:
        failed = True
        print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)
    finally:
        if ctx is not None:
            ctx.close()
        obs = metrics = final = actions = active = None
        if memory is not None:
            memory.close()
    return 1 if failed else 0


if __name__=='__main__':
    raise SystemExit(main())
