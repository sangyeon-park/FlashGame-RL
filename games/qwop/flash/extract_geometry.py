"""Export native initialization as AS3-formatted JSON without changing physics."""
import json
import shutil
import struct
import subprocess
from games.qwop.flash.build import ROOT
from games.qwop.flash.runtime import FlashRunner


def build_probe():
    from runtime.paths import PROJECT_ROOT
    sources=ROOT/'assets/geometry_sources'
    shutil.copytree(ROOT/'assets/bridge_sources',sources,dirs_exist_ok=True)
    controller=sources/'wck/Athletics.as'
    text=controller.read_text(encoding='utf-8')
    text=text.replace('} else { throw new Error("Unknown command"); }',
        '''} else if(command == 3) { rlBind(0); rlDumpGeometry(reply);
        } else if(command == 4) { rlBind(0);rlTranslate(request.readDouble(),request.readDouble(),request.readDouble(),request.readDouble());
        } else if(command == 5) { rlBind(0);everyFrame(null);
        } else if(command == 6) { rlBind(0);var targetBody:b2Body=Body(view.world.getChildByName(rlBodyNames[request.readUnsignedInt()])).b2body;
           targetBody.SetXForm(new b2Vec2(request.readDouble(),request.readDouble()),targetBody.GetAngle());targetBody.WakeUp();
        } else if(command == 7) { count=request.readUnsignedInt();reply.writeUnsignedInt(count);
           for(i=0;i<count;i++) { var number:Number=request.readDouble();reply.writeDouble(Math.sin(number));reply.writeDouble(Math.cos(number));
              reply.writeDouble(Math.atan2(number,0.75));reply.writeDouble(Math.exp(number));reply.writeDouble(Math.sqrt(Math.abs(number))); }
        } else { throw new Error("Unknown command"); }''')
    index=text.rfind('   }')
    text=text[:index]+(ROOT/'geometry_probe.as').read_text(encoding='utf-8')+'\n'+text[index:]
    controller.write_text(text,encoding='utf-8')
    tools=PROJECT_ROOT/'.proof-deps/ffdec';java=next((tools/'jre').glob('**/bin/java.exe'))
    movie=ROOT/'assets/geometry_probe.swf'
    subprocess.run([str(java),'-jar',str(tools/'ffdec.jar'),'-importScript',
        str(ROOT/'assets/athletics.swf'),str(movie),str(sources)],check=True)
    return movie


def extract():
    movie=build_probe()
    runner=FlashRunner(1,autoreset=False,movie=movie)
    try:
        initial=json.loads(runner.request(struct.pack('<I',3)))
        (ROOT/'assets/flash_geometry.json').write_text(json.dumps(initial,indent=2),encoding='utf-8')
        frames=[]
        for _ in range(3):
            runner.step([4])
            frames.append(json.loads(runner.request(struct.pack('<I',3))))
        (ROOT/'assets/flash_geometry_frames.json').write_text(json.dumps(frames,indent=2),encoding='utf-8')
        runner.reset()
        runner.request(struct.pack('<I4d',4,475.,0.,0.,0.))
        runner.request(struct.pack('<I',5))
        generated=json.loads(runner.request(struct.pack('<I',3)))
        (ROOT/'assets/flash_generated_geometry.json').write_text(json.dumps(generated,indent=2),encoding='utf-8')
    finally:runner.close()
    print(json.dumps(dict(bodies=len(initial['bodies']),joints=len(initial['joints']),
        names=[b['name'] for b in initial['bodies']],world=initial['worldDisplay'],target=initial['viewTarget']),indent=2))


if __name__=='__main__':extract()
