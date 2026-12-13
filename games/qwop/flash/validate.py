"""Compare manual batches with native Flash ENTER_FRAME broadcasting in Ruffle."""
from pathlib import Path
import argparse
import json
import subprocess
import time
import numpy as np
from games.qwop.flash.build import ROOT, method_span
from games.qwop.flash.runtime import HiddenRuffle, FlashRunner


def reference_movie():
    from runtime.paths import PROJECT_ROOT
    patches=ROOT/'assets/reference_sources'
    (patches/'wck').mkdir(parents=True,exist_ok=True)
    s=(ROOT/'assets/original/scripts/wck/Athletics.as').read_text(encoding='utf-8')
    a,b=method_span(s,'public function Athletics()')
    constructor='''{
      super(); worldScale=40; SandPitAt=40000; hurdleLocation=20000;
      GlobalVars.vars={Muted:true,highScore:0,HSDistance:0,timeElapsed:0,lastBallTime:0,SandPitAt:40000};
      initView("view1"); Secure=true;
      cofchannel=new COF().play(0,9999999,new SoundTransform(0));cofchannel.stop();
      initialize(null);view.world.paused=false;
      rlCurrent=0;rlEnvs=[{frames:0}];rlLimit=7500;
      rlRefActions=String(loaderInfo.parameters.rlActions).split(",");
    }'''
    s=s[:a]+constructor+s[b:]
    a,b=method_span(s,'public function everyFrame(')
    before='''
      var rlMask:int=int(rlRefActions[rlEnvs[0].frames]);
      QDOWN=(rlMask&1)!=0;WDOWN=(rlMask&2)!=0;ODOWN=(rlMask&4)!=0;PDOWN=(rlMask&8)!=0;
    '''
    after='''
      rlEnvs[0].frames++;
      var rlOut:ByteArray=new ByteArray();rlOut.endian=Endian.LITTLE_ENDIAN;
      rlWriteObservation(rlOut);rlOut.position=0;
      var rlValues:Array=[];
      while(rlOut.bytesAvailable>0) { rlValues.push(rlOut.readFloat()); }
      trace("FLASH_REF "+rlValues.join(","));
      if(GlobalVars.vars.GameEnded || rlEnvs[0].frames>=rlRefActions.length) {
        trace("FLASH_REF_DONE "+rlEnvs[0].frames);
        view.world.paused=true;removeEventListener(Event.ENTER_FRAME,everyFrame);
      }
    '''
    s=s[:a+1]+before+s[a+1:b-1]+after+s[b-1:]
    insertion=s.rfind('   }')
    bridge=(ROOT/'bridge.as').read_text(encoding='utf-8')
    s=s[:insertion]+' public var rlRefActions:Array;\n'+bridge+s[insertion:]
    s=s.replace('   import flash.text.*;',
        '   import flash.text.*;\n   import flash.utils.ByteArray;\n   import flash.utils.Endian;\n   import flash.geom.Matrix;')
    s=s.replace('stage.addChild(HZ);','if(rlHeadless) { return; }\n stage.addChild(HZ);')
    (patches/'wck/Athletics.as').write_text(s,encoding='utf-8')
    tools=PROJECT_ROOT/'.proof-deps/ffdec'
    java=next((tools/'jre').glob('**/bin/java.exe'))
    movie=ROOT/'assets/native_reference.swf'
    subprocess.run([str(java),'-jar',str(tools/'ffdec.jar'),'-importScript',
        str(ROOT/'assets/athletics.swf'),str(movie),str(patches)],check=True)
    return movie


def native_trace(movie, actions, log):
    from runtime.paths import resource_path
    process=HiddenRuffle([resource_path('RL/emulator/ruffle.exe'),movie,
        '--frame-rate','1000','--volume','0','--no-gui','--width','320','--height','200',
        '-P','rlActions='+','.join(map(str,actions))],log)
    deadline=time.monotonic()+30
    try:
        while time.monotonic()<deadline:
            text=Path(log).read_text(encoding='utf-8',errors='replace')
            if 'FLASH_REF_DONE' in text: break
            time.sleep(.1)
        else: raise TimeoutError('Native Flash reference did not finish')
    finally: process.close()
    rows=[line.split('FLASH_REF ')[1] for line in text.splitlines() if 'FLASH_REF ' in line]
    return np.asarray([[float(v) for v in row.split(',')] for row in rows],dtype=np.float32)


def validate(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    movie=reference_movie()
    cases={'O':[4]*150,'alternating':[5 if i//10%2==0 else 10 for i in range(150)],
        'random':np.random.default_rng(123).integers(0,16,150).tolist()}
    report={}
    for name,actions in cases.items():
        reference=native_trace(movie,actions,output/(name+'.log'))
        runner=FlashRunner(1,autoreset=False,log_dir=output/(name+'_manual'))
        actual=[]
        try:
            for action in actions:
                obs,final,stats=runner.step([action]);actual.append(obs[0].copy())
                if stats[0,1]:break
        finally: runner.close()
        actual=np.stack(actual)
        # The root reference's display transform is native world camera state;
        # all 288 transport values, not just the visible torso, must match.
        np.testing.assert_array_equal(actual,reference)
        report[name]=dict(frames=len(actual),all_288_float32_channels_exact=True)
    single=FlashRunner(1,autoreset=True,log_dir=output/'single')
    batch=FlashRunner(3,autoreset=True,log_dir=output/'batch')
    try:
        np.testing.assert_array_equal(single.initial[0],batch.initial[2])
        initial=single.initial.copy()
        for i in range(75):
            a=[4,5,10][i%3]
            one=single.step([a]);many=batch.step([0,15,a])
            for x,y in zip(one,many):np.testing.assert_array_equal(x[0],y[2])
        # Wall-clock idle must not change the solver or observation state.
        before=single.reset();time.sleep(.15);after=single.reset()
        np.testing.assert_array_equal(initial,before)
        np.testing.assert_array_equal(before,after)
        one=single.step([4],[0])
        np.testing.assert_array_equal(one[0],initial)
        assert one[2][0,2]==0 and one[2][0,0]==0
        report['reset_isolation_and_mask']=dict(batch_vs_single_exact=True,fresh_reset_exact=True,
            inactive_frames_and_reward_zero=True)
    finally: single.close();batch.close()
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    validate(**vars(parser.parse_args()))
