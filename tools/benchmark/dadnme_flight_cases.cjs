'use strict';
const fs=require('fs'),path=require('path');
const {build}=require('../../games/dadnme/harness.cjs');
const {runSwf}=require('../../games/dadnme/run_engine.cjs');
const root=path.resolve('games/dadnme'),out=path.resolve('measurements/dadnme_flight_20261101');fs.mkdirSync(out,{recursive:true});
const original=path.join(root,'assets/DadNMe.swf');
const source=JSON.parse(fs.readFileSync('measurements/dadnme_clear_20261101/masks.json'));
const fields=[['game','dude1','x'],['game','dude1','y'],['game','dude1','_currentframe'],['game','dude1','body','_currentframe'],
 ['game','dude1','body','_y'],['game','dude1','body','speed_x'],['game','dude1','body','speed_y'],
 ['game','dude1','punch_group'],['game','dude1','punch_num'],['game','dude1','punched2'],['game','dude1','punching'],
 ['game','dude1','_xscale'],['game','checkpoint'],['_currentframe']];
const cases=[];
function add(name,masks,frames,description,seeded=true){
 const common={original,variant:seeded?'ruffle':'native',seed:10002,masks,fields};
 const replay=build(common),real=build({...common,realKeys:true});
 fs.writeFileSync(path.join(out,name+'_scripted.swf'),replay);fs.writeFileSync(path.join(out,name+'_keys.swf'),real);
 fs.writeFileSync(path.join(out,name+'_masks.json'),JSON.stringify(masks));
 if(seeded){const {traces}=runSwf(replay,{frames:frames+2,seed:10002});fs.writeFileSync(path.join(out,name+'_expected.txt'),traces.slice(0,frames).join('\n')+'\n');}
 cases.push({name,frames,description,seeded});
}
add('policy',source.slice(0,5501),5500,'Exact policy, including the long flight and the vertical stomp-to-flight route.');
for(const parity of [0,1]){const m=source.slice(0,3501);let pulse=-1,was=false;
 for(let j=3191;j<m.length;j++){const down=!!(source[j]&2);if(down&&!was)pulse++;if(down && pulse%2!==parity)m[j]&=~2;was=down;}
 add('half_'+parity,m,3500,'After identical launch, retain alternating S presses, preserving press duration and all other keys.');
}
{const m=source.slice(0,3501);for(let j=3191;j<m.length;j++)m[j]&=~2;add('no_repeat',m,3500,'After identical launch, no additional S.');}
{const m=source.slice(0,3501);for(let j=3191;j<m.length;j++)m[j]|=2;add('hold_s',m,3500,'After identical launch, hold S continuously without release.');}
// Simple real-key repro on the first screen, away from enemies. Wait until the
// original knuckle intro ends (tick 205), not merely until Dad's clip is spawned.
// A short right tap, release, right again arms the original double-tap dash.
for(const period of [7,14]){
 const m=new Array(600).fill(0);m[225]=m[226]=16;m[229]=m[230]=16;
 for(let j=231;j<600;j++)m[j]=16;
 // Hold each S pulse long enough to overlap the original attack-ready window.
 for(let j=232;j<600;j++)if((j-232)%period<period-2)m[j]|=2;
 add('natural_'+period,m,550,'No seeded RNG or Key replacement; original native keyboard, S period '+period+' frames.',false);
}
fs.writeFileSync(path.join(out,'fields.json'),JSON.stringify(fields));fs.writeFileSync(path.join(out,'cases.json'),JSON.stringify(cases,null,2));console.log(cases);
