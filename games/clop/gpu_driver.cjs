// This file is appended to the original Nape compilation in an isolated build
// process. Keep its functions in the Haxe JavaScript subset (no host services).
function clopMakeGpuState(scene,tables) {
 var s={space:scene.space,bodies:scene.bodies,motors:scene.motors,tables:tables,
  limit:scene.limit,frames:0,epReturn:0,startX:scene.startX,score:0,alive:true,
  ended:false,success:false,lame:false,frontCount:0,frontRow:0,groundContacts:0,
  noContacts:0,time:0,paused:false,mask:0,enabled:true,phase:[],target:[],timers:[],output:[]};
 s.bits=[4,1,2,8];s.bodyTargets=[.05,.87,-.07,-1.79];
 var i=0;while(i<4){s.phase.push(scene.horse._effectors[i].phase);s.target.push(scene.horse._effectors[i].targetPhase);s.timers.push(scene.horse._standTimers[i]);i++;}
 s.die=function(){if(this.ended)return;this.enabled=false;this.alive=false;var j=0;while(j<18){this.motors[j].set_active(false);j++;}this.ended=true;};
 s.beginContact=function(c){
  var iter=c.get_arbiters().iterator();if(!iter.hasNext())return;
  var b1=c.get_int1().get_castBody(),b2=c.get_int2().get_castBody(),arb=iter.next();
  if(b1.get_userData().name==='ground'){this.groundContacts++;if(b2.get_userData().name==='hair')this.die();}
  var contacts=arb.get_collisionArbiter().get_contacts().iterator();
  if(this.alive)while(contacts.hasNext()){var contact=contacts.next();if(b2.get_userData().name==='foot'&&contact.get_fresh()){
   var score=(contact.get_position().get_x()-242)/77*-1;if(score>this.score&&!this.lame)this.score=score;
  }}
 };
 s.endContact=function(c){if(c.get_int1().get_castBody().get_userData().name==='ground')this.groundContacts--;};
 s.step=function(mask){
  var before=this.bodies[1].get_position().get_x(),previous=this.mask;
  if(!this.paused)this.time+=.016;
  var front=((mask&1)!==0&&(previous&1)===0)||((mask&4)!==0&&(previous&4)===0);
  var back=((mask&2)!==0&&(previous&2)===0)||((mask&8)!==0&&(previous&8)===0);
  if(front){this.frontCount++;this.frontRow++;}if(back){this.frontCount-=2;this.frontRow=0;}
  this.frontCount=Math.max(-50,this.frontCount);
  if(this.frontCount>100&&this.frontRow>5&&!this.lame){this.lame=true;var j=8;while(j<16){this.motors[j].set_active(false);j++;}}
  var y=this.bodies[1].get_position().get_y();
  if(before< -7600&&!this.paused){this.enabled=false;this.paused=true;this.success=true;this.ended=true;}
  if(before<5770&&before> -6060&&y>530&&this.enabled)this.die();
  if(!this.paused){var sub=0;while(sub<8){this.space.step(1/480,17,7);sub++;}}
  if(this.groundContacts===0)this.noContacts++;else this.noContacts=0;
  this.mask=mask;
  var bits=this.bits,i=0;
  while(i<4){
   var down=(mask&bits[i])!==0,was=(previous&bits[i])!==0;
   if(this.enabled){if(down&&!was){this.timers[i]=0;this.target[i]=.5;}if(!down&&was)this.target[i]=1;if(!down)this.timers[i]+=.016;}
   var goal=this.target[i]<this.phase[i]?this.target[i]+1:this.target[i];
   this.phase[i]=this.phase[i]*(1-7.75*.01)+goal*(7.75*.01);while(this.phase[i]>1)this.phase[i]-=1;
   var p=Math.max(0,Math.min(1,this.phase[i])),lo=Math.floor(p*16),hi=Math.ceil(p*16),blend=(p*16)%1;
   var table=i<2?this.tables.front:this.tables.back,j=0;
   while(j<4){
    var target=this.timers[i]>1?table[0][j]:table[lo][j]*(1-blend)+table[hi][j]*blend;
    var index=5+i*4+j,angle=this.bodies[index].get_rotation()-this.bodies[j===0?(i<2?1:0):index-1].get_rotation();
    var rate=(target-angle)*27;if(i<2)rate*=.8;this.motors[i*4+j].set_rate(rate);j++;
   }i++;
  }
  var targets=this.bodyTargets,j=0;while(j<4){this.motors[16+j].set_rate((targets[j]-(this.bodies[j===3?4:j+1].get_rotation()-this.bodies[j].get_rotation()))*27);j++;}
  var reward=(before-this.bodies[1].get_position().get_x())/48;this.frames++;this.epReturn+=reward;this.observe(reward);return reward;
 };
 s.observe=function(reward){
  var o=this.output,origin=this.bodies[1].get_position().get_x(),k=0,i=0;
  while(i<30){var b=this.bodies[i],p=b.get_position(),v=b.get_velocity(),a=b.get_rotation();
   o[k++]=(p.get_x()-origin)/48;o[k++]=p.get_y()/480;o[k++]=a/Math.PI;o[k++]=Math.sin(a);o[k++]=Math.cos(a);
   o[k++]=v.get_x()/480;o[k++]=v.get_y()/480;o[k++]=b.get_angularVel()/20;o[k++]=b.get_arbiters().get_length()/10;i++;
  }
  i=0;while(i<20){var m=this.motors[i];o[k++]=m.get_rate()/100;o[k++]=m.get_maxForce()/28500;o[k++]=m.get_active()?1:0;i++;}
  i=0;while(i<4){o[k++]=this.phase[i];o[k++]=this.target[i];o[k++]=this.timers[i];i++;}
  o[k++]=origin/8000;o[k++]=this.score/100;o[k++]=this.frontCount/100;o[k++]=this.frontRow/100;
  o[k++]=this.lame?1:0;o[k++]=this.alive?1:0;o[k++]=this.paused?1:0;o[k++]=this.enabled?1:0;
  o[k++]=this.groundContacts/30;o[k++]=this.noContacts/60;
  i=0;while(i<4){o[k++]=(this.mask&(1<<i))!==0?1:0;i++;}o[k++]=this.frames/this.limit;o[k++]=this.time/300;
  o[k++]=reward;o[k++]=this.ended?1:0;o[k++]=!this.ended&&this.frames>=this.limit?1:0;o[k++]=this.frames;
  o[k++]=this.epReturn;o[k++]=(this.startX-origin)/48;o[k++]=this.score;o[k++]=this.success?1:0;o[k++]= -this.bodies[1].get_velocity().get_x()/48;
 };
 // Validation-only state injection. The public environment reset never calls
 // this method. Fixture results must be labelled separately from original start.
 s.injectFixture=function(mode){
  if(mode===2){this.frontCount=100;this.frontRow=6;}
  else {
   var pos=this.bodies[1].get_position(),dx=(mode===0?-7610:-5000)-pos.get_x(),dy=mode===0?0:600-pos.get_y(),j=0;
   while(j<30){var p=this.bodies[j].get_position();p.set_x(p.get_x()+dx);p.set_y(p.get_y()+dy);j++;}
  }
  this.observe(0);
 };
 // These closures capture one stable object; no CPU callback executes on step.
 var listeners=scene.space.listeners,li=0;
 while(li<listeners.length){
  var listener=listeners.at(li);
  if(listener.event===nape.callbacks.CbEvent.get_BEGIN())listener.handler=function(c){s.beginContact(c);};
  else if(listener.event===nape.callbacks.CbEvent.get_END())listener.handler=function(c){s.endContact(c);};
  else listener.handler=function(c){};li++;
 }
 s.observe(0);return s;
}
