      public var rlSuccess:Boolean = false;
      public function rlEnded():Boolean { return _gameOver || rlSuccess; }
      public function rlX():Number { return _horse._body2.position.x; }
      public function rlScore():Number { return _score; }
      public function rlVelocity():Number { return -_horse._body2.velocity.x / 48; }
      public function rlDispose():void {
         _space.clear();
         destroy();
      }
      public function rlObserve(out:ByteArray, mask:int, frames:int, limit:int):void {
         var names:Array = ["body1","body2","body3","body4","head",
            "rfleg1","rfleg2","rfleg3","rfleg4","lfleg1","lfleg2","lfleg3","lfleg4",
            "rbleg1","rbleg2","rbleg3","rbleg4","lbleg1","lbleg2","lbleg3","lbleg4",
            "tail1","tail2","tail3","tail4","hair1","hair2","hair3","hair4","hair5"];
         var bodies:Array = _horse.rlBodies();
         var origin:Number = _horse._body2.position.x;
         var i:int;
         for(i=0;i<names.length;i++) {
            var b:Body = bodies[names[i]];
            out.writeFloat((b.position.x-origin)/48);
            out.writeFloat(b.position.y/480);
            out.writeFloat(b.rotation/Math.PI);
            out.writeFloat(Math.sin(b.rotation));
            out.writeFloat(Math.cos(b.rotation));
            out.writeFloat(b.velocity.x/480);
            out.writeFloat(b.velocity.y/480);
            out.writeFloat(b.angularVel/20);
            out.writeFloat(b.arbiters.length/10);
         }
         var prefixes:Array = ["rf","lf","rb","lb","b"];
         for(i=0;i<5;i++) {
            for(var k:int=1;k<=4;k++) {
               var m:MotorJoint = _horse["j_"+prefixes[i]+k+"m"];
               out.writeFloat(m.rate/100);
               out.writeFloat(m.maxForce/28500);
               out.writeFloat(m.active ? 1 : 0);
            }
         }
         var timers:Array = _horse.rlStandTimers();
         for(i=0;i<4;i++) {
            var eff:Effector = _horse._effectors[i];
            out.writeFloat(eff.phase);
            out.writeFloat(eff.targetPhase);
            out.writeFloat(Number(timers[i]));
         }
         out.writeFloat(origin/8000);
         out.writeFloat(_score/100);
         out.writeFloat(_frontKeyCount/100);
         out.writeFloat(_frontKeysInARow/100);
         out.writeFloat(_loserMode ? 1 : 0);
         out.writeFloat(_horseAlive ? 1 : 0);
         out.writeFloat(_pause ? 1 : 0);
         out.writeFloat(_horse._controlsEnabled ? 1 : 0);
         out.writeFloat(_numTouchingGround/30);
         out.writeFloat(_noConFrames/60);
         for(i=0;i<4;i++) { out.writeFloat((mask & (1 << i)) != 0 ? 1 : 0); }
         out.writeFloat(Number(frames)/limit);
         out.writeFloat(_timeElapsed/300);
      }
