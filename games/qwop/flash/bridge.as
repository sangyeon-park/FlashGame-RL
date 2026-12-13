      // Original SWF training transport. No Box2D numerical code is replaced.
      public var rlHeadless:Boolean = true;
      public var rlSocket:Socket;
      public var rlTemplate:Matrix;
      public var rlEnvs:Array = [];
      public var rlCurrent:int = -1;
      public var rlPending:int = -1;
      public var rlLimit:int = 7500;
      public var rlAutoReset:Boolean = true;
      public var rlPhase:String = "start";
      public var rlFields:Array = ["view","seg0","seg1","seg2","tracksCreated","needHurdle","PitCreated","SpeedArray","currentHurdle","currentHurdleTop","currentJoint","QDOWN","WDOWN","ODOWN","PDOWN"];
      public var rlBodyNames:Array = ["cbody","chead","cluarm","clcalf","clfoot","clfarm","clthigh","cruarm","crcalf","crfoot","crfarm","crthigh","hurdle0","hurdle1"];
      public var rlJointNames:Array = ["__id3_","lajoint","__id2_","ltjoint","lcjoint","lankle","rajoint","__id1_","rtjoint","rcjoint","rankle","hjoint"];

      public function rlSetup():void {
         rlLimit = loaderInfo.parameters.rlLimit ? int(loaderInfo.parameters.rlLimit) : 7500;
         rlSocket = new Socket();
         rlSocket.endian = Endian.LITTLE_ENDIAN;
         rlSocket.addEventListener(Event.CONNECT,rlConnected);
         rlSocket.addEventListener(ProgressEvent.SOCKET_DATA,rlData);
         rlSocket.addEventListener(IOErrorEvent.IO_ERROR,rlError);
         rlSocket.addEventListener(SecurityErrorEvent.SECURITY_ERROR,rlError);
         rlSocket.connect("127.0.0.1",int(loaderInfo.parameters.rlPort));
      }
      public function rlError(event:Event):void { trace("QWOP_FLASH_ERROR "+event.toString()); }
      public function rlConnected(event:Event):void { trace("QWOP_FLASH_READY"); }
      public function rlSave():void {
         if(rlCurrent < 0) { return; }
         var e:Object = rlEnvs[rlCurrent];
         for each(var name:String in rlFields) { e[name] = this[name]; }
         e.globals = GlobalVars.vars;
      }
      public function rlBind(index:int):void {
         if(rlCurrent == index) { return; }
         rlSave();
         rlCurrent = index;
         var e:Object = rlEnvs[index];
         for each(var name:String in rlFields) { this[name] = e[name]; }
         GlobalVars.vars = e.globals;
      }
      public function rlNew(index:int):void {
         rlPhase = "save";
         rlSave();
         var old:Object = index < rlEnvs.length ? rlEnvs[index] : null;
         if(old && old.view) {
            old.view.cleanUp();
            if(old.view.parent) { old.view.parent.removeChild(old.view); }
         }
         rlCurrent = -1;
         GlobalVars.vars = {Muted:true,highScore:0,HSDistance:0,timeElapsed:0,lastBallTime:0,SandPitAt:40000};
         view = new DemoView1();
         rlPhase = "new view";
         view.transform.matrix = rlTemplate.clone();
         addChild(view);
         view.initialize();
         rlPhase = "view initialized";
         Secure = true;
         QDOWN = WDOWN = ODOWN = PDOWN = false;
         SpeedArray = [];
         initialize(null);
         rlPhase = "controller initialized";
         view.world.paused = false;
         view.visible = false;
         var e:Object = {frames:0,epReturn:0,first100:-1};
         rlEnvs[index] = e;
         rlCurrent = index;
         rlSave();
         rlPhase = "saved new environment";
      }
      public function rlData(event:ProgressEvent):void {
         try {
            if(rlPending < 0 && rlSocket.bytesAvailable >= 4) { rlPending = rlSocket.readUnsignedInt(); }
            if(rlPending < 0 || rlSocket.bytesAvailable < rlPending) { return; }
            var request:ByteArray = new ByteArray();
            request.endian = Endian.LITTLE_ENDIAN;
            rlSocket.readBytes(request,0,rlPending);
            request.position = 0;
            rlPending = -1;
            var command:int = request.readUnsignedInt();
            var reply:ByteArray = new ByteArray();
            reply.endian = Endian.LITTLE_ENDIAN;
            var count:int;
            var i:int;
            if(command == 0) {
               count = request.readUnsignedInt();
               rlAutoReset = request.readUnsignedInt() != 0;
               for(i=0;i<count;i++) { rlNew(i); }
               reply.writeUnsignedInt(count);
               for(i=0;i<count;i++) { rlBind(i); rlWriteObservation(reply); }
            } else if(command == 1) {
               count = rlEnvs.length;
               reply.writeUnsignedInt(count);
               for(i=0;i<count;i++) {
                  rlBind(i);
                  var action:int = request.readUnsignedByte();
                  var active:Boolean = request.readUnsignedByte() != 0;
                  var e:Object = rlEnvs[i];
                  if(active) {
                     QDOWN = (action & 1) != 0;
                     WDOWN = (action & 2) != 0;
                     ODOWN = (action & 4) != 0;
                     PDOWN = (action & 8) != 0;
                     view.world.dispatchEvent(new Event("rlFrame"));
                     everyFrame(null);
                     e.frames++;
                     if(e.first100 < 0 && Body(view.world.getChildByName("cbody")).b2body.GetPosition().x / 10 >= 100) { e.first100 = e.frames; }
                  }
                  var reward:Number = active ? rlReward() : 0;
                  e.epReturn += reward;
                  var success:Boolean = Boolean(GlobalVars.vars.JumpLanded) && !rlFallen();
                  var ended:Boolean = Boolean(GlobalVars.vars.GameEnded);
                  var timeout:Boolean = e.frames >= rlLimit;
                  reply.writeFloat(reward);
                  reply.writeFloat(active && (ended || timeout) ? 1 : 0);
                  reply.writeFloat(e.frames);
                  reply.writeFloat(e.epReturn);
                  reply.writeFloat(Body(view.world.getChildByName("cbody")).b2body.GetPosition().x / 10);
                  reply.writeFloat(Number(GlobalVars.vars.score));
                  reply.writeFloat(success ? 1 : 0);
                  reply.writeFloat(e.first100);
                  reply.writeFloat(Body(view.world.getChildByName("cbody")).b2body.GetLinearVelocity().x / 10);
                  rlWriteObservation(reply);
                  var reset:Boolean = active && (ended || timeout) && rlAutoReset;
                  reply.writeByte(reset ? 1 : 0);
                  if(reset) { rlNew(i); rlWriteObservation(reply); }
               }
            } else if(command == 2) {
               count = request.readUnsignedInt();
               reply.writeUnsignedInt(count);
               for(i=0;i<count;i++) { rlNew(i); rlWriteObservation(reply); }
            } else { throw new Error("Unknown command"); }
            rlSave();
            rlSocket.writeUnsignedInt(reply.length);
            rlSocket.writeBytes(reply);
            rlSocket.flush();
         } catch(error:Error) {
            var message:String = error.toString()+" phase="+rlPhase;
            trace("QWOP_FLASH_ERROR "+message+" "+error.getStackTrace());
            var errorBytes:ByteArray = new ByteArray();
            errorBytes.writeUTFBytes(message);
            rlSocket.writeUnsignedInt(4294967295);
            rlSocket.writeUnsignedInt(errorBytes.length);
            rlSocket.writeBytes(errorBytes);
            rlSocket.flush();
         }
      }
      public function rlReward():Number {
         var w:World = view.world;
         var head:b2Body = Body(w.getChildByName("chead")).b2body;
         var torso:b2Body = Body(w.getChildByName("cbody")).b2body;
         var floor:b2Body = seg0.b2body;
         var shape:b2PolygonShape = floor.GetShapeList() as b2PolygonShape;
         var floorTop:Number = 1e30;
         for(var vertexIndex:int=0;vertexIndex<shape.m_vertexCount;vertexIndex++) { floorTop = Math.min(floorTop,floor.GetWorldPoint(shape.m_vertices[vertexIndex]).y); }
         var height:Number = (floorTop-head.GetWorldCenter().y)/10;
         var deficit:Number = Math.max(1.3-height,0)/1.3*4;
         var heightFactor:Number = Math.exp(-Math.LN10*deficit*deficit);
         var upright:Number = Math.max(0,Math.min((-Math.sin(torso.GetAngle())+1)/1.9,1));
         var momentum:Number = 0;
         var mass:Number = 0;
         for(var i:int=0;i<12;i++) {
            var body:b2Body = Body(w.getChildByName(rlBodyNames[i])).b2body;
            mass += body.GetMass();
            momentum += body.GetMass()*body.GetLinearVelocity().x;
         }
         var speed:Number = 0.04*30/10*momentum/mass;
         var ratio:Number = Math.max(0,Math.min(speed/3,1));
         var quality:Number = 0;
         var names:Array = ["lajoint","rajoint","ltjoint","rtjoint","lcjoint","rcjoint"];
         var caps:Array = [1000,1000,6000,6000,3000,3000];
         for(i=0;i<6;i++) {
            var j:b2RevoluteJoint = Joint(w.getChildByName(names[i])).joint as b2RevoluteJoint;
            var effort:Number = j.m_motorForce/caps[i];
            quality += Math.max(0,1-effort*effort);
         }
         return heightFactor*upright*(0.8+0.2*quality/6)*ratio*ratio;
      }
      public function rlFallen():Boolean {
         for(var i:int=0;i<12;i++) {
            var box:HitBox = view.world.getChildByName(rlBodyNames[i]) as HitBox;
            if(box && box.fallen) { return true; }
         }
         return false;
      }
      public function rlFindJoint(wrapper:Joint):b2RevoluteJoint {
         if(wrapper.joint) { return wrapper.joint as b2RevoluteJoint; }
         var candidate:b2Joint=view.world.b2world.GetJointList();
         while(candidate) {
            if(candidate.GetUserData() == wrapper) { return candidate as b2RevoluteJoint; }
            candidate=candidate.GetNext();
         }
         return null;
      }
      public function rlWriteObservation(out:ByteArray):void {
         var w:World = view.world;
         var torso:b2Body = Body(w.getChildByName("cbody")).b2body;
         var tx:Number = torso.GetPosition().x;
         var i:int;
         var k:int;
         var body:b2Body;
         var object:Body;
         for(i=0;i<14;i++) {
            object = w.getChildByName(rlBodyNames[i]) as Body;
            if(object == null) { for(k=0;k<8;k++) { out.writeFloat(0); } }
            else {
               body = object.b2body;
               var a:Number = body.GetAngle();
               var p:b2Vec2 = body.GetPosition();
               var v:b2Vec2 = body.GetLinearVelocity();
               out.writeFloat(i == 0 ? p.x/1000 : (p.x-tx)/10);
               out.writeFloat(p.y/10);
               out.writeFloat(a/Math.PI);
               out.writeFloat(Math.sin(a)); out.writeFloat(Math.cos(a));
               out.writeFloat(v.x/20); out.writeFloat(v.y/20); out.writeFloat(body.m_angularVelocity/10);
            }
         }
         for(i=0;i<12;i++) {
            var wrapper:Joint = w.getChildByName(rlJointNames[i]) as Joint;
            if(wrapper == null) { for(k=0;k<11;k++) { out.writeFloat(0); } }
            else {
                 var j:b2RevoluteJoint = rlFindJoint(wrapper);
               out.writeFloat(j.GetJointAngle()/Math.PI);
               out.writeFloat((j.m_body2.m_angularVelocity-j.m_body1.m_angularVelocity)/10);
               out.writeFloat(j.m_motorSpeed/10);
               out.writeFloat(j.m_lowerAngle/Math.PI); out.writeFloat(j.m_upperAngle/Math.PI);
               out.writeFloat(j.m_enableMotor ? 1 : 0); out.writeFloat(j.m_enableLimit ? 1 : 0);
               out.writeFloat(j.m_pivotForce.x/100); out.writeFloat(j.m_pivotForce.y/100);
               out.writeFloat(j.m_motorForce/100); out.writeFloat(j.m_limitForce/100);
            }
         }
         var contacts:Array = [];
         for(i=0;i<28;i++) { contacts[i] = 0; }
         var contact:b2Contact = w.b2world.m_contactList;
         while(contact) {
            if(contact.GetManifoldCount() > 0) {
               var n1:String = DisplayObject(contact.GetShape1().GetUserData()).name;
               var n2:String = DisplayObject(contact.GetShape2().GetUserData()).name;
               var i1:int = rlBodyNames.indexOf(n1);
               var i2:int = rlBodyNames.indexOf(n2);
               if(i1 >= 0) {
                  if(n2 == "track" || n2 == "track1" || n2 == "track2") { contacts[i1] = 1; }
                  if(n2 == "hurdle0" || n2 == "hurdle1") { contacts[14+i1] = 1; }
               }
               if(i2 >= 0) {
                  if(n1 == "track" || n1 == "track1" || n1 == "track2") { contacts[i2] = 1; }
                  if(n1 == "hurdle0" || n1 == "hurdle1") { contacts[14+i2] = 1; }
               }
            }
            contact = contact.GetNext();
         }
         for(i=0;i<28;i++) { out.writeFloat(contacts[i]); }
         out.writeFloat(-w.x/20000);
         out.writeFloat(seg0.b2body.GetPosition().x/1000);
         out.writeFloat(seg1.b2body.GetPosition().x/1000);
         out.writeFloat(seg2.b2body.GetPosition().x/1000);
         out.writeFloat(QDOWN ? 1 : 0); out.writeFloat(WDOWN ? 1 : 0);
         out.writeFloat(ODOWN ? 1 : 0); out.writeFloat(PDOWN ? 1 : 0);
         out.writeFloat(GlobalVars.vars.Jumped ? 1 : 0);
         out.writeFloat(GlobalVars.vars.JumpLanded ? 1 : 0);
         out.writeFloat(rlFallen() ? 1 : 0);
         out.writeFloat(GlobalVars.vars.GameEnded ? 1 : 0);
         out.writeFloat(1);
         out.writeFloat(Number(GlobalVars.vars.score)/100);
         out.writeFloat(rlEnvs[rlCurrent].frames/30/3000);
         out.writeFloat(rlEnvs[rlCurrent].frames/rlLimit);
      }
