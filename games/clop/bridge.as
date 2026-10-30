      private var rlSocket:Socket;
      private var rlPending:int = -1;
      private var rlWorlds:Array = [];
      private var rlLimit:int = 18000;
      private var rlAutoReset:Boolean = true;
      private var rlReference:Boolean = false;
      private function rlSetup():void {
         FlxG.reset();
         FlxG.resetCameras();
         rlLimit = loaderInfo.parameters.rlLimit ? int(loaderInfo.parameters.rlLimit) : 18000;
         rlReference = loaderInfo.parameters.rlReference == "1";
         rlSocket = new Socket();
         rlSocket.endian = Endian.LITTLE_ENDIAN;
         rlSocket.addEventListener(ProgressEvent.SOCKET_DATA,rlData);
         rlSocket.addEventListener(IOErrorEvent.IO_ERROR,rlError);
         rlSocket.addEventListener(SecurityErrorEvent.SECURITY_ERROR,rlError);
         rlSocket.connect("127.0.0.1",int(loaderInfo.parameters.rlPort));
      }
      private function rlError(event:Event):void { trace("CLOP_ERROR "+event); }
      private function rlNew(index:int):void {
         if(index < rlWorlds.length && rlWorlds[index]) {
            rlWorlds[index].state.rlDispose();
         }
         FlxG.resetInput();
         FlxG.elapsed = 0;
         var stateClass:Class = getDefinitionByName("PlayState") as Class;
         var state:Object = new stateClass(true);
         state.create();
         var e:Object = {state:state,frames:0,epReturn:0,mask:0,startX:state.rlX(),seed:0.123};
         rlWorlds[index] = e;
         _requestedReset = false;
         _state = _requestedState = state;
      }
      private function rlTick(e:Object, mask:int):void {
         _state = _requestedState = e.state;
         FlxG.globalSeed = e.seed;
         FlxG.keys.rlMask(mask,e.mask);
         // Reference uses the original FlxGame.step/update chain. Direct mode
         // calls the exact same original PlayState.update without UI plugins.
         if(rlReference) { step(); }
         else {
            FlxG.updateInput();
            FlxG.elapsed = FlxG.timeScale * (_step/1000);
            _state.update();
         }
         e.seed = FlxG.globalSeed;
         e.mask = mask;
         e.frames++;
      }
      private function rlReply(reply:ByteArray):void {
         rlSocket.writeUnsignedInt(reply.length);
         rlSocket.writeBytes(reply);
         rlSocket.flush();
      }
      private function rlData(event:ProgressEvent):void {
         try {
            while(true) {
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
               var i:int;
               var count:int;
               var e:Object;
               if(command == 0 || command == 2) {
                  count = request.readUnsignedInt();
                  if(command == 0) { rlAutoReset = request.readUnsignedInt() != 0; }
                  reply.writeUnsignedInt(count);
                  for(i=0;i<count;i++) {
                     rlNew(i);
                     rlWorlds[i].state.rlObserve(reply,0,0,rlLimit);
                  }
               } else if(command == 1) {
                  reply.writeUnsignedInt(rlWorlds.length);
                  for(i=0;i<rlWorlds.length;i++) {
                     e = rlWorlds[i];
                     var state:Object = e.state;
                     var mask:int = request.readUnsignedByte();
                     var active:Boolean = request.readUnsignedByte() != 0;
                     if(active && (state.rlEnded() || e.frames >= rlLimit)) {
                        throw new Error("Step after terminal state requires reset");
                     }
                     var before:Number = state.rlX();
                     if(active) { rlTick(e,mask); }
                     var reward:Number = active ? (before-state.rlX())/48 : 0;
                     var terminated:Boolean = active && state.rlEnded();
                     var truncated:Boolean = active && !terminated && e.frames >= rlLimit;
                     e.epReturn += reward;
                     // Statistics: reward,terminated,truncated,frames,return,
                     // leftward torso distance (48px/unit),game score,success,velocity.
                     reply.writeFloat(reward);
                     reply.writeFloat(terminated ? 1 : 0);
                     reply.writeFloat(truncated ? 1 : 0);
                     reply.writeFloat(e.frames);
                     reply.writeFloat(e.epReturn);
                     reply.writeFloat((e.startX-state.rlX())/48);
                     reply.writeFloat(state.rlScore());
                     reply.writeFloat(state.rlSuccess ? 1 : 0);
                     reply.writeFloat(state.rlVelocity());
                     state.rlObserve(reply,e.mask,e.frames,rlLimit);
                     var reset:Boolean = (terminated || truncated) && rlAutoReset;
                     reply.writeByte(reset ? 1 : 0);
                     if(reset) {
                        rlNew(i);
                        rlWorlds[i].state.rlObserve(reply,0,0,rlLimit);
                     }
                  }
               } else { throw new Error("Unknown CLOP command "+command); }
               rlReply(reply);
            }
         } catch(error:Error) {
            trace("CLOP_ERROR "+error.getStackTrace());
            var bytes:ByteArray = new ByteArray();
            bytes.writeUTFBytes(error.toString()+" "+error.getStackTrace());
            rlSocket.writeUnsignedInt(0xffffffff);
            rlSocket.writeUnsignedInt(bytes.length);
            rlSocket.writeBytes(bytes);
            rlSocket.flush();
         }
      }
