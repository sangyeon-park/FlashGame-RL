      // Validation-movie-only fixtures. Never inserted into training.swf.
      public function rlFixture(mode:int):void {
         if(mode == 2) {
            _frontKeyCount = 100;
            _frontKeysInARow = 6;
            return;
         }
         var targetX:Number = mode == 0 ? -7610 : -5000;
         var targetY:Number = mode == 0 ? _horse._body2.position.y : 600;
         var dx:Number = targetX - _horse._body2.position.x;
         var dy:Number = targetY - _horse._body2.position.y;
         var bodies:Array = _horse.rlBodies();
         for(var name:String in bodies) {
            var b:Body = bodies[name];
            b.position.x += dx;
            b.position.y += dy;
         }
      }
