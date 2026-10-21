      // Read-only native initialization export for the direct execution port.
      public function rlTranslate(dx:Number,dy:Number,vx:Number,vy:Number):void {
         for(var k:int=0;k<12;k++) {
            var body:b2Body=Body(view.world.getChildByName(rlBodyNames[k])).b2body;
            body.SetXForm(new b2Vec2(body.GetPosition().x+dx,body.GetPosition().y+dy),body.GetAngle());
            body.SetLinearVelocity(new b2Vec2(vx,vy));
            body.SetAngularVelocity(0);body.WakeUp();
         }
      }
      public function rlJson(value:*):String {
         if(value === null) { return "null"; }
         if(value is String) { return "\""+String(value).split("\\").join("\\\\").split("\"").join("\\\"")+"\""; }
         if(value is Boolean || value is Number || value is int || value is uint) { return String(value); }
         var pieces:Array=[];
         if(value is Array) {
            for(var i:int=0;i<value.length;i++) { pieces.push(rlJson(value[i])); }
            return "["+pieces.join(",")+"]";
         }
         for(var key:String in value) { pieces.push(rlJson(key)+":"+rlJson(value[key])); }
         return "{"+pieces.join(",")+"}";
      }
      public function rlDumpGeometry(out:ByteArray):void {
         var w:World=view.world;
         var bodies:Array=[];
         var bodyObjects:Array=[];
         var joints:Array=[];
         var i:int;
         var item:*;
         for(i=0;i<w.numChildren;i++) {
            item=w.getChildAt(i);
            if(item is Body) {
               var b:b2Body=Body(item).b2body;
               bodyObjects.push(b);
               var shapes:Array=[];
               var shape:b2Shape=b.GetShapeList();
               while(shape) {
                  var sd:Object={type:shape.m_type,density:shape.m_density,
                     friction:shape.m_friction,restitution:shape.m_restitution,
                     sensor:shape.m_isSensor,category:shape.m_filter.categoryBits,
                     mask:shape.m_filter.maskBits,group:shape.m_filter.groupIndex,
                     name:DisplayObject(shape.GetUserData()).name};
                  if(shape is b2PolygonShape) {
                     var polygon:b2PolygonShape=shape as b2PolygonShape;
                     var vertices:Array=[];
                     for(var v:int=0;v<polygon.m_vertexCount;v++) { vertices.push([polygon.m_vertices[v].x,polygon.m_vertices[v].y]); }
                     sd.vertices=vertices;
                  } else {
                     var circle:b2CircleShape=shape as b2CircleShape;
                     sd.radius=circle.m_radius;
                     sd.localPosition=[circle.m_localPosition.x,circle.m_localPosition.y];
                  }
                  shapes.unshift(sd);
                  shape=shape.GetNext();
               }
               var matrix:Matrix=item.transform.matrix;
               bodies.push({name:item.name,x:b.GetPosition().x,y:b.GetPosition().y,
                  angle:b.GetAngle(),flags:b.m_flags,type:b.m_type,
                  linearDamping:b.m_linearDamping,angularDamping:b.m_angularDamping,
                  mass:b.m_mass,inertia:b.m_I,shapes:shapes,
                  display:[item.x,item.y,item.rotation,item.scaleX,item.scaleY],
                  matrix:[matrix.a,matrix.b,matrix.c,matrix.d,matrix.tx,matrix.ty]});
            }
         }
         for(i=0;i<w.numChildren;i++) {
            item=w.getChildAt(i);
            if(item is Joint) {
               var wrapper:Joint=item as Joint;
               var j:b2RevoluteJoint=rlFindJoint(wrapper);
               if(j) {
                  joints.push({name:item.name,body1:bodyObjects.indexOf(j.m_body1),
                    body2:bodyObjects.indexOf(j.m_body2),
                    anchor1:[j.m_localAnchor1.x,j.m_localAnchor1.y],
                    anchor2:[j.m_localAnchor2.x,j.m_localAnchor2.y],
                    referenceAngle:j.m_referenceAngle,lower:j.m_lowerAngle,upper:j.m_upperAngle,
                    maxMotorTorque:j.m_maxMotorTorque,motorSpeed:j.m_motorSpeed,
                    enableMotor:j.m_enableMotor,enableLimit:j.m_enableLimit,
                    collideConnected:j.m_collideConnected,spring:wrapper.spring,
                    springConstant:wrapper.springConstant,springDamping:wrapper.springDamping,
                    speedFlag:wrapper.speedFlag,speed1:wrapper.speed1,speed2:wrapper.speed2,
                    positionInBody:wrapper.positionInBody ? [wrapper.positionInBody.x,wrapper.positionInBody.y] : null,
                    display:[wrapper.x,wrapper.y]});
               }
            }
         }
         var result:Object={bodies:bodies,joints:joints,
            viewTarget:[w.centerOn.x,w.centerOn.y],worldDisplay:[w.x,w.y],
            bounds:[w.boundsLeft,w.boundsBottom,w.boundsRight,w.boundsTop],
            gravity:[w.gravityX,w.gravityY],scale:w.scale,timeStep:w.timeStep,iterations:w.iterations,
            tracksCreated:tracksCreated,bodyCount:w.b2world.m_bodyCount,jointCount:w.b2world.m_jointCount,
            viewMatrix:[view.transform.matrix.a,view.transform.matrix.b,view.transform.matrix.c,view.transform.matrix.d,view.x,view.y]};
         out.writeUTFBytes(rlJson(result));
      }
