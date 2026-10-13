// Online beam MPC. No prerecorded actions or reference trajectory are loaded.
autoPending = [];
autoWrap = function(angle) {
   angle = angle % 360;
   if(angle < -180) { angle += 360; }
   else if(angle > 180) { angle -= 360; }
   return angle;
};
autoChoose = function(angle, velocity, outer, scale) {
   var horizon = 256;
   var width = 64;
   var slopes = [];
   var h = (scale + 0.002 * (horizon + 64)) / 300;
   var ahead;
   for(ahead = horizon + 63; ahead >= 1; ahead--) {
      h = (scale + 0.002 * ahead) / 300 + h / (1 + h);
      if(ahead <= horizon) { slopes[ahead - 1] = h; }
   }
   var best = -1;
   var bestMargin = -999999;
   var action;
   for(action = -1; action <= 1; action++) {
      var fallbackV = velocity + action * scale;
      fallbackV += outer * scale / 100;
      var fallbackB = autoWrap(angle + fallbackV);
      var fallbackMargin = Math.min(fallbackB + 110, 80 - fallbackB);
      if(fallbackMargin > bestMargin) { bestMargin = fallbackMargin; best = action; }
   }
   var beam = [{b:angle, v:velocity, o:outer}];
   var last = beam[0];
   var q = scale;
   var depth;
   for(depth = 0; depth < horizon; depth++) {
      var next = [];
      var i;
      for(i = 0; i < beam.length; i++) {
         var node = beam[i];
         for(action = -1; action <= 1; action++) {
            var v = node.v + action * q;
            v += node.o * q / 100;
            var b = autoWrap(node.b + v);
            if(b >= -109.99 && b <= 79.99) {
               var residual = autoWrap(autoWrap(v) + slopes[depth] * b);
               next.push({b:b, v:v, o:b / 3, parent:node, action:action,
                          score:residual * residual + 0.0000000001 * b * b,
                          order:next.length});
            }
         }
      }
      if(next.length == 0) { break; }
      next.sort(function(x,y) {
         if(x.score < y.score) { return -1; }
         if(x.score > y.score) { return 1; }
         return x.order - y.order;
      });
      if(next.length > width) { next.length = width; }
      beam = next;
      last = beam[0];
      q += 0.002;
   }
   var plan = [];
   while(last.parent != undefined) {
      plan.push(last.action);
      last = last.parent;
   }
   plan.reverse();
   var old = [];
   var pb = angle;
   var pv = velocity;
   var po = outer;
   var pq = scale;
   var j;
   for(j = 0; j < autoPending.length; j++) {
      action = autoPending[j];
      pv += action * pq;
      pv += po * pq / 100;
      pb = autoWrap(pb + pv);
      po = pb / 3;
      if(pb < -109.99 || pb > 79.99) { break; }
      old.push(action);
      pq += 0.002;
   }
   autoRetained = old.length > plan.length;
   if(autoRetained) { plan = old; }
   autoPlanDepth = plan.length;
   if(plan.length > 0) { best = plan.shift(); }
   autoPending = plan;
   return best;
};
