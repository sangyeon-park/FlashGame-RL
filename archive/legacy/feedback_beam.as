// Receding-horizon feedback, not playback of an offline witness.
// First transition uses the actual outer transform reported by the engine.
autoChoose = function(angle, velocity, outer, scale)
{
   var beam = [{b:angle, v:velocity, o:outer, first:0, margin:95}];
   var best = 0;
   var bestError = 999999;
   var a;
   for(a = -1; a <= 1; a++)
   {
      var error = Math.abs(angle + (velocity + a * scale + outer * scale / 100) + 15);
      if(error < bestError) { bestError = error; best = a; }
   }
   var depth;
   var q = scale;
   for(depth = 0; depth < 12; depth++)
   {
      var next = [];
      var i;
      for(i = 0; i < beam.length; i++)
      {
         var node = beam[i];
         for(a = -1; a <= 1; a++)
         {
            var v = node.v + a * q;
            v += node.o * q / 100;
            var b = node.b + v;
            if(b >= -110 && b <= 80)
            {
               var margin = Math.min(node.margin, Math.min(b + 110, 80 - b));
               next.push({b:b, v:v, o:b / 3, first:depth == 0 ? a : node.first,
                          margin:margin, score:(b + 15) * (b + 15) + 0.3 * v * v});
            }
         }
      }
      if(next.length == 0) { break; }
      next.sort(function(x, y) {
         if(x.margin != y.margin) { return y.margin - x.margin; }
         return x.score - y.score;
      });
      if(next.length > 32) { next.length = 32; }
      beam = next;
      best = beam[0].first;
      q += 0.002;
   }
   return best;
};
