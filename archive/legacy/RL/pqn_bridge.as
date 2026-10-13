pqnReady = false;
pqnFault = false;
pqnBusy = false;
pqnEncode = function(value) {
   if(value == 0) { return "0,0,0"; }
   var sign = value < 0 ? -1 : 1;
   var mantissa = Math.abs(value);
   var exponent = 0;
   while(mantissa >= 2) { mantissa /= 2; exponent++; }
   while(mantissa < 1) { mantissa *= 2; exponent--; }
   mantissa *= 4503599627370496;
   var hi = Math.floor(mantissa / 67108864);
   var lo = mantissa - hi * 67108864;
   return (sign * hi) + "," + lo + "," + (exponent - 52);
};
pqnDecode = function(value) {
   var parts = value.split(",");
   var hi = Number(parts[0]);
   var result = (Math.abs(hi) * 67108864 + Number(parts[1])) * Math.pow(2,Number(parts[2]));
   return hi < 0 ? -result : result;
};
pqnDecodeList = function(value) {
   var parts = value.split("|");
   for(var i = 0; i < parts.length; i++) { parts[i] = pqnDecode(parts[i]); }
   return parts;
};
pqnRequest = function() {
   if(pqnBusy) { return; }
   pqnBusy = true;
   pqnRequestStarted = getTimer();
   pqnPreRequestGapMs = pqnLastAppliedAt == undefined ? 0 : pqnRequestStarted - pqnLastAppliedAt;
   var receiver = new LoadVars();
   receiver.owner = this;
   receiver.onLoad = function(success) {
      var clip = this.owner;
      var received = getTimer();
      clip.pqnBusy = false;
      if(!success || this.ok != "1" || Number(this.frame) != clip.autoFrame + 1) {
         clip.pqnFault = true;
         trace("PQN_FAULT," + clip.autoFrame);
         return;
      }
      clip.pqnBase = Number(this.frame);
      clip.pqnActions = this.actions;
      clip.pqnAngles = clip.pqnDecodeList(this.angles);
      clip.pqnVelocities = clip.pqnDecodeList(this.velocities);
      clip.pqnScales = clip.pqnDecodeList(this.scales);
      clip.pqnRoundTripMs = received - clip.pqnRequestStarted;
      clip.pqnDecodeMs = getTimer() - received;
      clip.pqnReadyAt = getTimer();
      clip.pqnReady = true;
   };
   receiver.load("http://127.0.0.1:" + _root.pqnPort + "/action?token=" + _root.pqnToken +
      "&frame=" + (autoFrame + 1) + "&b=" + pqnEncode(body._rotation) +
      "&v=" + pqnEncode(bs) + "&q=" + pqnEncode(bi) + "&o=" + pqnEncode(_rotation));
};
pqnBeforeStep = function() {
   if(pqnFault) { return false; }
   if(!pqnReady) { pqnRequest(); return false; }
   var i = autoFrame + 1 - pqnBase;
   if(i >= pqnActions.length || Math.abs(body._rotation - pqnAngles[i]) > 0.00000001 ||
      Math.abs(bs - pqnVelocities[i]) > 0.00000001 || Math.abs(bi - pqnScales[i]) > 0.000000001) {
      pqnReady = false;
      trace("PQN_REPLAN," + (autoFrame + 1));
      pqnRequest();
      return false;
   }
   pqnAction = pqnActions.charCodeAt(i) - 49;
   if(_root.pqnProfile == "1") {
      trace("PQN_TIMING," + (autoFrame + 1) + ";" + pqnRoundTripMs + ";" +
         pqnDecodeMs + ";" + (getTimer() - pqnReadyAt) + ";" + pqnPreRequestGapMs);
   }
   pqnLastAppliedAt = getTimer();
   return true;
};
pqnAfterStep = function() {
   if(pqnFault || going != "yes") { return; }
   // Send from the state just produced, while the next enterFrame is still pending.
   if(autoFrame + 1 - pqnBase >= pqnActions.length) {
      pqnReady = false;
      pqnRequest();
   }
};
pqnRequest();
