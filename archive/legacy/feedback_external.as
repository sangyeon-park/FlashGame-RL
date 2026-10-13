// Cheap per-frame client. Search runs in Python, never inside this callback.
netBusy = false;
netActive = undefined;
netNew = undefined;
netFault = undefined;
netTerminal = false;
netTerminalReported = false;
netStarted = false;
// Integers below 2^27 have exact decimal conversion in this AVM1 version.
// Normalize using powers of two, then split the 53-bit mantissa into two parts.
netEncode = function(value) {
   if(value == 0) { return "0,0,0"; }
   var sign = value < 0 ? -1 : 1;
   var mantissa = Math.abs(value);
   if(!isFinite(mantissa) || mantissa < Math.pow(2,-500) || mantissa > Math.pow(2,500)) {
      return "invalid";
   }
   var exponent = 0;
   while(mantissa >= 2) { mantissa /= 2; exponent++; }
   while(mantissa < 1) { mantissa *= 2; exponent--; }
   mantissa *= 4503599627370496;
   var hi = Math.floor(mantissa / 67108864);
   var lo = mantissa - hi * 67108864;
   return (sign * hi) + "," + lo + "," + (exponent - 52);
};
netDecode = function(value) {
   var parts = value.split(",");
   if(parts.length != 3) { return Number("invalid"); }
   var hi = Number(parts[0]);
   var lo = Number(parts[1]);
   var exponent = Number(parts[2]);
   if(hi == 0 && lo == 0 && exponent == 0) { return 0; }
   if(!isFinite(hi) || !isFinite(lo) || !isFinite(exponent) ||
      Math.floor(hi) != hi || Math.floor(lo) != lo || Math.floor(exponent) != exponent ||
      Math.abs(hi) < 67108864 || Math.abs(hi) >= 134217728 ||
      lo < 0 || lo >= 67108864 || exponent < -552 || exponent > 448) {
      return Number("invalid");
   }
   var result = (Math.abs(hi) * 67108864 + lo) * Math.pow(2,exponent);
   return hi < 0 ? -result : result;
};
netDecodeList = function(value) {
   var items = value.split("|");
   for(var i = 0; i < items.length; i++) { items[i] = netDecode(items[i]); }
   return items;
};
netMatches = function(plan, frame) {
   var i = frame - Number(plan.base);
   return i >= 0 && i < plan.actions.length &&
      Math.abs(body._rotation - plan.bs[i]) <= 0.0000001 &&
      Math.abs(bs - plan.vs[i]) <= 0.000001 &&
      Math.abs(_rotation - plan.os[i]) <= 0.0000001 &&
      Math.abs((bi + 0.002) - plan.qs[i]) <= 0.00000001;
};
netReportMismatch = function(plan,frame) {
   var i = frame - Number(plan.base);
   trace("STORK_NET_MISMATCH," + frame + "," + plan.base + "," + (plan.actions.length - i) + "," +
      (body._rotation - plan.bs[i]) + "," + (bs - plan.vs[i]) + "," +
      (_rotation - plan.os[i]) + "," + ((bi + 0.002) - plan.qs[i]));
};
netRequest = function() {
   var frame = autoFrame + 1;
   var prefix = "";
   if(netActive != undefined) {
      var offset = frame - Number(netActive.base);
      prefix = netActive.actions.substr(offset,12);
   }
   var receiver = new LoadVars();
   receiver.owner = this;
   receiver.onLoad = function(success) {
      var clip = this.owner;
      clip.netBusy = false;
      if(!success || this.ok != "1") {
         var failure = "request_failed_" + this.error;
         if(success && this.error == "ValueError_planner_no_safe_action" && clip.netActive != undefined) {
            // The request includes the remaining committed actions as a prefix.
            // Drain those verified-safe actions, then let the original game apply
            // a neutral input and perform its own game-over transition.
            clip.netTerminal = true;
            trace("STORK_NET_TERMINAL," + (clip.autoFrame + 1) + "," + failure);
         } else {
            clip.netFault = failure;
         }
         return;
      }
      if(this.protocol != "int26_v1") { clip.netFault = "protocol_mismatch"; return; }
      this.bs = clip.netDecodeList(this.angles);
      this.vs = clip.netDecodeList(this.velocities);
      this.os = clip.netDecodeList(this.outers);
      this.qs = clip.netDecodeList(this.scales);
      clip.netNew = this;
   };
   netBusy = true;
   netRequestAt = getTimer();
   receiver.load("http://127.0.0.1:" + _root.storkPort + "/plan?token=" + _root.storkToken +
      "&protocol=int26_v1&frame=" + frame + "&b=" + netEncode(body._rotation) + "&v=" + netEncode(bs) + "&o=" + netEncode(_rotation) +
      "&q=" + netEncode(bi + 0.002) + "&prefix=" + prefix);
};
netBeforeStep = function() {
   var frame = autoFrame + 1;
   if(netBusy && getTimer() - netRequestAt > 8000) { netFault = "request_timeout"; }
   if(netFault != undefined) {
      trace("STORK_NET_ERROR," + netFault + "," + frame);
      trace("STORK_TEST_DONE,network_abort," + autoFrame);
      return false;
   }
   if(netNew != undefined && Number(netNew.base) <= frame) {
      if(netMatches(netNew,frame)) {
         netActive = netNew;
         trace("STORK_NET_PLAN," + frame + "," + netNew.plan_ms + "," + netNew.actions.length);
      } else {
         trace("STORK_NET_REJECT," + frame + "," + netNew.base);
         netReportMismatch(netNew,frame);
      }
      netNew = undefined;
   }
   if(netActive == undefined) {
      if(netStarted) { netFault = "buffer_underflow"; return false; }
      if(!netBusy && netNew == undefined) { netRequest(); }
      return false; // Startup only: render loop remains live; no physics yet.
   }
   var activeOffset = frame - Number(netActive.base);
   var activeRemaining = netActive.actions.length - activeOffset;
   if(netTerminal && activeRemaining <= 0) {
      if(!netTerminalReported) {
         trace("STORK_NET_TERMINAL_DRAINED," + frame);
         netTerminalReported = true;
      }
      netAction = 0;
      return true;
   }
   if(!netMatches(netActive,frame)) {
      netFault = activeRemaining <= 0 ? "buffer_underflow" : "state_mismatch";
      netReportMismatch(netActive,frame);
      return false; // Abort on next tick, never fabricate an action or hide a pause.
   }
   if(!netStarted) {
      netStarted = true;
      trace("STORK_NET_READY," + frame + "," + (getTimer() - autoLogStarted));
   }
   if(!netTerminal && !netBusy && netNew == undefined) { netRequest(); }
   netAction = netActive.actions.charCodeAt(activeOffset) - 49;
   return true;
};
