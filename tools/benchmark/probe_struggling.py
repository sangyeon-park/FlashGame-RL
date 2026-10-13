"""Instrument a separate SWF to establish callback order and transition traces."""

from runtime.paths import PROJECT_ROOT, resource_path
import argparse
import json
import os
import subprocess
from pathlib import Path

SOURCE = PROJECT_ROOT / "measurements/gogunbuntu_analysis/20261004"

BOOT = '''stop();
_root.onEnterFrame = function() {
  if (_root._framesloaded >= _root._totalframes) {
    delete _root.onEnterFrame;
    _root.gotoAndStop(21);
  }
};
'''

PROBE = '''
function probeState(g) {
  var b = [];
  for (var i=0; i<g.blockarr.length; i++) { b.push(g.blockarr[i].type+":"+g.blockarr[i]._x); }
  return g.gogoon._y+","+g.gogoon.dy+","+g.status+","+g.click+","+g.rope.tx+","+g.rope.ty+","+g.level+","+g.count+","+g.nextway+","+g.gogoon.body._rotation+","+b.join(";")+","+g.map.join(":");
}
function wrapProbe(name) {
  var previous = SetGame.prototype[name];
  SetGame.prototype[name] = function() {
    trace("STRUGGLE_BEFORE,"+_root.probeFrame+","+name+","+probeState(this));
    var result = previous.apply(this,arguments);
    trace("STRUGGLE_AFTER,"+_root.probeFrame+","+name+","+probeState(this));
    return result;
  };
}
MapData.prototype.getMap = function(level) { return [2,2,1,3,1,2,2]; };
wrapProbe("gRun_EnterFrame");
wrapProbe("gJump_EnterFrame");
wrapProbe("gShoot_EnterFrame");
wrapProbe("gRope_EnterFrame");
wrapProbe("gameOver");
_root.probeFrame = 0;
var originalStage = SetGame.prototype.onEnterFrame;
SetGame.prototype.onEnterFrame = function() {
  _root.probeFrame++;
  if (_root.probeFrame==55 || _root.probeFrame==60) { this.onMouseDown(); }
  if (_root.probeFrame==56 || _root.probeFrame==80) { this.onMouseUp(); }
  trace("STRUGGLE_BEFORE,"+_root.probeFrame+",stage,"+probeState(this));
  originalStage.apply(this,arguments);
  trace("STRUGGLE_AFTER,"+_root.probeFrame+",stage,"+probeState(this));
};
var game = new SetGame(this);
game.mouse._use = false;
game.onStart();
trace("STRUGGLE_BOOT");
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pattern", default="2,2,1,3,1,2,2")
    parser.add_argument("--events", default="55:1,56:0,60:1,80:0")
    parser.add_argument("--tools", type=Path, help="Directory containing ffdec.jar and a jre subdirectory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    imports = args.output / "imports"
    pattern = [int(x) for x in args.pattern.split(",")]
    events = {int(k): int(v) for k, v in (e.split(":") for e in args.events.split(",") if e)}
    probe = PROBE.replace("[2,2,1,3,1,2,2]", json.dumps(pattern))
    probe = probe.replace('wrapProbe("gameOver");', 'wrapProbe("gameOver");\nwrapProbe("goFinish");')
    event_code = "\n".join(f"if (_root.probeFrame=={f}) {{ this.onMouse{'Down' if p else 'Up'}(); }}"
                           for f, p in events.items())
    probe = probe.replace('if (_root.probeFrame==55 || _root.probeFrame==60) { this.onMouseDown(); }\n  if (_root.probeFrame==56 || _root.probeFrame==80) { this.onMouseUp(); }', event_code)
    (args.output/"scenario.json").write_text(json.dumps(dict(pattern=pattern, events=events), indent=2), encoding="utf-8")
    for frame, script in ((1, BOOT), (21, probe)):
        dest = imports / f"frame_{frame}" / "DoAction.as"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(script, encoding="utf-8")
    cache = args.tools or Path(os.environ["TEMP"]) / "walk-stork-ffdec"
    java = next(cache.glob("jre/**/bin/java.exe"))
    subprocess.run([str(java), "-jar", str(cache / "ffdec.jar"), "-importScript",
                    str(SOURCE / "gogunbuntu.swf"), str(args.output / "probe.swf"),
                    str(imports)], check=True)


if __name__ == "__main__":
    main()
