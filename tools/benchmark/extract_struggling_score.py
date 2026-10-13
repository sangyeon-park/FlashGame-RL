"""Export coin templates and collision markers from the already decompiled SWF."""

from runtime.paths import PROJECT_ROOT, resource_path
import ast
import hashlib
import json
import re
from pathlib import Path


def extract():
    root = PROJECT_ROOT
    base = resource_path('measurements/gogunbuntu_analysis/20261004')
    helper = base/"inspect_static.py"
    namespace = {"__file__": str(helper)}
    # Load static XML helpers without the original script's output-writing section.
    exec(helper.read_text(encoding="utf-8").split("packages =")[0], namespace)
    frames, rect = namespace["frames"], namespace["static_rect"]
    xml = namespace["ROOT"]
    exports = {name.text:int(cid.text) for tag in xml.find("tags")
        if tag.get("type") == "ExportAssetsTag"
        for name,cid in zip(tag.find("names"),tag.find("tags"))}
    packages = base/"scripts/__Packages"
    source = (packages/"ItemData.as").read_text(encoding="utf-8")
    templates = [ast.literal_eval(a) for a in re.findall(r"this\.item\.push\((\[.*?\])\);", source)]
    markers = []
    for frame in (0,5,11,17,23):
        body = next(o for o in frames(317)[frame]["objects"].values() if o.get("name")=="body")
        boxes = [namespace["marker"](f,"item_pos")["bounds_pixels"] for f in frames(body["character"])]
        if len(set(map(tuple,boxes))) != 1:
            raise ValueError("Animated item collision marker needs frame tracking")
        matrix = body["matrix"]
        markers.append(dict(rect=boxes[0], translation=[int(matrix.get(k,0))/20 for k in ("translateX","translateY")],
            scale=(float(matrix.get("scaleX",1))**2+float(matrix.get("rotateSkew0",0))**2)**.5))
    coins = []
    for frame in frames(exports["id_item"]):
        coin = next(o for o in frame["objects"].values() if o.get("name")=="coin")
        normal = next(iter(frames(coin["character"])[0]["objects"].values()))
        box = namespace["translate_rect"](rect(normal["character"]), normal["matrix"])
        box = namespace["translate_rect"](box, coin["matrix"])
        coins.append([v/20 for v in box])
    data = dict(artifact_sha256=hashlib.sha256((base/"gogunbuntu.swf").read_bytes()).hexdigest(),
        templates=templates, pose_markers=markers, coin_bounds=coins,
        sources={f:hashlib.sha256((packages/f).read_bytes()).hexdigest()
            for f in ("ItemData.as","CoinItem.as","SetGame.as","AddNum.as","nhn/as2/security/SecurityNumber.as")})
    output = resource_path('RL/assets/struggling_score.json')
    output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(f"Exported {len(templates)} templates: {output}")


if __name__ == "__main__":
    extract()
