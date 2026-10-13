"""Back up the original SWF and move its score readout 240 pixels right."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SWF = ROOT / "emulator" / "bird.swf"
BACKUP = ROOT / "emulator" / "(old)bird.swf"
SHIFT_TWIPS = 3200  # Additional 160 px; Flash uses 20 twips per pixel.


def main():
    if not BACKUP.exists():
        shutil.copy2(SWF, BACKUP)
    cache = Path(__import__("os").environ["TEMP"]) / "walk-stork-ffdec"
    java = next(cache.glob("jre/**/bin/java.exe"))
    ffdec = cache / "ffdec.jar"
    with tempfile.TemporaryDirectory(prefix="stork-score-shift-") as folder:
        xml = Path(folder) / "bird.xml"
        rebuilt = Path(folder) / "bird.swf"
        subprocess.run([str(java), "-jar", str(ffdec), "-swf2xml", str(SWF), str(xml)], check=True)
        text = xml.read_text(encoding="utf-8")

        # character 127 is the _root.metres edit text; 128 is the adjacent "m" label.
        score = re.compile(r'(<item type="DefineEditTextTag"[^>]*characterID="127"[^>]*>\s*'
                           r'<bounds type="RECT" Xmax=")(?P<xmax>-?\d+)(" Xmin=")'
                           r'(?P<xmin>-?\d+)(?P<tail>"[^>]*/>)')
        def move_score(match):
            return (match.group(1) + str(int(match.group("xmax")) + SHIFT_TWIPS) + match.group(3) +
                    str(int(match.group("xmin")) + SHIFT_TWIPS) + match.group("tail"))
        text, count = score.subn(move_score, text, count=1)
        if count != 1:
            raise RuntimeError("Could not locate score field in SWF XML")

        unit = re.compile(r'(<item type="DefineTextTag" characterID="128"[^>]*>.*?'
                          r'<textMatrix type="MATRIX"[^>]*translateX=")(?P<x>-?\d+)(?P<tail>"[^>]*/>)', re.S)
        text, count = unit.subn(lambda m: m.group(1) + str(int(m.group("x")) + SHIFT_TWIPS) + m.group("tail"),
                                text, count=1)
        if count != 1:
            raise RuntimeError("Could not locate score unit label in SWF XML")
        xml.write_text(text, encoding="utf-8")
        subprocess.run([str(java), "-jar", str(ffdec), "-xml2swf", str(xml), str(rebuilt)], check=True)
        shutil.copy2(rebuilt, SWF)
    print(f"Backup: {BACKUP}")
    print(f"Updated: {SWF}")


if __name__ == "__main__":
    main()
