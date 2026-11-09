"""Print the real SWF header facts (version, stage, frame rate, frame count) of every game."""
import pathlib
import struct
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
FILES = {
    "walk_the_stork (original)": "games/walk_the_stork/assets/original_bird.swf",
    "struggling": "games/struggling/assets/struggling.swf",
    "qwop_flash": "games/qwop_flash/assets/athletics.swf",
    "clop": "games/clop/assets/CLOP.swf",
    "dadnme": "games/dadnme/assets/DadNMe.swf",
    "fancypants": "games/fancypants/assets/FancyPants.swf",
}


def header(path):
    raw = path.read_bytes()
    sig = raw[:3].decode("ascii")
    version = raw[3]
    if sig == "CWS":
        body = zlib.decompress(raw[8:])
    elif sig == "FWS":
        body = raw[8:]
    else:
        return {"signature": sig, "version": version, "note": "LZMA or unknown"}
    nbits = body[0] >> 3
    total = 5 + 4 * nbits
    nbytes = (total + 7) // 8
    value = int.from_bytes(body[: nbytes], "big")
    def field(i):
        shift = nbytes * 8 - 5 - nbits * (i + 1)
        return (value >> shift) & ((1 << nbits) - 1)
    width = (field(1) - field(0)) / 20
    height = (field(3) - field(2)) / 20
    rate_raw = struct.unpack("<H", body[nbytes:nbytes + 2])[0]
    frames = struct.unpack("<H", body[nbytes + 2:nbytes + 4])[0]
    return {
        "signature": sig,
        "version": version,
        "stage": f"{width:g}x{height:g}",
        "fps": rate_raw / 256,
        "root_frames": frames,
        "bytes": len(raw),
    }


for name, rel in FILES.items():
    print(name, header(ROOT / rel))
