"""Export a fixed left-court checkpoint into a standalone localhost human match.

Preparation only reads the checkpoint; the generated directory contains no
optimizer state and runs entirely in the browser with the cached original physics.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def prepare(checkpoint, destination):
    import torch
    from models.registry import build_model
    from runtime.model_hash import model_hash
    root = Path(__file__).resolve().parents[2]
    checkpoint, destination = Path(checkpoint).resolve(), Path(destination).resolve()
    c = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = c['config']
    if config['model'] != 'pikachu_left_court' or config.get('layer_norm'):
        raise ValueError('This player supports the fixed left 35-feature ReLU policy without LayerNorm.')
    model = build_model(config).eval()
    model.load_state_dict(c['model_state_dict'])
    digest = model_hash(model)
    if c.get('model_sha256') and digest != c['model_sha256']:
        raise ValueError('Checkpoint model hash does not match its recorded hash')
    destination.mkdir(parents=True, exist_ok=False)
    source = root / 'games/pikachu_volleyball/human_play'
    for name in ('index.html', 'game.mjs', 'policy.mjs', 'sprite_sheet.json', 'sprite_sheet.png'):
        shutil.copy2(source/name, destination/name)
    for name in ('physics.js', 'rand.js'):
        shutil.copy2(root/'games/pikachu_volleyball/assets/upstream'/name, destination/name)
    bundle = dict(iteration=c['iteration'], global_step=c['global_step'],
                  side_timesteps=c.get('side_timesteps'), model_sha256=digest,
                  checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  config=config, inference='greedy argmax, left physical court',
                  weights={k:v.tolist() for k,v in model.state_dict().items() if not k.startswith('value_head')})
    (destination/'model.json').write_text(json.dumps(bundle,separators=(',',':')),encoding='utf-8')
    (destination/'package.json').write_text('{"type":"module"}',encoding='utf-8')
    (destination/'provenance.json').write_text(json.dumps(dict(
        upstream_repository='https://github.com/gorisanson/pikachu-volleyball',
        upstream_commit='6bc096ad9e25137ae27eb536a6eac1d056be7506',
        assets=['physics.js','rand.js','sprite_sheet.json','sprite_sheet.png'],
        model_sha256=digest, checkpoint=str(checkpoint)),indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in bundle.items() if k not in ('weights','config')},indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    prepare(args.checkpoint,args.output)
