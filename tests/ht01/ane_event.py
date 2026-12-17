#!/usr/bin/env python3
"""Exercise the synthetic K=4096 output projection and event cancellation on Apple Silicon."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mini_model

def tensors(w, _config):
    # Row 0 is 64.03125 - 64.0, with only two nonzero affine scales.
    # Row 1 is a known 1.0. Remaining weights are zero.
    p = 'model.layers.0.linear_attn.out_proj.'
    w.fill(p+'biases', 1/32, 32, first=0)
    w.fill(p+'biases', -1/32, 32, first=32)
    w.fill(p+'scales', 1/32, 1, first=0)
    w.fill(p+'scales', 1, 1, first=64)
    origin = w.header[p+'weight']['data_offsets'][0]
    for pos in [0,4096]:
        w.writes.append((origin+pos,bytes([1])))

def run(build):
    build = Path(build).resolve()
    repo = Path(__file__).resolve().parents[2]
    frameworks = 'Foundation Metal CoreFoundation CoreGraphics ImageIO CoreML CoreVideo IOSurface'.split()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root/'model'
        mini_model.create_model(model, customize=tensors)
        env = {k: v for k, v in os.environ.items() if not k.startswith(('LUNAMICA_', 'MOMETAL_', 'MM_NIGHT_'))}
        env.update(LUNAMICA_MIXED_ANE='1', HOME=tmp, TMPDIR=tmp)
        probe = root/'ane-event'
        subprocess.run(['clang++', '-std=c++20', '-mmacosx-version-min=15.0', '-fobjc-arc',
                        '-flto=thin','-Wl,-dead_strip','-I',repo/'src/models/qwen4',Path(__file__).with_suffix('.mm'),
                        *[build/f'libmometal_{lib}.a' for lib in ('models','runtime','host','embedded_shaders')],
                        *[a for f in frameworks for a in ('-framework', f)], '-o',probe],check=True)
        subprocess.run([build/'mometal', 'build-ane', model, '--out', root/'pack', '--ane-rows','256',
                        '--format','f16'], check=True,env=env,cwd=root)
        subprocess.run([probe, root/'pack'], cwd=root, env=env, check=True, timeout=90)

if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv)>1 else 'build')
