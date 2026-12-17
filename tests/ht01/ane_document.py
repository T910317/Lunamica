"""Check that a real mixed/PEFT serving path can interrupt, save and restore a long ANE prefill.

Uses only two sparse synthetic layers on private loopback. The bytes of the
source document change at the beginning, middle and before the last checkpoint.
The synthetic answer is a PEFT marker and cannot measure language quality.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import tempfile
from chat_prefix import fixture, server, mm
from document_tail import probe

def main(exe):
    assert __debug__
    with tempfile.TemporaryDirectory(prefix='ane-doc-') as path:
        root=Path(path)
        model=root/'model'
        adapter=root/'adapter'
        mm.PATCH_TOKEN=65
        fixture(model,base_token=66)
        cfg=model/'config.json'
        cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()),max_position_embeddings=16384)))
        mm.create_adapter(adapter)
        packs=root/'packs'
        subprocess.run([exe.with_name('mometal'),'build-ane',model,'--out',packs,'--format','f16','--ane-rows','256'],
                       cwd=root,check=True,timeout=120,env=dict(PATH=os.defpath,HOME=path,LUNAMICA_MIXED_ANE="1"))
        for mode in [False,True]:
            home=root/str(mode)
            values,hits=server(exe,model,home,True,probe=probe,edit_window=True,document_tail=mode,mixed_ane=(packs,adapter))
            log=(home/'server.log').read_text(errors='replace')
            print('tail',mode,hits,flush=True)
            assert 'ANE prefill: 4 packs (f16, 256 rows, out)' in log
            assert '[qwen4 mixed ane]' in log and 'native lm_head PEFT enabled' in log and 'f16 KV' in log
            assert not hits['cold'] and hits['repeat']==12309
            if mode:
                assert base==values
                assert hits['follow']==hits['longer']==12160
                assert '[document-tail] prefix=12160 prompt=12310 saved=1' in log
            else:
                base=values
                assert not hits['follow'] and not hits['longer']
        print('PASS synthetic document checkpoint after an ANE triple, first-row adapter and exact replay')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('launcher',type=Path)
    main(ap.parse_args().launcher.resolve(strict=True))
