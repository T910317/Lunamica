"""Real text branch, synthetic two-layer Apple Silicon model, no external requests."""
from pathlib import Path
import argparse
import http.client
import json
import os
import subprocess
import tempfile
from chat_prefix import server,fixture,render,mm,HOST,MODEL

def probe(port,_):
    vals=[]; hits=[]
    for length,pad,end in [(9728,'a','001'),(9728,'a','002'),(9728,'a','002'),
                            (3456,'b','003'),(9010,'c','004'),(10135,'d','005')]:
        msgs=[{'role':'system','content':'tables'},{'role':'user','content':''}]
        msgs[-1]['content']=pad*(length-len(render(msgs))-len(end))+end
        b=dict(model=MODEL,temperature=0,messages=msgs,max_tokens=4,reasoning_effort='none',
               chat_template_kwargs={'enable_thinking':False},stream=False)
        client=http.client.HTTPConnection(HOST,port,timeout=100)
        try:
            client.request('POST','/v1/chat/completions',json.dumps(b),{'Content-Type':'application/json'})
            res=client.getresponse()
            reply=json.loads(res.read())
            assert res.status==200,reply
        finally:
            client.close()
        u=reply['usage']
        assert u['prompt_tokens']==length and u['completion_tokens']==4
        message=reply['choices'][0]['message']
        assert message['content']=='AAAA'
        vals.append(message)
        hits.append(u['prompt_tokens_details']['cached_tokens'])
    assert hits==[0,9600,9727,0,0,0],hits
    return vals,hits

def main(exe):
    assert __debug__
    with tempfile.TemporaryDirectory(prefix='ane-cont-') as path:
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
        for mode in (0,2,3):
            home=root/str(mode)
            values,hits=server(exe,model,home,True,probe=probe,edit_window=True,
                               document_tail=True,mixed_ane=(packs,adapter),continuation=mode)
            log=(home/'server.log').read_text(errors='replace')
            assert '[qwen4 mixed ane]' in log and 'native lm_head PEFT enabled' in log
            actions=[l for l in log.splitlines() if l.startswith('[ane-continuation]')]
            print('continuation',mode,hits,actions,flush=True)
            if mode:
                assert base==values
                assert actions==[f'[ane-continuation] start=6144 count={n} parts={mode}' for n in (3456,3840)]
                shape='1728+1728' if mode==2 else '1280+1280+896'
                assert f'[qwen4 ane profile] {shape} tok:' in log
            else:
                base=values
                assert not actions
        print('PASS late committed prefill, two and three chunks, no standalone activation, exact replay')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('launcher',type=Path)
    main(ap.parse_args().launcher.resolve(strict=True))
