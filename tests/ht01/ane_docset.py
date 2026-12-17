"""Exercise bounded rotation, exact cut identity and fallback at the context limit."""
import argparse
from pathlib import Path
import http.client
import json
import subprocess
import os
import tempfile
from chat_prefix import fixture,server,render,shared_length,HOST,MODEL,mm

def probe(port,_,count):
    previous=[]
    hits=[]
    values=[]
    for j in range(3*count):
        doc='abcd'[j%count]
        suffix='XYZ'[j//count]
        messages=[dict(role='system',content='tables'),dict(role='user',content='')]
        offset=len(render(messages))
        # Differ at the edge of the prefix (the last retained token).
        first=render(messages).index('user\n')+5
        pivot=12159-first
        content='e'*(12310-offset-1)+suffix
        messages[1]['content']=content[:pivot]+doc+content[pivot+1:]
        raw=render(messages)
        assert len(raw)==12310 and raw[12159]==doc
        body=dict(model=MODEL,messages=messages,max_tokens=4,stream=False,temperature=0,
                  reasoning_effort='none',chat_template_kwargs={'enable_thinking':False})
        conn=http.client.HTTPConnection(HOST,port,timeout=90)
        try:
            conn.request('POST','/v1/chat/completions',json.dumps(body),{'Content-Type':'application/json'})
            response=conn.getresponse()
            out=json.loads(response.read())
            assert response.status==200,(response.status,out)
        finally:
            conn.close()
        u=out['usage']
        m=out['choices'][0]
        n=u['prompt_tokens']
        hit=u['prompt_tokens_details']['cached_tokens']
        limit=max((shared_length(x,raw) for x in previous),default=0)
        assert n==12310 and 0<=hit<=limit and hit<n,(j,hit,limit)
        assert m['message']['content']=='AAAA' and u['completion_tokens']==4
        previous.append(raw)
        hits.append(hit)
        values.append((n,m['message'],m['finish_reason']))
    return values,hits

def main(exe):
    assert __debug__
    with tempfile.TemporaryDirectory(prefix='ane-depth-') as path:
        root=Path(path)
        model=root/'model'
        adapter=root/'adapter'
        mm.PATCH_TOKEN=65
        fixture(model,base_token=66)
        cfg=model/'config.json'
        cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()),max_position_embeddings=65536)))
        mm.create_adapter(adapter)
        packs=root/'packs'
        subprocess.run([exe.with_name('mometal'),'build-ane',model,'--out',packs,'--format','f16','--ane-rows','256'],
                       cwd=root,check=True,timeout=120,env=dict(PATH=os.defpath,HOME=path,LUNAMICA_MIXED_ANE="1"))
        for count,depth,cap in [(3,2,65536),(3,3,65536),(4,4,65536),(3,4,32768),(3,3,16384)]:
            home=root/f'{count}-{depth}-{cap}'
            f=lambda port,ctx: probe(port,ctx,count)
            values,hits=server(exe,model,home,True,probe=f,edit_window=True,document_tail=True,
                               mixed_ane=(packs,adapter),document_pair=True,test_max=cap,document_slots=depth)
            log=(home/'server.log').read_text(errors='replace')
            print('depth test',count,depth,cap,hits,flush=True)
            assert '[qwen4 mixed ane]' in log and 'native lm_head PEFT enabled' in log
            assert hits[:count]==[0]*count
            assert all(h in (0,12160) for h in hits)
            assert log.count('[document-pair] select=')==sum(h==12160 for h in hits)
            if count==3 and depth==2:
                base=values
            if count==3:
                assert values==base
            if cap<3*12310 or depth<count:
                assert hits==[0]*len(hits)
            elif count==3:
                assert hits[count:]==[12160]*(count*2)
                assert '[document-depth] requested=3 retained=2' in log
            if cap==16384:
                assert '[document-pair]' not in log
        print('PASS bounded depth, exact identity, fallback, three-way rotation, four-way probe')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launcher',type=Path)
    main(parser.parse_args().launcher.resolve(strict=True))
