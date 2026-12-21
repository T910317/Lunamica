"""Alternate two synthetic documents, then force non-matching edits and page pressure."""
import argparse
from pathlib import Path
import http.client
import json
import subprocess
import os
import tempfile
from chat_prefix import fixture,server,render,shared_length,HOST,MODEL,mm

def probe(port,_):
    previous=[]
    hits=[]
    values=[]
    for j,(doc,suffix) in enumerate([
        ('a','X'),('b','X'),('a','Y'),('b','Y'),('a','Z'),('b','Z'),
        ('b','Z'),('a','Z'),('c','X'),('d','Y'),('c','Z'),('d','Z'),
        ('a','Q'),('b','R'),('a','S'),('b','T')]):
        messages=[dict(role='system',content='tables'),dict(role='user',content='')]
        offset=len(render(messages))
        # Differ at the edge of the prefix (the last retained token).
        first=render(messages).index('user\n')+5
        pivot=12159-first
        content='e'*(12310-offset-1)+suffix
        messages[1]['content']=content[:pivot]+doc+content[pivot+1:] if j<8 else doc*(len(content)-1)+suffix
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
    with tempfile.TemporaryDirectory(prefix='ane-pair-') as path:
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
        for max_seq,enabled in [(65536,False),(65536,True),(16384,True)]:
            home=root/f'{max_seq}-{enabled}'
            values,hits=server(exe,model,home,True,probe=probe,edit_window=True,document_tail=True,
                               mixed_ane=(packs,adapter),document_pair=enabled,test_max=max_seq)
            log=(home/'server.log').read_text(errors='replace')
            print('pair',max_seq,enabled,hits,flush=True)
            for line in log.splitlines():
                if line.startswith(('[snapshot-drop]', '[snapshot-miss]', '[document-depth]', '[document-tail]')):
                    print(line, flush=True)
            assert hits[:2]==[0,0] and hits[6]==12309 and hits[8:10]==[0,0]
            assert '[qwen4 mixed ane]' in log and 'native lm_head PEFT enabled' in log
            if not enabled:
                base=values
                assert hits[:6]==[0]*6 and '[document-pair]' not in log
            else:
                assert values==base
                if max_seq==65536:
                    assert hits[2:6]==[12160]*4 and hits[10:12]==[12160]*2 and hits[-2:]==[12160]*2
                    assert '[document-pair] retain=' in log and '[document-pair] select=' in log
                    assert log.count('[document-pair] select=')==sum(h==12160 for h in hits)
                else:
                    assert '[document-pair]' not in log and hits[2:6]==[0]*4 and hits[10:12]==[0]*2
        print('PASS two documents, last-page mismatch, four-way replacement, exact replay and tight KV cap')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launcher',type=Path)
    main(parser.parse_args().launcher.resolve(strict=True))
