"""Check two snapshots per turn rotating four documents with six ordinary slots."""
import argparse
from pathlib import Path
import http.client
import json
import subprocess
import os
import tempfile
from chat_prefix import fixture,server,render,shared_length,HOST,MODEL,mm

def report_cache_failure(log):
    """Only print bounded numeric cache decisions from this synthetic test."""
    import re
    label = r"\[(?:document-(?:depth|tail|pair|parents)|snapshot-drop|snapshot-miss|night)\]"
    number = (r"(?:slots|bytes|target|old|old_priority|new|priority|requested|retained|prefix|prompt|"
              r"saved|retain|next|budget|original|chosen|select|pos|status|code)=-?[0-9]{1,20}")
    field = rf"(?:{number}|kind=(?:current|prior)|reason=[a-z-]{{1,36}})"
    pattern = re.compile(rf"{label} {field}(?: {field})*")
    output = [r for r in log.splitlines() if len(r) <= 240 and pattern.fullmatch(r)]
    for msg in output[-96:]:
        print(msg, flush=True)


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
    with tempfile.TemporaryDirectory(prefix='ane-parents-') as path:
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
        for count,depth,cap,active in [(4,4,65536,False),(4,4,65536,True),
                                      (3,3,65536,True),(4,4,32768,True)]:
            home=root/f'{count}-{depth}-{cap}-{active}'
            f=lambda port,ctx: probe(port,ctx,count)
            values,hits=server(exe,model,home,True,probe=f,edit_window=True,document_tail=True,
                               mixed_ane=(packs,adapter),document_pair=True,test_max=cap,document_slots=depth,
                               document_parents=active)
            log=(home/'server.log').read_text(errors='replace')
            count_rotated=log.count('[document-parents]')
            print('parent test',count,depth,cap,active,count_rotated,hits,flush=True)
            try:
                assert '[qwen4 mixed ane]' in log and 'native lm_head PEFT enabled' in log
                assert hits[:count]==[0]*count
                assert log.count('[document-pair] select=')==sum(h==12160 for h in hits)
                if not active:
                    base=values
                if count==4:
                    assert values==base
                if not active or cap==32768:
                    assert hits==[0]*len(hits)
                else:
                    assert hits[count:]==[12160]*(count*2)
                assert (count_rotated>0)==(active and cap>=65536 and count==4)
            except AssertionError:
                report_cache_failure(log)
                raise
        print('PASS bounded four-way rotation, two snapshots per turn, capacity and opt-out')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launcher',type=Path)
    main(parser.parse_args().launcher.resolve(strict=True))
