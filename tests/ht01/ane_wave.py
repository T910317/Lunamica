"""Four concurrent synthetic text requests. Check cache isolation, never throughput."""
from pathlib import Path
import argparse, http.client, json, os, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from chat_prefix import server, fixture, render, mm, HOST, MODEL


def prompt(index, turn, shared=False, tool_field=False, changed=False):
    messages = [dict(role='system', content='tables'), dict(role='user', content='')]
    length = 16456
    content = ('e' if shared else 'abcd'[index]) * (length-len(render(messages))-2)
    if changed and turn == 1 and index == 2:
        content = content[:9000] + 'g' + content[9001:]
    messages[1]['content'] = content + 'XYZ'[turn] + str(index)
    assert len(render(messages)) == length
    q = dict(model=MODEL, messages=messages, max_tokens=4, stream=False, temperature=0,
             reasoning_effort='none', chat_template_kwargs={'enable_thinking':False})
    if tool_field:
        q.update(tools=[])
    return json.dumps(q)


def run_batch(port, shared, tool_field, changed):
    hits = []
    def send(body, i, gate):
        gate.wait()
        time.sleep(.004*i)
        start = time.monotonic()
        client = http.client.HTTPConnection(HOST,port,timeout=120)
        try:
            client.request('POST','/v1/chat/completions',body,{'Content-Type':'application/json'})
            r = client.getresponse()
            reply = json.loads(r.read())
            assert r.status == 200, reply
        finally:
            client.close()
        usage = reply['usage']
        assert usage['prompt_tokens']==16456 and usage['completion_tokens']==4, usage
        assert reply['choices'][0]['message']['content']=='AAAA'
        return start, time.monotonic(), usage['prompt_tokens_details']['cached_tokens']
    with ThreadPoolExecutor(max_workers=4) as pool:
        for turn in range(3):
            gate = Event()
            fut = [pool.submit(send,prompt(i,turn,shared,tool_field,changed),i,gate) for i in range(4)]
            gate.set()
            values = [f.result() for f in fut]
            if not turn:
                assert max(x[0] for x in values) < min(x[1] for x in values), values
            hits.extend(v[2] for v in values)
    return hits


def main(exe):
    assert __debug__
    with tempfile.TemporaryDirectory(prefix='ane-wave-') as tmp:
        path=Path(tmp)
        mm.PATCH_TOKEN=65
        model=path/'model'
        fixture(model,base_token=66)
        cfg=model/'config.json'
        cfg.write_text(json.dumps(dict(json.loads(cfg.read_text()),max_position_embeddings=98304)))
        adapter=path/'adapter'
        mm.create_adapter(adapter)
        packs=path/'packs'
        subprocess.run([exe.with_name('mometal'),'build-ane',model,'--out',packs,'--format','f16','--ane-rows','256'],
                       cwd=path,check=True,timeout=120,env=dict(PATH=os.defpath,HOME=tmp,LUNAMICA_MIXED_ANE='1'))
        for case in ('off','on','tail','shared','optout','edit'):
            home=path/case
            def f(port, _):
                return run_batch(port, case=='shared', case=='optout', case=='edit')
            hits=server(exe,model,home,True,probe=f,edit_window=True,document_tail=True,
                mixed_ane=(packs,adapter),document_pair=True,test_max=98304,document_slots=4,
                document_parents=True,document_wave=case!='off',continuation=3 if case=='tail' else None)
            log=(home/'server.log').read_text(errors='replace')
            nc=log.count('[document-wave]')
            print('wave',case,'admitted',nc,'hits',hits,flush=True)
            if case in ('off','shared','optout'):
                assert nc==0
                continue
            assert nc>=3 and hits[:4]==[0]*4
            if case=='edit':
                assert hits[6]==0 and hits[4]==hits[5]==hits[7]==16320
            else:
                assert hits[4:]==[16320]*8, hits
        print('PASS four-way loopback waves, defaults, common prefix, opt-out and edited data')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('launcher',type=Path)
    main(parser.parse_args().launcher.resolve(strict=True))
