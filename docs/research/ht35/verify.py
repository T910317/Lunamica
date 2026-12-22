"""Offline cross-check for the bundled synthetic Max results. Python 3.10+."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median
import json
import struct
import math
import hashlib
import re

from workloads import requests, digest

HERE = Path(__file__).resolve().parent


def ensure(test, context):
    if not test:
        raise ValueError(f"HT35 check failed in {context}")


@lru_cache(maxsize=12)
def cases(kind, seed):
    return list(requests(kind, seed))


def one(tag, r):
    expected = cases(r["kind"],r["seed"])
    ensure(len(r["results"]) == len(expected) > 0, tag)
    ensure(r["pressure"] == 1 and 0 <= r["sw"] <= 256 and r["start_s"]>0,tag)
    for item, (name, body, target) in zip(r["results"], expected):
        ensure(name == item["name"] and item["request_sha"] == digest(body), tag)
        n,hit,gen = (item[k] for k in ("n","hit","gen"))
        ensure(0 <= hit < n <= 196608 and 0 < gen <= body["max_tokens"],tag)
        ensure(0 < item["first_s"] <= item["last_s"] <= item["wall_s"] + .000001, tag)
        ensure(re.fullmatch("[0-9a-f]{64}",item["answer_sha"]), tag)
        if target is None:
            # Free text is a length/transport check only.
            ok = gen == body["max_tokens"] and item["end"] == "length"
        else:
            want = ["", [target], "tool_calls"] if isinstance(target,dict) else [target, [], "stop"]
            ok = item["answer_sha"] == digest(want+[n,gen]) and item["end"] == want[2]
        ensure(item["correct"] == ok, tag)
        if r["kind"].startswith(("held","fresh")):
            ensure(hit == 0 and n > 8192, tag)
        if r["kind"] in ("cold","first","bigprose"):
            ensure(hit == 0 and ok, tag)
    if r["kind"] == "cap":
        ensure([(z["n"], z["hit"], z["correct"]) for z in r["results"]] ==
               [(196544,0,True),(196544,190464,True)],tag)
    if r["kind"] == "lanes":
        ensure(len(r["batches"]) == 3 and len(r["results"]) == 12,tag)
        ensure(all(z["correct"] and (z["hit"] > 0) == (i>=4)
                   for i,z in enumerate(r["results"])),tag)
    if "routed" in r:
        x=r["routed"]
        ensure("--ht35" in r["flags"] and r["mode"]=="ane" and r["done"]>0,tag)
        ensure(0<=x["placed"]<=x["evaluated"]<=x["count"]<=x["tokens"],tag)
        ensure(x["placed"]+x["gpu_rows"]==8*x["tokens"],tag)
        ensure(x["placed"]+x["compared"]==x["evaluated"],tag)
        ensure((x["drop64"]+x["drop32"]>0)==(x["placed"]>0),tag)
        ensure(0<=x["nonzero_layers"]<=8 and 0<=x["nonzero_buckets"]<=x["buckets"],tag)
        if r["build"]=="r10":
            ensure(x["written"]==x["placed"],tag)
            ensure(x["marked_blocks"]==(x["blocks"] if x["placed"] else 0),tag)
            if "--ht35-proj-workers" in r["flags"]:
                ensure(x["bound_queue"] and x["completed_projections"]>0,tag)
    if "omitted" in r:
        x=r["omitted"]
        ensure("--ht35-skip-unused" in r["flags"] and "--ht35" not in r["flags"],tag)
        ensure(x["routed_slots"]==8*x["moe_rows"] and x["moe_rows"]>0,tag)
        ensure(x["shared_gpu_rows"]+x["shared_ane_rows"]==x["moe_rows"],tag)


def check_fixed(study):
    data=json.loads((HERE/"fixed.json").read_text())
    sha=hashlib.sha256(b"".join(struct.pack("<i",256+(i*7919)%16001)for i in range(37936+257))).hexdigest()
    summary={}
    script=HERE.parents[2]/"benchmarks/lunamica/ht35_replay.py"
    script_hash=hashlib.sha256(script.read_bytes()).hexdigest()
    ensure(len(data)==8,"fixed replay size")
    for j,arm in enumerate("awuxxuwa",1):
        tag=f"r10fixed-{j}{arm}"
        trial=data[tag]
        ensure(trial["verified"] and trial["kind"]==arm and trial["source"]=="synthetic",tag)
        ensure(trial["manifest"]["revision"]==study["builds"]["r10"]["revision"] and
               trial["manifest"]["script"]==script_hash,tag)
        ensure(trial["model"]==study["model_config"] and trial["peft"]==study["adapter"],tag)
        flags=trial["flags"]
        ensure(("HT35_TAIL" in flags)==("HT35_WIDE" in flags)==(arm!="a"),tag)
        ensure(("HT35_FINAL" in flags)==(arm=="u"),tag)
        q=trial["timing"]
        ensure(q["stream_sha256"]==trial["stream_sha256"]==sha and q["prefix_len"]==37936
               and q["input_count"]==38193 and q["layers"]==40 and q["context"]==196608,tag)
        ensure(q["plan"]==("split/2048/1/14:128" if arm=="x" else "off"),tag)
        d=q["dispatch"]
        ensure(d["projections"]+trial.get("saved",0)==17520,tag)
        ensure(trial.get("saved",0)==(144 if arm=="u" else 0),tag)
        ensure(d["placed"]==trial.get("selection",{}).get("admitted",0)==(10 if arm=="x" else 0),tag)
        parts=[q["first_decode"],*q["later_segments"]]
        ensure([v["steps"] for v in parts]==[1,64,64,64,64],tag)
        ensure([v["first"] for v in parts]==[1,2,66,130,194],tag)
        rate=257000/math.fsum(v["wall_ms"] for v in parts)
        ensure(q["decode"]["steps"]==257 and math.isclose(rate,q["decode"]["steps_s"],rel_tol=1e-8),tag)
        summary.setdefault(arm,[]).append(rate)
    print("fixed inputs, 257 steps/s", {k:round(median(v),3) for k,v in summary.items()})


def verify(study):
    ensure(study["schema"]==1 and study["context"]==196608 and study["kv"]==16,"config")
    for b, ids in study["builds"].items():
        for k,length in (("binary",64),("cli",64),("revision",40)):
            ensure(re.fullmatch(f"[0-9a-f]{{{length}}}",ids[k]),b)
    runs=study["runs"]
    for tag,run in runs.items():
        ensure(run["build"] in study["builds"],tag)
        one(tag,run)
    for build,protocol in study["schedules"].items():
        order=protocol["order"]
        arms={"r2":"abc","r7":"ats","r8":"atw","r10":"awus"}[build]
        size=len(arms)
        ensure(len(order)==len(set(order))==size*(8 if build=="r10" else 6),build)
        counts=Counter()
        by={letter:[] for letter in arms}
        for i in range(0,len(order),size):
            chunk=order[i:i+size]
            ensure({tag[-1] for tag in chunk}==set(arms),build)
            keys=set()
            for j,tag in enumerate(chunk):
                letter=tag[-1]
                counts[letter,j]+=1
                run=runs[tag]
                row=run["results"][0]
                ensure(run["build"]==build and run["mode"]=="ane" and
                       run["kind"]=="cold" and row["gen"]==6,tag)
                keys.add((row["request_sha"],row["answer_sha"],row["n"],run["seed"]))
                if build in ("r7","r8","r10"):
                    flags=run["flags"]
                    ensure(("--ht35-tail" in flags)==(letter!="a"),tag)
                    ensure(("--ht35-wide" in flags)==(letter in "wu" or (build=="r10" and letter=="s")),tag)
                    ensure(("--ht35" in flags)==(letter=="s"),tag)
                    ensure(("--ht35-skip-unused" in flags)==("omitted" in run)==(letter=="u"),tag)
                    if letter=="s":
                        ensure(flags[1]=={"r7":"split/512/32/14:128","r10":"split/256/32/36:106"}[build],tag)
                        ensure("routed" in run,tag)
                if build=="r2" and letter!="a":
                    ensure((run["routed"]["placed"]>0)==(letter=="c"),tag)
                by[letter].append((row["first_s"],row["n"]/row["first_s"],run.get("routed",{}).get("placed",0)))
            ensure(len(keys)==1,build)
        ensure(len(counts)==size*size and set(counts.values())=={2},build)
        for arm,rows in by.items():
            print(build,arm,"median TTFT, prompt/s, moved, zero-route trials",
                  *[round(median(xs),4) for xs in zip(*rows)],sum(x[2]==0 for x in rows))
        for i,arm in enumerate(arms):
            for other in arms[i+1:]:
                dx=[100*(a[0]/b[0]-1) for a,b in zip(by[arm],by[other])]
                print(build,arm,"->",other,"paired rate %",round(median(dx),4),
                      "wins",sum(d>0 for d in dx),"/",len(dx))
    for build, arms, total in (("r5","as",10),("r7","ats",10),("r8","aw",10),("r10","awus",12),("r10x","as",10)):
        if f"{build}a-q0" not in runs:
            continue
        for letter in arms:
            pairs=[(runs[f"{build}a-q{i}"],runs[f"{build}{letter}-q{i}"]) for i in range(total)]
            ensure(all(a["results"][0]["request_sha"]==b["results"][0]["request_sha"] for a,b in pairs),build)
            print(build,letter,"strict",sum(b["results"][0]["correct"] for a,b in pairs),"/",total,
                  "matched",sum(a["results"][0]["answer_sha"]==b["results"][0]["answer_sha"] for a,b in pairs),
                  "nonzero",sum(bool(b.get("routed",{}).get("placed")) for a,b in pairs))
    for key,other in (("r8-a-lanes","r8-w-lanes-b"), ("r8-a-writing","r8-w-writing"),
                      ("r8-a-cap","r8-w-cap"), ("rel-ane-cap","rel-gpu-cap")):
        if key not in runs:continue
        left,right=(runs[k]["results"] for k in (key,other))
        ensure(len(left)==len(right),key)
        for x,y in zip(left,right):
            ensure((x['request_sha'],x['answer_sha'],x['hit'])==(y['request_sha'],y['answer_sha'],y['hit']),key)
    if "r10-eight" in runs:
        x,y=(runs[k] for k in ("r10-eight","r10-empty"))
        ensure(x["routed"]["nonzero_layers"]==8 and x["routed"]["written"]>0,"eight")
        ensure(y["routed"]["written"]==0,"overflow")
        for name in ("request_sha","answer_sha"):
            ensure(x["results"][0][name]==y["results"][0][name],name)
    for build,groups,total in (("r10","wus",12),("r10x","s",10),("r8","w",10)):
        for arm in groups:
            for i in range(total):
                trial = runs[f"{build}{arm}-q{i}"]
                ref = runs[f"{build}a-q{i}"]
                ensure(trial["results"][0]["answer_sha"]==ref["results"][0]["answer_sha"],(build,arm,i))
                if arm == "s":
                    ensure(trial["routed"]["written"]>0,(build,arm,i))
    for ids in (("r10-a-cap","r10-w-cap","r10-u-cap","r10-s-cap","zip-metal-cap"),
                ("zip-ctrl","zip-metal-b","zip-shadow","zip-split"),
                ("zip-ctrl-lanes","zip-metal-lanes"),
                ("zip-metal-coding","r10xa-q0","r10xs-q0"),
                ("zip-metal-tool","r10xa-q9","r10xs-q9")):
        rows=[runs[k]["results"] for k in ids]
        ensure(len(set(map(len,rows)))==1,ids[0])
        for group in zip(*rows):
            ensure(len({(v["request_sha"],v["answer_sha"],v["hit"]) for v in group})==1,ids[0])
    ensure(runs["zip-split"]["routed"]["written"]==runs["zip-shadow"]["routed"]["compared"]==2603,"ZIP")
    ensure(study["builds"]["r10"]["revision"]==study["builds"]["final"]["revision"],"ZIP revision")
    check_fixed(study)
    print("PASS",len(runs),"recorded trials. No model, no live hardware claim.")


if __name__=="__main__":
    verify(json.loads((HERE/"trace.json").read_text()))
