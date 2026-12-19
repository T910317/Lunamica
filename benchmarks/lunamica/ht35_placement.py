"""Offline HT35 candidate selection. Reads local aggregate logs, never launches a model.

One expert per layer, all-or-nothing within a chunk, capacity in rows. Coverage
is a count of token/expert pairs in instrumented chunks, not a time share.
The precision screen is a diagnostic. It cannot certify model quality.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def limits(rows, minimum, budget):
    require((64 <= rows <= 512 and rows % 16 == 0) or rows in (1024, 1536, 2048),
            'unsupported capacity')
    require(1 <= minimum <= rows and 1 <= budget <= 8, 'invalid threshold or layer budget')


def validate_census(data):
    require(bool(data), 'empty census')
    count = 0
    while count < len(data):
        start = count
        while count < len(data) and data[count] and data[count][0] == 0:
            count += 1
        size = count - start
        require(1 <= size <= 3 and start + 40*size <= len(data), 'missing layer or slot')
        for j in range(40*size):
            r = data[start+j]
            require(len(r) == 259 and all(type(x) is int for x in r), 'bad histogram')
            layer, slot = divmod(j, size)
            require(r[0] == layer and r[1] == slot and 1 <= r[2] <= 2048
                    and r[2] == data[start+slot][2], 'misordered or inconsistent slots')
            require(min(r[3:]) >= 0 and max(r[3:]) <= r[2] and sum(r[3:]) == 8*r[2],
                    'invalid top-k histogram')
        count = start + 40*size


def load_rows(lines, kind):
    """Reject truncated batches. One successful request per input file is recommended."""
    out, batch = [], []
    for line in lines:
        if not line.startswith('[ht35] '):
            continue
        fields = line.split()[1:]
        require(fields, 'missing record type')
        if fields[0] == 'ready':
            require(not out and not batch, 'mixed sessions')
            if kind == 'shadow':
                require('mode=shadow' in fields, 'expected a CPU+ANE shadow session')
            continue
        if fields[0] == 'batch_done':
            require(len(fields) == 1 and batch, 'empty or malformed batch')
            if kind == 'counts':
                validate_census(batch)
            else:
                slots = defaultdict(list)
                for r in batch:
                    slots[r['layer']].append((r['slot'], r['tokens']))
                first = next(iter(slots.values()))
                require([s for s,_ in first] == list(range(len(first)))
                        and all(s == first for s in slots.values()), 'missing or duplicate slot')
            out.extend(batch)
            batch = []
            continue
        require(fields[0] == kind, 'unexpected record, retired backend or incompatible mode')
        if kind == 'counts':
            batch.append(list(map(int, fields[1:])))
        else:
            r = {}
            for pair in fields[1:]:
                k, x = pair.split('=')
                require(k not in r, 'duplicate field')
                r[k] = float(x) if any(c in x.lower() for c in '.enai') else int(x)
            batch.append(r)
    require(out and not batch, 'empty input or unterminated batch')
    return out


def histogram(records):
    validate_census(records)
    h = defaultdict(list)
    for layer, _, _, *counts in records:
        for e, n in enumerate(counts):
            h[layer, e].append(n)
    return h


def compare(train, validation, rows=512, minimum=32, budget=8):
    limits(rows, minimum, budget)
    a, b = histogram(train), histogram(validation)
    def eligible(n):
        return minimum <= n <= rows

    def replay(data, selected):
        counts = [n for k in selected for n in data[k]]
        moved = [n for n in counts if eligible(n)]
        total = sum(sum(ns) for ns in data.values())
        height = min(rows, 512)
        blocks = sum((n+height-1)//height for n in moved)
        return dict(buckets=len(counts), offered=sum(counts), moved_buckets=len(moved),
                    overflow_buckets=sum(n > rows for n in counts), rows=sum(moved),
                    gpu_rows=total-sum(moved), blocks=blocks, core_capacity=blocks*height,
                    total_pairs=total, pair_fraction=sum(moved)/total)

    def pick(use_limit):
        scores = {k:sum(n for n in ns if not use_limit or eligible(n)) for k, ns in a.items()}
        chosen, seen = [], set()
        for k in sorted(scores, key=lambda k: (-scores[k], k)):
            if scores[k] and k[0] not in seen:
                chosen.append(k)
                seen.add(k[0])
                if len(chosen) == budget:
                    break
        names = ','.join(f'{l}:{e}' for l,e in chosen)
        return dict(pairs=[list(k) for k in chosen], train=replay(a, chosen),
                    validation=replay(b, chosen),
                    probe=f'shadow/{rows}/{minimum}/{names}' if names else None)
    return dict(capacity=rows, minimum=minimum, budget=budget, hot=pick(False), fitted=pick(True))


def errors(rows, limit=.002, peak_limit=.01):
    require(0 < limit <= 1 and 0 < peak_limit <= 1, 'invalid precision screen')
    by = defaultdict(list)
    seen = {}
    for r in rows:
        require(all(type(r[k]) is int for k in (
            'layer','expert','tokens','slot','count','evaluated','placed','compared','gpu_rows','blocks')),
            'bad shadow counts')
        l, e, m = r['layer'], r['expert'], r['tokens']
        require(0 <= l < 40 and 0 <= e < 256 and 1 <= m <= 2048 and 0 <= r['slot'] < 3
                and seen.setdefault(l, e) == e, 'unexpected expert or slot')
        require(0 <= r['count'] <= m and r['placed'] == 0 and r['gpu_rows'] == m*8
                and r['compared'] == r['evaluated'] and r['compared'] in (0,r['count']),
                'shadow accounting mismatch')
        group = by[l,e]
        if r['compared']:
            require(1 <= r['blocks'] <= 4 and all(math.isfinite(r[k]) and r[k] >= 0 for k in
                    ('sq','ref','weighted','total_norm','peak')) and r['ref'] > 0 and r['total_norm'] > 0,
                    'invalid numerical trace')
            group.append(r)
        else:
            require(not r['blocks'], 'empty shadow has blocks')
    require(by, 'empty trace')
    result = []
    for (l, e), ds in sorted(by.items()):
        def total(key):
            return math.fsum(d[key] for d in ds)
        # Only active chunks have a denominator. Never dilute with inactive chunks.
        raw = math.sqrt(total('sq')/total('ref')) if ds else None
        weighted = math.sqrt(total('weighted')/total('total_norm')) if ds else None
        peak = max((d['peak'] for d in ds), default=None)
        result.append(dict(layer=l, expert=e, compared=sum(d['compared'] for d in ds),
                           active_chunks=len(ds), relative=raw, weighted_relative=weighted,
                           peak=peak, within_screen=bool(ds) and weighted <= limit and peak <= peak_limit))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='action', required=True)
    census = sp.add_parser('census')
    census.add_argument('train', type=Path)
    census.add_argument('validation', type=Path)
    census.add_argument('--capacity', type=int, default=512)
    census.add_argument('--minimum', type=int, default=32)
    census.add_argument('--layers', type=int, default=8)
    shadow = sp.add_parser('shadow')
    shadow.add_argument('log', type=Path)
    shadow.add_argument('--relative', type=float, default=.002)
    shadow.add_argument('--peak', type=float, default=.01)
    opts = p.parse_args()
    try:
        if opts.action == 'census':
            require(not opts.train.samefile(opts.validation), 'use two independent inputs')
            with opts.train.open() as a, opts.validation.open() as b:
                res = compare(load_rows(a, 'counts'), load_rows(b, 'counts'), opts.capacity,
                              opts.minimum, opts.layers)
        else:
            with opts.log.open() as f:
                res = errors(load_rows(f, 'shadow'), opts.relative, opts.peak)
        print(json.dumps(res, allow_nan=False, indent=2))
    except (ValueError, KeyError, OSError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
