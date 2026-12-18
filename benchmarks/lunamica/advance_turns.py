"""Recompute HT29 per-user clocks, actual handoffs and budget exceptions."""
import json
from pathlib import Path
from statistics import median

from tool_turns import measure_ordered, positive


ORDERS = [[6, 7, 8], [7, 8, 6], [8, 6, 7], [6, 8, 7], [8, 7, 6], [7, 6, 8], [0, 1, 2]]
PLAN = [('fifoA', 0), ('earlyA', 0), ('splitA', 0)] + [('splitB', w) for w in range(1, 7)]


def require(ok):
    if not ok:
        raise ValueError('inconsistent or incomplete HT29 trial')


def evaluate(row):
    mode, w, h = row['mode'], row['wave'], row['host']
    require(type(w) is int and (mode, w) in PLAN)
    long = w != 6
    require(h['ok'] is True and positive(h['wall']) and h['hit'] == 0)
    require(h['prompt'] == (68842 if long else 12343))
    people = measure_ordered(row, ORDERS[w], True)
    steps = [s for c in row['chains'] for s in c['steps']]
    require(all(0 <= s['hit'] <= s['prompt'] for s in steps))
    served = sorted((s for s in steps if s['guest']), key=lambda s: s['req'])
    limit = 8 if not long else 10 if mode.startswith('split') else 9
    budget = 5000000 if long else 4500000
    last = attempts = spent = 0
    records = {}
    for n, g in enumerate(row['grants'], 1):
        cut = g['cut']
        require(g['round'] == n and g['handoff'] == 1 and g['resumed'] == cut)
        require(last + 2048 <= cut <= h['prompt'] - 512 and spent < g['pause_us'])
        require(attempts < g['attempts'] <= limit)
        for turn in range(attempts + 1, g['attempts'] + 1):
            records[turn] = (cut, spent)
        last, attempts, spent = cut, g['attempts'], g['pause_us']
    require(0 < attempts == len(served))
    advanced = [t for t, (cut, _) in records.items()
                if (t == 9 and cut < 65536) or t == 10]
    require([a['turn'] for a in row['advanced']] == advanced)
    for a in row['advanced']:
        t = a['turn']
        cut, prior_us = records[t]
        s = served[t - 1]
        require(mode != 'fifoA' and a['cut'] == cut and cut >= 8192)
        require(a['done'] == a['offered'] == 1 and 400000 <= a['us'] <= min(2000000, budget - prior_us))
        require(s['timed'] and 0 < s['serial'] == s['through'] <= a['cutoff'])
    full = [p for p in people if p['count'] == 4]
    return dict(mode=mode, wave=w, order=ORDERS[w], turns=attempts,
                host_s=h['wall'], chains_s=[round(p['wall'], 5) for p in people],
                four_step_max_s=round(max(p['wall'] for p in full), 5),
                first_max_s=max(p['first'] for p in people), early=sum(p['early'] for p in people),
                choose_hits=sum(s['hit'] > 0 for s in steps if s['stage'] == 'choose'),
                cached_tokens=sum(s['hit'] for s in steps), paused_us=spent,
                parked=sum(p['parked'] for p in people), excess_us=max(0, spent - budget),
                ninth=records.get(9, (None,))[0], tenth=records.get(10, (None,))[0])


def report(rows):
    by_key = {(r['mode'], r['wave']): r for r in rows}
    require(len(rows) == len(by_key) == len(PLAN) and set(by_key) == set(PLAN))
    values = [evaluate(by_key[k]) for k in PLAN]
    rotations = values[2:-1]
    return dict(waves=values, split_68k=dict(
        waves=len(rotations), completed_before_host=sum(r['early'] for r in rotations),
        all_three_before_host=sum(r['early'] == 3 for r in rotations),
        max_s=max(max(r['chains_s']) for r in rotations),
        median_s=round(median(t for r in rotations for t in r['chains_s']), 5),
        first_max_s=max(r['first_max_s'] for r in rotations),
        peak_excess_us=max(r['excess_us'] for r in rotations)))


def lifetime(rows):
    """The lifetime comparisons all use split scheduling, including both fresh starts."""
    phases = [('cross', 6), ('cross', 0)]
    for mode in ('same', 'small'):
        phases.extend([(mode + 'A', 0), (mode + 'B', 1), (mode + 'B', 2)])
    phases.append(('expire', 0))
    by_key = {(r['mode'], r['wave']): r for r in rows}
    require(len(rows) == len(by_key) == len(phases) and set(by_key) == set(phases))
    values = []
    for phase, w in phases:
        r = by_key[phase, w]
        if phase == 'expire':
            # The last published serial still bounds this round even when
            # the priority ticket itself was withdrawn before admission.
            d = r['dropped']
            require(d['req'] == d['guest'] == d['timed'] == 0 and d['priority'] == 1)
            require(all(s['serial'] < d['serial'] for c in r['chains'] for s in c['steps']))
            require([a['cutoff'] for a in r['advanced']] == [d['serial']] * 2)
        scheduling = 'splitB' if w else 'splitA'
        v = evaluate(dict(r, mode=scheduling))
        values.append(dict(v, mode=phase))
    return values


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path)
    parser.add_argument('--lifetime', action='store_true')
    args = parser.parse_args()
    score = lifetime if args.lifetime else report
    print(json.dumps(score(json.loads(args.path.read_text())), indent=2, sort_keys=True))
