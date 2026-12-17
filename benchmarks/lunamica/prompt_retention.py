"""HT30. Recompute the paired, cold tool experiments and later warm requests."""
from statistics import median

from advance_turns import evaluate


def require(test):
    if not test:
        raise ValueError('invalid or missing prompt retention evidence')


def measure(row):
    """Count a hit only from the next observed request, never from save acceptance."""
    w, arm, phase = row['wave'], row['arm'], row['phase']
    require(arm in ('control', 'fast') and phase in ('cold', 'warm'))
    require(type(w) is int and w in (range(6) if phase == 'cold' else (1, 2)))
    base = evaluate(dict(row, mode='splitB' if w else 'splitA'))
    steps = [t for c in row['chains'] for t in c['steps']]
    choices = sorted((t for t in steps if t['stage'] == 'choose'), key=lambda t: t['req'])
    if phase == 'cold':
        require(choices[0]['hit'] == 0)
    markers = row['saves']
    by_req = {s['req']: s for s in markers}
    expected = {t['req'] for t in steps if t['extended'] and t['timed'] and t['parked_us'] < 0}
    require(len(markers) == len(by_req) and set(by_req) == expected)
    for t in steps:
        if t['req'] not in expected:
            continue
        s = by_req[t['req']]
        require((s['n'], s['cached']) == (t['prompt'], t['hit']))
        flags = (s['stored'], s['plain'], s['clean'], s['skip'])
        require(all(type(x) is int and x in (0, 1) for x in flags))
        require(bool(s['skip']) == (arm == 'fast' and all(flags[:3])))
    extensions = []
    for c in row['chains']:
        if c['case'] == 7:
            continue
        _, choose, place, _ = c['steps']
        require(choose['prompt'] == 568 and place['prompt'] == 655)
        extensions.append(place['hit'])
    return dict(base, mode=arm, phase=phase, later_hits=extensions,
                skip=sum(s['skip'] for s in markers),
                tenth_us=next((a['us'] for a in row['advanced'] if a['turn'] == 10), None))


def paired(rows):
    plan = [(p, w, a) for p, orders in [('cold', range(6)), ('warm', (1, 2))]
            for w in orders for a in ('control', 'fast')]
    by_key = {(r['phase'], r['wave'], r['arm']): r for r in rows}
    require(len(rows) == len(by_key) == len(plan) and set(by_key) == set(plan))
    values = [measure(by_key[k]) for k in plan]
    result = {}
    for phase in ('cold', 'warm'):
        for arm in ('control', 'fast'):
            group = [v for v in values if (v['phase'], v['mode']) == (phase, arm)]
            slow = [max(v['chains_s']) for v in group]
            result[phase + '_' + arm] = dict(
                waves=len(group), early=sum(v['early'] for v in group),
                all_early=sum(v['early'] == 3 for v in group),
                worst_s=max(slow), median_slowest_s=round(median(slow), 5),
                first_max_s=max(v['first_max_s'] for v in group),
                parked=sum(v['parked'] for v in group),
                over_budget=sum(v['excess_us'] > 0 for v in group),
                max_pause_us=max(v['paused_us'] for v in group),
                skip=sum(v['skip'] for v in group),
                hits_568=sum(v['later_hits'].count(568) for v in group),
                host_median_s=round(median(v['host_s'] for v in group), 5))
    return dict(summary=result, waves=values)


if __name__ == '__main__':
    import json
    import sys
    from pathlib import Path
    print(json.dumps(paired(json.loads(Path(sys.argv[1]).read_text())), indent=2, sort_keys=True))
