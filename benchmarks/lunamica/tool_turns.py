"""HT28. Recompute completed multi-turn timings from anonymous per-request receipts."""
import json
from math import isfinite
from pathlib import Path
from statistics import median


MODES = ("base", "wide", "fifo")


def check(test):
    if not test:
        raise ValueError("incomplete, failed or mismatched HT28 pair")


def positive(t):
    return type(t) in (int, float) and isfinite(t) and t > 0


def measure(row):
    w, mode, h = row['wave'], row['mode'], row['host']
    check(type(w) is int and w in range(6) and mode in MODES)
    check(h['ok'] is True and positive(h['wall']) and h['hit'] == 0)
    check(h['prompt'] == (68842 if w % 2 else 12343))
    order = [6, 7, 8] if w % 2 else [0, 1, 2]
    j = w // 2
    return measure_ordered(row, order[j:] + order[:j], mode != 'base')


def measure_ordered(row, order, extended):
    """Recheck each chain in its original arrival order, including time spent waiting."""
    h = row['host']
    check([c['case'] for c in row['chains']] == order)
    ids = {h['req']}
    previous = 0.
    result = []
    for c in row['chains']:
        steps = c['steps']
        check(c['ok'] is True and c['failed'] is None)
        stages = ['update', 'choose'] if c['case'] == 7 else ['update', 'choose', 'place', 'recall']
        check([s['stage'] for s in steps] == stages)
        first = steps[0]['start']
        check(previous < first < h['wall'])
        previous = first
        end = 0.
        for s in steps:
            check(s['req'] > 0 and s['req'] not in ids)
            ids.add(s['req'])
            check(positive(s['wall']) and positive(s['start']) and s['start'] >= end - .001)
            end = s['start'] + s['wall']
            check(s['limit'] == 192 and 0 < s['prompt'] <= 768)
            large = s['stage'] in ('choose', 'place')
            check((s['prompt'] > 512) == large)
            check(s['extended'] == int(extended and large))
            check(s['guest'] in (0, 1) and s['timed'] in (0, 1) and s['timed'] <= s['guest'])
            check(not s['guest'] or s['serial'] > 0)
            check(not s['through'] or 0 < s['serial'] <= s['through'])
            check(s['wait_us'] >= 0 and s['parked_us'] >= -1)
            check(s['parked_us'] < 0 or s['timed'])
            check(s['wait_us'] + max(0, s['parked_us']) <= (s['wall'] + .001) * 1e6)
        result.append(dict(wall=end-first, early=end < h['wall'], count=len(steps),
                           accepted=sum(s['guest'] for s in steps),
                           extended=sum(s['extended'] for s in steps),
                           parked=sum(s['parked_us'] >= 0 for s in steps),
                           fenced=sum(s['through'] > 0 for s in steps),
                           wait=sum(s['wait_us'] for s in steps)/1e6,
                           park=sum(max(s['parked_us'], 0) for s in steps)/1e6,
                           choose=steps[1]['wait_us']/1e6, first=steps[0]['wall'],
                           cache=sum(s['hit'] > 0 for s in steps)))
    return result


def summarize(rows):
    pairs = {(r['mode'], r['wave']): r for r in rows}
    check(len(rows) == len(pairs) == 18)
    check(set(pairs) == {(m, w) for m in MODES for w in range(6)})
    report = {}
    for mode in MODES:
        report[mode] = {}
        for j in (0, 1):
            group = [pairs[mode, w] for w in range(j, 6, 2)]
            users = [a for r in group for a in measure(r)]
            def mid(k):
                return round(median(a[k] for a in users), 5)
            def total(k):
                return sum(a[k] for a in users)
            full = [a for a in users if a['count'] == 4]
            missing = [a for a in users if a['count'] == 2]
            report[mode][str(group[0]['host']['prompt'])] = dict(
                four_step_early=sum(a['early'] for a in full),
                four_step_median_s=round(median(a['wall'] for a in full), 5),
                two_step_early=sum(a['early'] for a in missing),
                two_step_median_s=round(median(a['wall'] for a in missing), 5) if missing else None,
                correct=len(users), requests=total('count'), early=total('early'),
                host_median_s=median(r['host']['wall'] for r in group),
                median_s=mid('wall'), max_s=round(max(a['wall'] for a in users), 5),
                first_max_s=max(a['first'] for a in users), wait_median_s=mid('wait'),
                choose_wait_median_s=mid('choose'), parked=total('parked'),
                accepted=total('accepted'), extended=total('extended'),
                fenced=total('fenced'), cached_steps=total('cache'))
    return report


if __name__ == '__main__':
    import sys
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())), indent=2, sort_keys=True))
