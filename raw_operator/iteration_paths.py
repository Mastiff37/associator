"""Compare before/after path breaks on the stored fresh paired draw."""
import argparse
import json
from collections import Counter
from pathlib import Path
from sensor_audit import save


def broken_cars(stage):
    return {t['majority'] for t in stage['paths']['tracklets']
            if t.get('identity_window', 0) > .045
            and t['window_path_error'] > 2.5 * t['window_oracle_error']
            and t['identity_rms'] > 1.5 * t['identity_oracle_rms']}


def compare(out):
    receipt = json.loads((out/'confirmation.json').read_text())
    rows = [r for r in receipt['rows'] if r['n']]
    result = {'positive_scenes': len(rows), 'arms': {}, 'cycles': {}}
    for arm in ('scored', 'control', 'parent_scored', 'parent_control'):
        if arm not in rows[0]:
            continue
        counts = Counter()
        events = []
        for r in rows:
            first, last = map(broken_cars, r[arm])
            counts['repaired_cars'] += len(first-last)
            counts['spoiled_cars'] += len(last-first)
            counts['persistently_broken_cars'] += len(first & last)
            counts['good_both_cars'] += r['n']-len(first | last)
            counts['good_both_scenes'] += int(not (first | last))
            if first or last:
                events.append(dict(seed=r['seed'], first=sorted(first), endpoint=sorted(last)))
        result['arms'][arm] = dict(counts=counts, flagged=events)
    for name in ('cycle', 'parent_cycle'):
        probes = receipt.get(name, [])
        if probes:
            result['cycles'][name] = dict(cases=len(probes),
                persistent_two=sum(p['persistent_period_two'] for p in probes),
                alternating_reports=sum(p['persistent_alternating_reports'] for p in probes),
                last_unchanged=sum(p['period'][-1]==1 for p in probes))
    save(out/'path_transitions.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    print(json.dumps(compare(parser.parse_args().out), indent=2))
