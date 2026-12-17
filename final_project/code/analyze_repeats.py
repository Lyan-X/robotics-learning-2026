"""Verify compact evidence and summarize randomized timing repeats by condition."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'route1_budget_pacing/code'))
from p22_execution_budget import Predictor


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--evidence', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--calibration', type=Path, required=True)
    args = p.parse_args()
    source, out = args.evidence, args.output
    calibration = json.loads(args.calibration.read_text())
    hashes = json.loads((source/'sha256.json').read_text())
    for name, expected in hashes.items():
        if hashlib.sha256((source/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Hash mismatch: ' + name)
    plan = json.loads((source/'plan.json').read_text())
    with (source/'summary.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(plan) == len(rows) == 54
    seen, groups = set(), defaultdict(list)
    for row in rows:
        key = (row['object'], int(row['cap']), int(row['repeat']), row['mode'])
        assert key not in seen
        seen.add(key)
        run = source/row['run_id']
        status = json.loads((run/'status.json').read_text())
        assert status['job'] == dict(object=key[0], cap=key[1], repeat=key[2], mode=key[3])
        assert status['manifest']['completion_evidence_valid']
        assert status['manifest']['stop_reason'] == 'execution_budget_prefix_stop'
        events = [json.loads(s) for s in (run/'events.jsonl').read_text().splitlines()]
        gates = [e for e in events if e['event'] == 'admission']
        done = [e for e in events if e['event'] == 'completion']
        predictor = Predictor(calibration, key[3])
        spent, pending = 0.0, False
        for event in events:
            if event['event'] == 'admission':
                assert not pending
                forecast = predictor.predict(event['nominal_sim_s'])
                for field, value in forecast.items():
                    assert abs(event[field] - value) < 1e-6, (key, field, event[field], value)
                assert abs(event['spent_s'] - spent) < 1e-6
                pending = event['admitted']
            elif event['event'] == 'completion':
                assert pending
                predictor.update(event['actual_nominal_sim_s'], event['measured_sim_s'], event['measured_wall_s'])
                spent += event['measured_wall_s']
                assert abs(spent - event['spent_s']) < 1e-6
                pending = False
        assert not pending
        assert gates and not gates[-1]['admitted']
        assert all(e['admitted'] == (e['forecast_s'] <= e['remaining_s']) for e in gates)
        assert abs(sum(e['measured_wall_s'] for e in done) - float(row['motion_s'])) < 1e-6
        changed = sum(e['admitted'] != (e['point_s'] <= e['remaining_s']) for e in gates)
        assert changed == int(row['changed'])
        assert len(done) == int(row['views'])
        q = json.loads((run/'quality.json').read_text())
        assert q['status'] == 'completed' and len(q['views']) == 8
        assert all(v['held_out_by_pose_threshold'] for v in q['views'])
        for col, field in [('rmse_mm','depth_rmse_mm_mean'), ('iou','mask_iou_mean'),
                           ('coverage','depth_target_coverage_fraction_mean')]:
            assert abs(float(row[col])-q['aggregate'][field]) < 1e-8
        groups[key[0], key[1], key[3]].append(row)
    assert seen == {(j['object'], j['cap'], j['repeat'], j['mode']) for j in plan}
    out.mkdir(parents=True, exist_ok=True)
    metrics = ['motion_s', 'overrun_s', 'views', 'loop_s', 'rmse_mm', 'iou', 'coverage']
    results = []
    for (obj, cap, mode), subset in sorted(groups.items()):
        assert len(subset) == 3
        r = dict(object=obj, cap=cap, mode=mode, n=len(subset),
                 overrun_runs=sum(float(x['overrun_s']) > 1e-8 for x in subset),
                 changed_gates=sum(int(x['changed']) for x in subset),
                 changed_runs=sum(int(x['changed']) > 0 for x in subset),
                 total_gates=sum(int(x['gates']) for x in subset))
        for metric in metrics:
            values = [float(x[metric]) for x in subset]
            r[metric+'_mean'] = statistics.mean(values)
            r[metric+'_sd'] = statistics.stdev(values)
        r['utilization'] = r['motion_s_mean']/cap
        results.append(r)
    with (out/'group_summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader(); w.writerows(results)
    (out/'group_summary.json').write_text(json.dumps(results, indent=2)+'\n')
    print('Verified', len(rows), 'runs and', len(hashes), 'hashes')


if __name__ == '__main__':
    main()

