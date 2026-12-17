"""Retrospective risk-weight sweep on fixed historical motion traces."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'route1_budget_pacing/code'))
from execution_budget_replay import load_traces
from p22_execution_budget import Predictor, calibrate

WEIGHTS = (0, .25, .5, 1, 1.5, 2)


def replay(rows, forecasts, cap):
    spent, count = 0., 0
    for row, forecast in zip(rows, forecasts):
        if forecast > cap - spent:
            break
        spent += row['wall']
        count += 1
    return count, spent, max(0., spent-cap)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for row in load_traces(args.project_root / 'experiments/evidence/raw/execution_budget/motion_traces.csv'):
        groups[row['run_id']].append(row)
    for group in groups.values():
        group.sort(key=lambda r: r['step'])
    records = []
    for run, group in groups.items():
        cal = calibrate([r for key, values in groups.items() if key != run for r in values])
        pair = [sum(r['wall'] for r in g) for g in groups.values() if g[0]['object'] == group[0]['object']]
        forecasts = {}
        for weight in WEIGHTS:
            predictor = Predictor(dict(cal, **{'lambda': weight}), 'risk_aware')
            seq = []
            for row in group:
                seq.append(predictor.predict(row['nominal'])['forecast_s'])
                predictor.update(row['nominal'], row['sim'], row['wall'])
            forecasts[weight] = seq
        for percent in range(30, 71):
            cap = min(pair) * percent / 100
            baseline = replay(group, forecasts[0], cap)
            for weight in WEIGHTS:
                count, spent, excess = replay(group, forecasts[weight], cap)
                records.append(dict(run=run, percent=percent, weight=weight, cap=cap,
                                    views=count, utilization=spent/cap, overrun=excess,
                                    changed=count != baseline[0]))
    with (args.output / 'cases.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = []
    for weight in WEIGHTS:
        subset = [r for r in records if r['weight'] == weight]
        summary.append(dict(weight=weight, cases=len(subset), overruns=sum(r['overrun'] > 1e-9 for r in subset),
                            utilization=statistics.mean(r['utilization'] for r in subset),
                            views=statistics.mean(r['views'] for r in subset),
                            changed=sum(r['changed'] for r in subset)))
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf8')
    print(json.dumps(summary, indent=2))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Matplotlib unavailable, CSV and JSON saved')
        return
    fig, axes = plt.subplots(2, 2, figsize=(8, 5), constrained_layout=True)
    for ax, values, label in zip(axes.flat,
        ([r['overruns']/r['cases'] for r in summary], [r['utilization'] for r in summary],
         [r['views'] for r in summary], [r['changed']/r['cases'] for r in summary]),
        ('Overrun fraction', 'Budget utilization', 'Mean views', 'Changed stop fraction')):
        ax.plot(WEIGHTS, values, 'o-')
        ax.set(xlabel='Risk weight', ylabel=label)
        ax.grid(alpha=.25)
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(args.output / ('risk_sweep.'+ext), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()

