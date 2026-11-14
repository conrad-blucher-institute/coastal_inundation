"""Builds the fixed-update findings page from results.sqlite. No training. Run from the repo root:

    python code/make_update_report.py

Writes visuals/fixed_update_findings.html (and an artifact copy if a path is given). The numbers in charts and tables come from
the database. The written findings live in code/update_report_template.html, so reread them if the fixed-update runs change.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DB = Path.home() / 'Documents' / 'wl_experiments' / 'results.sqlite'
NOAA_VAL = REPO / 'data' / 'NOAA_PortLavaca2023_wl_u_vwind_6min.csv'
WRAPPER = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>'


def observed_jaggedness():
    """Median change between back-to-back 6-minute observed water levels, in cm"""
    table = pd.read_csv(NOAA_VAL)
    times = pd.to_datetime(table.iloc[:, 0])
    level = pd.to_numeric(table['wl'], errors='coerce')
    steady = times.diff() == pd.Timedelta(minutes=6)
    return float(level.diff()[steady].abs().median() * 100)


def main():
    db = sqlite3.connect(DB, timeout=60)
    curve = []
    query = "SELECT experiment, lead_hrs, seed, updates, rmse, rmse_top5, jagged_cm, ablation_json FROM update_curve"
    for experiment, lead, seed, updates, rmse, top, jagged, ablation in db.execute(query):
        curve.append(dict(e=experiment, l=int(lead), s=int(seed), u=int(updates), r=round(rmse * 100, 3), t=round(top * 100, 3), j=round(jagged, 3),
                          a={g: dict(r=round(v['rmse'] * 100 - rmse * 100, 3), j=round(v['jagged_cm'], 3)) for g, v in json.loads(ablation).items()}))

    start = []
    query = "SELECT r.experiment, r.rmse, r.jagged_cm, r.updates_to_best, a.analysis_json FROM runs r JOIN model_analysis a USING (run_id) WHERE r.experiment LIKE 'init_%'"
    rows = pd.DataFrame([dict(e=e, rmse=rmse * 100, jag=jag, upd=upd, **{k: v for k, v in unpack(j).items()}) for e, rmse, jag, upd, j in db.execute(query)])
    for experiment, group in rows.groupby('e'):
        start.append(dict(e=experiment, rmse=group.rmse.mean(), sd=group.rmse.std(), jag=group.jag.mean(), upd=group.upd.mean(), weight=group.weight.mean(),
                          u=group.u.mean(), v=group.v.mean(), never=group.never.mean()))

    blob = json.dumps(dict(curve=curve, start=start, observed=round(observed_jaggedness(), 3)), separators=(',', ':'))
    page = (REPO / 'code' / 'update_report_template.html').read_text(encoding='utf-8').replace('__DATA__', blob)
    (REPO / 'visuals' / 'fixed_update_findings.html').write_text(WRAPPER + page + '</body></html>', encoding='utf-8')
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(page, encoding='utf-8')
    print(f"{len(curve)} checkpoints, observed jaggedness {observed_jaggedness():.2f} cm, page {len(page) / 1e6:.2f} MB")


def unpack(analysis_json):
    analysis = json.loads(analysis_json)
    groups = analysis['groups']
    return dict(weight=np.mean([groups['uwind']['mean_abs_weight'], groups['vwind']['mean_abs_weight']]), u=groups['uwind']['rmse_change_cm'],
                v=groups['vwind']['rmse_change_cm'], never=analysis['neurons']['never_fire'])


if __name__ == '__main__':
    main()
