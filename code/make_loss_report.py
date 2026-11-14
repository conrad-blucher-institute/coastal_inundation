"""Builds the loss curve page for the no-POC, non-normalized setup from results.sqlite. No training. Run from the repo root:

    python code/make_loss_report.py

Writes visuals/loss_curves.html (and an artifact copy if a path is given). The written findings live in code/loss_report_template.html.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DB = Path.home() / 'Documents' / 'wl_experiments' / 'results.sqlite'
WRAPPER = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>'
# At 24 h the runs validated on NOAA 2023 exist with these settings. At other leads, only runs that validated on the local 2023 file do.
SOURCES = {6: 'cmp_base_raw', 12: 'cmp_base_raw', 18: 'cmp_base_raw', 24: 'init_base_wind1', 48: 'cmp_base_raw'}


def main():
    db = sqlite3.connect(DB, timeout=60)
    histories = []
    for lead, experiment in SOURCES.items():
        query = "SELECT seed_used, updates_per_epoch, best_epoch, val_files, history_json FROM runs WHERE experiment = ? AND lead_hrs = ? ORDER BY seed_used"
        for seed, per_epoch, best, val_files, history in db.execute(query, (experiment, lead)):
            history = json.loads(history)
            histories.append(dict(lead=lead, seed=int(seed), per_epoch=per_epoch, best=int(best), noaa='NOAA' in val_files.split(';')[0],
                                  train=[round(float(v), 7) for v in history['loss']], val=[round(float(v), 7) for v in history['val_loss']]))

    # Detour test: 24 h, no early stopping, every epoch logged to 32,000 updates
    detour = []
    query = "SELECT experiment, seed_used, updates_per_epoch, best_epoch, rmse, history_json FROM runs WHERE experiment LIKE 'detour_%' AND status = 'ok' ORDER BY experiment, seed_used"
    for experiment, seed, per_epoch, best, rmse, history in db.execute(query):
        val = np.sqrt(np.array(json.loads(history)['val_loss'])) * 100
        updates = (np.arange(len(val)) + 1) * per_epoch
        first = int(np.argmin(np.where(updates <= 3000, val, np.inf)))
        peak = first + int(np.argmax(np.where(updates[first:] <= 16000, val[first:], -np.inf)))
        detour.append(dict(e=experiment, seed=int(seed), per_epoch=per_epoch, val=[round(float(v), 3) for v in val], kept=round(rmse * 100, 2),
                           dip=round(float(val[first]), 2), dip_at=int(updates[first]), peak=round(float(val[peak]), 2), peak_at=int(updates[peak])))

    rows = []
    query = "SELECT experiment, lead_hrs, updates, rmse, ablation_json FROM update_curve WHERE experiment IN ('upd_base_raw', 'upd_base_norm')"
    for experiment, lead, updates, rmse, ablation in db.execute(query):
        ablation = json.loads(ablation)
        rows.append(dict(e=experiment, lead=int(lead), updates=int(updates), rmse=rmse * 100, **{g: ablation[g]['rmse'] * 100 - rmse * 100 for g in ('wl', 'uwind', 'vwind')}))
    curve = pd.DataFrame(rows).groupby(['e', 'lead', 'updates'], as_index=False).mean().round(3).to_dict('records')

    train = pd.read_csv(REPO / 'data' / 'NOAA_PortLavaca2022_wl_u_vwind_6min.csv')
    scales = {c: round(float(np.nanstd(pd.to_numeric(train[c], errors='coerce'))), 3) for c in ('wl', 'uwind', 'vwind')}
    scales['wl_mean'] = round(float(np.nanmean(pd.to_numeric(train['wl'], errors='coerce'))), 2)

    blob = json.dumps(dict(histories=histories, curve=curve, scales=scales, detour=detour), separators=(',', ':'))
    page = (REPO / 'code' / 'loss_report_template.html').read_text(encoding='utf-8').replace('__DATA__', blob)
    (REPO / 'visuals' / 'loss_curves.html').write_text(WRAPPER + page + '</body></html>', encoding='utf-8')
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(page, encoding='utf-8')
    print(f"{len(histories)} loss histories, scales {scales}, page {len(page) / 1e6:.2f} MB")


if __name__ == '__main__':
    main()
