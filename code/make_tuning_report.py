"""Builds the tuning results page and the experiment status table from results.sqlite. No training. Run from the repo root:

    python code/make_tuning_report.py

Writes visuals/tuning_results.html (and an artifact copy if a path is given) and rewrites the batch section of EXPERIMENTS.md.
Rerun it any time: it shows whatever has finished so far.
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DB = Path.home() / 'Documents' / 'wl_experiments' / 'results.sqlite'
BATCHES = REPO / 'configs' / 'batches'
LEAD = 24
SETTINGS = {'poc': "Port O'Connor", 'rain': 'Rain', 'normalize': 'Normalize', 'batch_size': 'Batch size', 'learning_rate': 'Learning rate', 'lr_schedule': 'LR schedule',
            'dropout': 'Dropout', 'dropconnect': 'DropConnect', 'l2': 'L2', 'neurons': 'Neurons', 'layers': 'Layers', 'train_gap_fill': 'Gap fill (h)', 'target': 'Target',
            'step_minutes': 'Time step (min)', 'wind_init_scale': 'Wind start scale', 'wind_average_minutes': 'Wind average (min)', 'train_years': 'Training years', 'lookback_hrs': 'Lookback (h)', 'activation': 'Activation'}
FOLDER_NAMES = {'2026-11-06': 'POC, schedules, L2, hourly, surge, gap fill', '2026-11-07_lead48': 'POC at 48 h', '2026-11-07_init': 'Starting wind weights', '2026-11-07_dropconnect': 'DropConnect',
                '2026-11-07_updates': 'Fixed update counts', '2026-11-07_wind_avg': 'Wind averaging', '2026-11-07_marina': 'Marina baseline', '2026-11-07_size': 'Model size', '2026-11-07_years': 'More years',
                '2026-11-07_kfold': 'K-fold', '2026-11-07_grid': 'Grid search', '2026-11-07_grid_top5': 'Grid top 5, more seeds',
                '2026-11-07_detour': 'Detour test', '2026-11-07_no_station': 'No station, size', '2026-11-07_no_station_kfold': 'No station, k-fold'}


def training_years(files):
    name = files[0] if isinstance(files, list) else str(files).split(';')[0]
    if 'kfold' in name:
        return 4
    if '-20' in name:
        a, b = name.split('_')[-1].replace('.csv', '').split('-')
        return int(b) - int(a) + 1
    return 1


def planned_items(db):
    """Every config in every batch folder, with how many seeds have finished"""
    counts = {(e, int(l)): n for e, l, n in db.execute("SELECT experiment, lead_hrs, COUNT(*) FROM runs WHERE status = 'ok' GROUP BY 1, 2")}
    curve = {(e, int(l)): n for e, l, n in db.execute("SELECT experiment, lead_hrs, COUNT(DISTINCT seed) FROM update_curve WHERE updates = (SELECT MAX(updates) FROM update_curve) GROUP BY 1, 2")}
    items = []
    for folder in sorted(p for p in BATCHES.iterdir() if p.is_dir()):
        for path in sorted(folder.glob('*.csv')):
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
            settings = dict(zip(table['setting'], table['value']))
            for lead in settings['lead_hrs'].split(';'):
                lead = int(lead)
                source = curve if folder.name.endswith('_updates') else counts
                done = source.get((path.stem, lead), 0)
                # The seed count for repeats and for the POC configs comes from the config itself
                want = int(settings['n_models'])
                done = min(done, want)
                items.append(dict(folder=folder.name, group=FOLDER_NAMES.get(folder.name, folder.name), experiment=path.stem, lead=lead, want=want, done=done,
                                  status='done' if done >= want and want >= 3 else 'partial' if done > 0 or (want < 3 and done >= want) else 'todo', settings=settings))
    return items


def predictions(db, run_id):
    t, p = db.execute("SELECT issue_time_ns, predicted_m FROM predictions WHERE run_id = ? AND split = 'val'", (run_id,)).fetchone()
    return pd.Series(np.frombuffer(p, 'float32'), index=pd.to_datetime(np.frombuffer(t, 'int64')))


def scored_runs(db):
    """24 h runs (not k-fold), all scored against NOAA on the on-the-hour rows they share, so different validation files can be compared"""
    runs = pd.read_sql_query(f"SELECT run_id, experiment, seed_used, train_rows, n_inputs, updates_to_best, epochs_trained, train_seconds, jagged_cm, val_files, settings_json FROM runs "
                             f"WHERE status = 'ok' AND lead_hrs = {LEAD} AND experiment NOT LIKE '%fold_val%'", db)
    series = {r: predictions(db, r) for r in runs.run_id}
    shared = None
    for s in series.values():
        hours = s.index[s.index.minute == 0]
        shared = hours if shared is None else shared.intersection(hours)
    wl = {}
    for path in ('NOAA_PortLavaca2023_wl_u_vwind_6min.csv',):
        known = pd.read_csv(REPO / 'data' / path, parse_dates=['DateTime']).set_index('DateTime')['wl']
    target = pd.Series(known.reindex(shared + pd.Timedelta(hours=LEAD)).values, index=shared).dropna()
    rows = []
    for r in runs.itertuples():
        e = target - series[r.run_id].reindex(target.index)
        cfg = json.loads(r.settings_json)['cfg']
        row = dict(experiment=r.experiment, seed=int(r.seed_used), rmse=float(np.sqrt((e ** 2).mean()) * 100), cf=float((e.abs() <= .15).mean() * 100),
                   jag=None if cfg.get('step_minutes', 6) == 60 else float(r.jagged_cm), minutes=float(r.train_seconds) / 60, updates=float(r.updates_to_best), inputs=int(r.n_inputs), val=str(r.val_files).split(';')[0])
        for key in SETTINGS:
            value = training_years(cfg['train_files']) if key == 'train_years' else cfg.get(key, {'dropconnect': 0, 'wind_init_scale': 1, 'wind_average_minutes': 0}.get(key))
            row[key] = value
        rows.append(row)
    return pd.DataFrame(rows), len(target)


def importance(frame):
    """Share of the RMSE variation that lines up with each setting on its own (eta squared)"""
    out = {}
    total = ((frame.rmse - frame.rmse.mean()) ** 2).sum()
    for key in SETTINGS:
        groups = frame.groupby(frame[key].astype(str)).rmse
        if groups.ngroups > 1 and total > 0:
            out[key] = float((groups.size() * (groups.mean() - frame.rmse.mean()) ** 2).sum() / total)
    return out


def update_experiments_md(items, frame):
    means = frame.groupby('experiment').agg(rmse=('rmse', 'mean'), sd=('rmse', 'std'), jag=('jag', 'mean')) if len(frame) else pd.DataFrame()
    icon = {'done': '🟢', 'partial': '🟠', 'todo': '🔴'}
    lines = ['## Batches (generated by `code/make_tuning_report.py`)', '',
             'RMSE here is against NOAA on the on-the-hour rows every 24 h run shares, so runs with different validation files can be compared. Its values differ from other tables that use all rows.', '']
    for folder in dict.fromkeys(i['folder'] for i in items):
        group = [i for i in items if i['folder'] == folder]
        lines += [f"### {group[0]['group']} (`configs/batches/{folder}/`)", '']
        if folder.endswith('_grid'):
            done = sum(i['done'] >= 1 for i in group)
            lines += [f"{done} of {len(group)} settings finished, one seed each. See `visuals/tuning_results.html` for the squares and results.", '']
            continue
        lines += ['| Config | Lead | Status | Seeds | Validation file | RMSE (cm) | Seed spread | Jaggedness (cm) |', '|---|---|---|---|---|---|---|---|']
        for i in group:
            val = i['settings']['val_files'].split(';')[0].replace('_wl_u_vwind_6min', '').replace('_just', '').replace('.csv', '')
            scored = i['lead'] == LEAD and i['experiment'] in means.index
            m = means.loc[i['experiment']] if scored else None
            lines.append(f"| `{i['experiment']}` | {i['lead']} h | {icon[i['status']]} | {i['done']} of {i['want']} | {val} | {m.rmse:.2f} |" + (f" {m.sd:.2f} |" if scored and pd.notna(m.sd) else ' |') + (f" {m.jag:.2f} |" if scored and pd.notna(m.jag) else ' |') if scored else
                         f"| `{i['experiment']}` | {i['lead']} h | {icon[i['status']]} | {i['done']} of {i['want']} | {val} | | | |")
        lines.append('')
    path = REPO / 'EXPERIMENTS.md'
    text = path.read_text(encoding='utf-8')
    marker = '## Batch'
    path.write_text(text[:text.index(marker)] + '\n'.join(lines), encoding='utf-8')


def main():
    db = sqlite3.connect(DB, timeout=120)
    frame, shared = scored_runs(db)
    items = planned_items(db)
    update_experiments_md(items, frame)
    grid = frame[frame.experiment.str.startswith('grid_')]
    data = dict(runs=json.loads(frame.to_json(orient='records')), settings=SETTINGS, importance={'all': importance(frame), 'grid': importance(grid) if len(grid) > 5 else {}},
                items=items, shared=shared, grid_models=len(grid))
    template = (REPO / 'code' / 'tuning_report_template.html').read_text(encoding='utf-8')
    page = template.replace('__DATA__', json.dumps(data, separators=(',', ':')))
    (REPO / 'visuals' / 'tuning_results.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>' + page + '</body></html>', encoding='utf-8')
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(page, encoding='utf-8')
    print(f"{len(frame)} runs on {shared:,} shared rows; {len(items)} planned items; {sum(i['status'] == 'done' for i in items)} done")


if __name__ == '__main__':
    main()
