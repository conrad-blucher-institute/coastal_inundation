"""Trains every model in a folder of config files, several at a time, without the notebook.

    python code/run_configs.py configs/batches/2026-11-06 --workers 4

Results go in results.sqlite in the output folder (default: Documents/wl_experiments), and nothing else is written.
Running it again skips models that already finished with the same config file, so an interrupted batch can be resumed.

With --update-budgets 1000,2000,4000 the models train to the largest count with no validation, early stopping or weight
selection, and are scored at each count (the update_curve table). Use this to compare setups after equal training.
"""
import argparse
import ctypes
import os
import subprocess
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
THREADS_PER_WORKER = 3


def setup_environment():
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['TF_NUM_INTRAOP_THREADS'] = str(THREADS_PER_WORKER)
    os.environ['TF_NUM_INTEROP_THREADS'] = '1'


def start_worker(out_dir, config_dir):
    """Loads wl_functions.py into this process, the same way the notebook does"""
    setup_environment()
    warnings.filterwarnings('ignore')
    os.chdir(REPO)
    code = (REPO / 'code' / 'wl_functions.py').read_text(encoding='utf-8')
    names = globals()
    names.update(COMMIT=get_commit(), DRIVE_OK=False, DATA_DIR=str(REPO / 'data'), CONFIG_DIR=str(config_dir), OUT_DIR=str(out_dir))
    exec(compile(code, 'wl_functions.py', 'exec'), names)
    names['WRITE_RUN_FILES'] = False
    names['_experiments'] = names['load_configs'](config_dir)[0]
    names['_arrays'] = (None, None)
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # keep the computer awake


def get_commit():
    try:
        return subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', '--short', 'HEAD'], text=True).strip() + '-dirty'
    except Exception:
        return 'unknown'


def train_job(job):
    """Trains one model. job = (experiment name, lead time, model number, session id, update budgets or None)"""
    name, lead, model_num, session_id, budgets = job
    names = globals()
    experiment = names['_experiments'][name]
    cfg = next(c for c in experiment['leads'] if c['lead_hrs'] == lead)
    # The arrays are big, so a worker keeps only the latest set
    key, arrays = names['_arrays']
    if key != (name, lead):
        build, split = names['build_arrays'], names['load_split']
        arrays = (build(split(cfg['train_files']), cfg, cfg['train_gap_fill']),
                  build(split(cfg['val_files']), cfg, cfg['val_gap_fill']),
                  build(split(cfg['test_files']), cfg, cfg['test_gap_fill']))
        names['_arrays'] = ((name, lead), arrays)
    if budgets:
        return names['train_update_curve'](experiment, cfg, model_num, arrays[0], arrays[1], session_id, budgets)
    files = cfg['train_files'] + cfg['val_files'] + cfg['test_files']
    fingerprints = {f: names['file_fingerprint'](Path(names['DATA_DIR']) / f) for f in files}
    session_dir = Path(names['OUT_DIR']) / 'sessions' / session_id
    row = names['train_one_model'](experiment, cfg, model_num, *arrays, session_id, session_dir, fingerprints)
    return f"{row['run_name']}: {row['status']}" + (f", {row['rmse'] * 100:.2f} cm, {row['train_seconds'] / 60:.1f} min" if row['status'] == 'ok' else '')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config_dir')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', default=str(Path.home() / 'Documents' / 'wl_experiments'))
    parser.add_argument('--session', default='batch')
    parser.add_argument('--update-budgets', default='')
    options = parser.parse_args()
    config_dir = Path(options.config_dir).resolve()
    os.makedirs(options.out, exist_ok=True)
    budgets = sorted(int(b) for b in options.update_budgets.split(',') if b) or None

    start_worker(options.out, config_dir)
    names = globals()
    good, bad = names['load_configs'](config_dir)
    if bad:
        for file_name, problem in bad.items():
            print(f"BAD CONFIG {file_name}: {problem}")
        sys.exit(1)
    if not good:
        sys.exit(f"No config files in {config_dir}")
    for experiment in good.values():
        names['check_experiment_data'](experiment)

    connection = names['open_db']()
    if budgets:  # a model counts as done once its largest update count is saved
        done = set((e, f, int(l), int(s)) for e, f, l, s in connection.execute("SELECT experiment, config_fingerprint, lead_hrs, seed FROM update_curve WHERE updates = ?", (budgets[-1],)))
    else:
        done = set((e, f, int(l), int(m)) for e, f, l, m in connection.execute("SELECT experiment, config_fingerprint, lead_hrs, model_num FROM runs WHERE status = 'ok'"))
    connection.close()
    jobs = []
    for name, experiment in good.items():
        for cfg in experiment['leads']:
            for model_num in range(1, cfg['n_models'] + 1):
                key = cfg['seed'] + model_num - 1 if budgets else model_num
                if (name, experiment['fingerprint'], cfg['lead_hrs'], key) not in done:
                    jobs.append((name, cfg['lead_hrs'], model_num, options.session, budgets))
    print(f"{len(jobs)} models to train, {options.workers} at a time. Results: {names['results_db_path']()}", flush=True)

    with Pool(options.workers, initializer=start_worker, initargs=(options.out, config_dir)) as pool:
        for count, message in enumerate(pool.imap_unordered(train_job, jobs, chunksize=1), 1):
            print(f"[{count}/{len(jobs)}] {message}", flush=True)
    print("DONE", flush=True)


if __name__ == '__main__':
    main()
