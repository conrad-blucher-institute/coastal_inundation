"""Looks inside saved models without retraining them. Run from the repo root:

    python code/analyze_models.py "experiment LIKE 'cmp_%' AND lead_hrs = 24"

Scores every model on NOAA 2023 inputs and saves one row per model in the model_analysis table of results.sqlite:
- Input ablation: hold one input group at its average, and see how much RMSE and jaggedness change.
- Input magnitude and variance: how big the weights from each group are, and how much signal each group actually sends.
  'jitter' is the size of that signal's 6-minute changes, which is what can pass into jagged predictions.
- Neuron ablation: turn each hidden neuron off, and see how much RMSE changes. Also counts neurons that never fire
  and how much the neurons duplicate each other. These speak to whether dropout or DropConnect has anything to work on.
"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.update(TF_CPP_MIN_LOG_LEVEL='3', MPLBACKEND='Agg')
warnings.filterwarnings('ignore')
REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
COMMIT, DRIVE_OK, DATA_DIR, CONFIG_DIR = 'analysis', False, str(REPO / 'data'), str(REPO / 'configs')
OUT_DIR = os.environ.get('WL_OUT_DIR', str(Path.home() / 'Documents' / 'wl_experiments'))
exec(compile((REPO / 'code' / 'wl_functions.py').read_text(encoding='utf-8'), 'wl_functions.py', 'exec'))

NOAA_VAL = 'NOAA_PortLavaca2023_wl_u_vwind_6min.csv'


def rmse_cm(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)) * 100)


def analyze(run_id, cfg, input_columns):
    model = load_model_from_db(run_id)
    # Same inputs as training, from NOAA 2023 so false readings in the local file can't distort the results
    files = [NOAA_VAL if f.startswith('PortLavaca2023') else f for f in cfg['val_files']]
    arrays = build_arrays(load_split(files), cfg, cfg['val_gap_fill'])
    if arrays['input_columns'] != input_columns:
        raise ValueError(f"{run_id}: rebuilt inputs don't match the saved ones")
    x, y, index = arrays['input_array'], arrays['target_array'] + arrays['target_offset'], arrays['datetime_index']
    offset = arrays['target_offset']

    # The model by hand, so each neuron and input group can be taken apart
    scaled = x
    dense = [layer for layer in model.layers if isinstance(layer, Dense)]
    for layer in model.layers:
        if isinstance(layer, Normalization):
            scaled = np.concatenate([layer(x[i:i + 16384]).numpy() for i in range(0, len(x), 16384)])
    hidden, output = dense[0], dense[-1]
    kernel, bias = hidden.get_weights()
    out_kernel, out_bias = output.get_weights()
    pre = scaled @ kernel + bias
    active = np.maximum(pre, 0) if cfg['activation'] == 'relu' else keras.ops.convert_to_numpy(hidden.activation(pre))
    predicted = (active @ out_kernel).ravel() + out_bias[0] + offset
    base_rmse, base_jag = rmse_cm(y, predicted), jaggedness_cm(index, predicted)

    groups = {}
    gaps = np.diff(index.asi8)
    steady = gaps == gaps.min()
    for group in sorted(set(input_group(c) for c in input_columns)):
        columns = [i for i, c in enumerate(input_columns) if input_group(c) == group]
        held = scaled.copy()
        held[:, columns] = scaled[:, columns].mean(axis=0)
        pre_held = held @ kernel + bias
        active_held = np.maximum(pre_held, 0) if cfg['activation'] == 'relu' else keras.ops.convert_to_numpy(hidden.activation(pre_held))
        q = (active_held @ out_kernel).ravel() + out_bias[0] + offset
        signal = scaled[:, columns] @ kernel[columns]        # what this group sends to each neuron
        groups[group] = dict(inputs=len(columns), mean_abs_weight=float(np.abs(kernel[columns]).mean()), weight_sd=float(kernel[columns].std()),
                             signal_sd=float(signal.std(axis=0).mean()), jitter=float(np.median(np.abs(np.diff(signal, axis=0))[steady])),
                             rmse_cm=rmse_cm(y, q), rmse_change_cm=rmse_cm(y, q) - base_rmse, jagged_cm=jaggedness_cm(index, q))

    # Neurons
    fires = (pre > 0).mean(axis=0)
    contribution = active * out_kernel.ravel()
    neuron_change = []
    for i in range(active.shape[1]):
        neuron_change.append(rmse_cm(y, predicted - contribution[:, i]) - base_rmse)
    live = active.std(axis=0) > 1e-9
    corr = np.abs(np.corrcoef(active[:, live].T)) if live.sum() > 1 else np.ones((1, 1))
    off_diagonal = corr[~np.eye(len(corr), dtype=bool)] if len(corr) > 1 else np.array([1.0])
    variance = contribution.var(axis=0)
    return dict(base_rmse_cm=base_rmse, base_jagged_cm=base_jag, rows=len(y), groups=groups,
                neurons=dict(count=active.shape[1], never_fire=int((fires == 0).sum()), always_fire=int((fires == 1).sum()), mean_fire_share=float(fires.mean()),
                             rmse_change_each_cm=[round(v, 3) for v in neuron_change], under_0_1cm=int(sum(v < .1 for v in neuron_change)),
                             top_neuron_variance_share=float(variance.max() / max(variance.sum(), 1e-12)),
                             mean_abs_correlation=float(off_diagonal.mean()), output_weight_mean_abs=float(np.abs(out_kernel).mean())))


def main():
    where = sys.argv[1] if len(sys.argv) > 1 else "status = 'ok'"
    connection = open_db()
    with connection:
        connection.execute("CREATE TABLE IF NOT EXISTS model_analysis (run_id TEXT PRIMARY KEY, experiment TEXT, lead_hrs REAL, seed REAL, analysis_json TEXT)")
    rows = connection.execute(f"SELECT run_id, experiment, lead_hrs, seed_used, settings_json FROM runs WHERE status = 'ok' AND {where}").fetchall()
    connection.close()
    print(f"{len(rows)} models", flush=True)
    for run_id, experiment, lead, seed, settings_json in rows:
        settings = json.loads(settings_json)
        result = analyze(run_id, fill_saved_cfg(settings['cfg']), settings['input_columns'])
        connection = open_db()
        with connection:
            connection.execute("INSERT OR REPLACE INTO model_analysis VALUES (?, ?, ?, ?, ?)", (run_id, experiment, lead, seed, json.dumps(result)))
        connection.close()
        print(f"{experiment} {lead:.0f}h seed {seed:.0f}: {result['base_rmse_cm']:.2f} cm", flush=True)


if __name__ == '__main__':
    main()
