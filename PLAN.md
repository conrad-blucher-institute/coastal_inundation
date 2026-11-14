# Coastal inundation: open questions and to-dos

Last updated 2026-11-07. Team meeting: around 2026-11-13.

Experiment status lives in [EXPERIMENTS.md](EXPERIMENTS.md).

## Open questions

### Model behavior
- [x] What causes the jaggedness? Wind inputs carry it, and in short runs most of it comes from random starting wind weights: at 24 h without POC, starting them at 1/10 size takes it from 1.46 to 0.32 cm at about the same training length. It falls with updates in every setup. How training cancels it at normal starting size is still untested, and small starts haven't been tried at other leads or with normalization.
- [x] Is normalization a clear yes, a clear no, or "it depends"? At equal updates: clear yes without POC (0.57 to 3.56 cm), small and lead-dependent with POC (+0.86 to −0.27 cm). At 48 h without POC the gain disappears if each setup keeps its best point.
- [x] Is Port O'Connor useful at every lead, or only at shorter ones? Most at 6 and 12 h, small at 18 to 48 h, and larger at high water at every lead.
- [x] Is POC's gain in run 12 real, or did that run just train longer? Real: it holds at equal updates in 100 of 100 seed comparisons without normalization. Against the best no-POC setup it's 1.00, 0.53, 0.14, 0.24 and 0.36 cm at 6 to 48 h. Most of POC's smoothing was training length.
- [ ] Does POC teach general water level behavior (the user's theory)? POC currently adds input columns, not training rows, so testing this needs the transfer and extra-years experiments below.
- [ ] Does rain help during storms, even though it doesn't help overall scores?
- [x] Which features does the model use? With POC, mostly POC, even though the target is Port Lavaca. See "Going live" below.
- [x] Does an LR reducer or cosine annealing help here? Not enough to justify them.
- [x] Do L2 or removing dropout help? Removing dropout hurts. Small L2 helps only the normalized models in the grid, and no-dropout normalized models are much worse.
- [x] Would more layers or neurons help? Not shown: 1×10 ties 1×40 and 1×80, and two layers are worse.
- [x] Do hourly models or surge targets beat 6-min water level? Hourly ties it with far fewer inputs. Surge targets are worse with 20 neurons. Marina's surge setup is the best at 48 h.
- [ ] Does filling 1 h gaps help?
- [ ] What `min_delta` should be used? Current thinking: 0, or about 0.00002, which matches the share of the loss that 0.001 was on the water temperature models.

### Data
- [ ] Should testing also use NOAA data? The local 2024 file has 5.9% missing water level and wind errors, but NOAA has no 2024 wind for September.
- [ ] Should existing configs in `configs/` move to the new `min_delta`? They still use 0.001.
- [ ] Rain timing: does each reading cover the hour ending or the hour starting at its timestamp? Juliet is investigating.
- [ ] Why are Port Lavaca file labels 6 min later than NOAA's, while Port O'Connor's match? Tide files are labeled to match the Port Lavaca files.
- [ ] How far back does usable data go? A two-day June sample found Port Lavaca water level from 2012 and wind from 2014, with no wind in June 2012. Full years still need an audit, and rain hasn't been checked.

### For Dr. Tissot
- [ ] Did their models normalize inputs?
- [ ] Should the standard target be surge or water level?
- [ ] Do forecasts need 6-min steps, or is hourly enough?
- [ ] What should the datum label be? Plots say NAVD88, but Port Lavaca data is STND and the POC file is MLLW.
- [ ] How do we get Cove Harbor data from Hohonu? **The user is asking; leave this alone until they respond.**
- [x] Do Hohonu sensors record wind? No. Cove Harbor and Six Mile Park need wind from nearby stations, which the user's Espiritu Santo Bay work showed can work. A site far from a TCOON station likely needs a local sensor like Hohonu.

### For others
- [ ] Felix Fuentes: what is the loss function? Get the formula, weights or thresholds, and code. The user is emailing.
- [ ] Juliet: can she move to the updated `wl_functions.py` and configs once they're pushed? The new code rejects configs without the new settings, and old code rejects configs that have them, so code and configs must move together.

### Going live
- [ ] POC models depend on POC far more than POC improves them. With 1×10 at 24 h, POC adds about 0.4 cm, but POC stuck for 12 h gives 15.85 cm and 60.6%, while own sensor stuck for 12 h gives 8.19 cm and 93.6%. A 10 cm POC shift moves the forecast 7.9 cm. Tests: `visuals/project_summary.html`.
- [ ] What should a live forecast do when a neighbor goes down? Current code drops rows with missing inputs, so it would issue nothing. Proposed: switch to a no-POC backup once POC is about 3 h stale. Not built.
- [ ] Should a stale or shifted neighbor be detected before it reaches the model?
- [ ] Sensor failure tests at other leads, and on Rockport before relying on it at Cove Harbor.
- [ ] Grid's best model (normalized 1×40, L2 0.0001, lr 0.0003, batch 1024): 7.45 cm against 7.64 for 1×10, but Port Lavaca's own sensor stuck 6 h drops it to 88.6–89.7%, against 94.2% for 1×10. POC stuck 6 h: 93.4–93.7% against 90.0%. It needs a backup for each sensor.
- [ ] **POC-only model (proposed, not queued):** no Port Lavaca water level inputs, to forecast Port Lavaca with no live local data. Also the backup for an own-sensor outage. Present to Dr. Tissot. POC files have no wind, so wind comes from Port Lavaca for now; POC's own NOAA wind would make it fully local-sensor-free.
- [ ] **Later, for Miranda White:** how performance degrades going from perfect prognosis (observed inputs) to live forecast inputs. Not started on purpose.

## To-dos

### Experiments ranked by priority

Times assume 4 models at once and are estimates. Runs at the top inform the ones below.

| Rank | Experiment | Models | Est. time | Status |
|---|---|---|---|---|
| 1 | Ablation, variance and magnitude analysis (`code/analyze_models.py`) | No training | Minutes | Done |
| 2 | POC at 48 h, to complete the comparison | 12 | 25 min | Done |
| 3 | Starting wind weights: 1, 0.1 and 0, with and without POC | 18 | 25 min | Done: start at 1/10 size looks best, needs other leads |
| 4 | DropConnect: 0, 0.05, 0.1 and 0.2, with dropout 0 | 12 | 20 min | Done: doesn't beat dropout |
| 5 | Fixed update counts: 4 setups, 5 leads, 5 seeds, with input ablation | 100 | 3 h | Done: `visuals/fixed_update_findings.html` |
| 6 | Rain during storms only | No training | Minutes | Done: 0.06 cm overall on identical rows, large gain only in 20 rows of one event |
| 7 | Wind averaging, 6-minute and hourly | 18 | 25 min | Done |
| 8 | Marina baseline: 12, 24, 48 h, normalized and not | 18 | 21–32 min per model | Done |
| 9 | Model size: 1×10, 1×40, 1×80, 2×20, 2×40 | 15 | 40 min | Done: 1×10 is enough |
| 10 | More years: 2, 3 and 5 training years | 9 | 1 h | Done: 7.73 to 7.16 cm from 1 to 5 years |
| 11 | K-fold: 5 folds over 2019 to 2023 | 15 | 2 h | Done: 2020 is the hard year, 90.8% |
| 12 | Grid search: 144 settings, one seed, then top 5 with 2 more seeds | 154 | 3.5–4 h | Done |
| 13 | Detour test: raw, normalized, wind scaled to match water level, no wind | 12 | 30 min | Done: wind's scale isn't the cause |
| 14 | No-station follow-up: 1×10 and 1×20 normalized, k-fold | 21 | 1 h 15 min | Done: keep 1×20; 2020 dips below 90% for one seed |
| 15 | Transfer learning proof of concept | About 15 | 1 h | Design to redo with the user |
| Waiting | Felix's loss, Cove Harbor | Not sized | Not sized | Waiting on others |

### In progress
- [x] Batch 2026-11-06, 99 models with 3 seeds each (`configs/batches/2026-11-06/`): finished with no failures
- [x] Queue 2026-11-07, 142 models (ranks 2 to 5 above), `configs/batches/2026-11-07_*`: finished
- [x] POC page redrawn with 48 h; fixed-update findings page built by `code/make_update_report.py`
- [x] Second queue, 229 models (ranks 7 to 12 above): finished
- [x] Third queue, 33 models (ranks 13 and 14 above): finished
- [x] Tuning plots and status squares: `code/make_tuning_report.py` builds `visuals/tuning_results.html`; rerun it as results arrive
- [x] Summary page: `visuals/project_summary.html`; fill in the amber boxes as results arrive

### Built, needs review
- [ ] New required config settings: `batch_size`, `learning_rate`, `lr_schedule`, `lr_factor`, `lr_patience`, `lr_min`, `l2`, `target`, `step_minutes`, `dropconnect`, `wind_init_scale`, `wind_average_minutes`, `wind_inputs`
- [ ] Reporting fix: scores, saved model and best epoch now all come from Keras's `restore_best_weights`
- [ ] `data/NOAA_PortLavaca2023_wl_u_vwind_6min.csv` and `configs/batches/template_noaa_val.csv` for future batches
- [ ] `papers/` folder
- [ ] SQLite results store (`results.sqlite`) and `code/run_configs.py` for parallel runs
- [ ] Commit and push when the user asks; nothing is committed yet

### Next
- [ ] Build reports and tables from `results.sqlite`, then drop per-run CSVs from the notebook flow
- [ ] Summary page: conclusions first, chronology in expandable sections, spots to fill in later, Marina's setup as a reference
- [ ] Tuning plots from `results.sqlite`, once this batch finishes: parallel coordinates, slice, importance, and trade-off
- [ ] Grid view: 10×10 style colored squares (green = 3 seeds done, orange = started, red = not started), click for a config
- [ ] Explain the normalization "gap" and decision rule next to the batch results
- [ ] Explain the reporting bug to the team

### Experiments to run later
- [ ] **More POC years:** add more POC years as inputs alongside more Port Lavaca years.
- [ ] **Transfer learning proof of concept (POC → Port Lavaca), to propose to Dr. Tissot:** design to be redone with the user; they didn't like the last version. Open issue to keep in mind: how to count validation data when asking how many local months a station needs.
- [ ] **Starting wind weights, wider test (not queued):** 1/10 size at the other leads and with normalization, before making it standard.
- [ ] **Validate on NOAA 2023:** rerun the best setups.
- [ ] Felix's loss, once received
- [ ] **Detour, next step (not queued):** subtract water level's mean without rescaling, to test whether its 1.18 m offset causes the detour. Then repeat at 6, 12 and 48 h.
- [ ] Six Mile Park: Juliet's
- [ ] Cove Harbor, once Dr. Tissot responds

## Decisions so far
- 3 seeds for every run from now on, to cover training randomness.
- No default config values. A missing setting is an error that suggests the value to use.
- One SQLite file is the source of truth; shareable HTML is generated from it.
- Future batches validate on NOAA 2023. Batch 2026-11-06 keeps the local 2023 file, so scores across the two aren't directly comparable until rescored.
- Keras's default `restore_best_weights`, with `min_delta` about 0.1% of the loss (0.00001), for future batches.
- Results in surge models are always scored as water level, in the station file's datum.
