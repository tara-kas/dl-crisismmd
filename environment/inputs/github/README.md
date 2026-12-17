# Team repository energy ledger

This directory covers the team repository at [30fc19f](https://github.com/tara-kas/dl-crisismmd/tree/30fc19f7ca86197959a60b2a81350545da1a6b89). Its totals are a subtotal of the group footprint. Separate development work recorded outside that repository belongs in the combined ledger.

## Reproduction

Use Python 3.9 or newer with the standard library. From this directory, point the script to the root of a checkout of the stated commit.

```sh
python3 build_github.py /path/to/dl-crisismmd --out check.csv
cmp check.csv github.csv
cmp check.sha256 github.sha256
```

The input fingerprint list covers the relative paths that the script reads. Run the command in a writable working copy. No model, image archive, training, network call or external Python package is needed for the calculation. Key joins, energy conversions, source coverage and the seed counts are checked during the build. Review handling rules before applying them to a newer commit.

## Coverage and units

| Repository scope | Distinct operations | Electricity (Wh) | Operational emissions (g CO₂e) |
|---|---:|---:|---:|
| A | 38 | 7.139 | 1.552 |
| B | 116 | 7.631 | 0.999 |
| C2 | 42 | 3.412 | 0.742 |
| Total | 196 | 18.182 | 3.293 |

The CSV stores seconds, kWh, g CO₂e/kWh, kg CO₂e and fractions on a 0–1 scale. The source files contain 199 log entries. Rows 2–4 of both A logs are identical for two image cache builds and one check. We keep the first copy of each entry and locate the second in `duplicate_copy`. Removing those copies avoids counting 1.410 Wh twice. Distinct executions with the same seed remain in the ledger.

`source_file` and `source_row` locate the record in the original CSV, with headers on row 1. A and C retain local timestamps without an assumed time zone. B records UTC. Where an attempted checkpoint load failed, personal filesystem paths are omitted from the error description. Blank fields mark unavailable or inapplicable information. Run counts refer to operations such as feature extraction, fits and evaluations. Example counts for joint evaluation count one pass per model. An interrupted fit retains the planned training split size. Its progress and cause were unrecorded.

## Stage, purpose and reported performance

- **Development** covers A/B data and cache preparation, debug fits, the nine superseded B training runs published as the earlier comparison, non-selected A fits and the B search outside the released models.
- **Final training** covers 15 selected A fits, 12 selected B fits and 12 distinct CodeCarbon B replays. Nine of the selected B fits came from a search marked exploratory at execution. Their release role is determined by the comparison table. The reused three B2 fits are counted once.
- **Evaluation** includes A/B scoring, validation checks, review of errors, independent verification and the frozen-model data audit. Joint A evaluation includes one deterministic majority baseline with no separate training operation.
- **Artefact production** includes remaining A/B log entries for cache checking, output preparation, plotting, locks and checks of exported interfaces.
- **Part C extension** includes all 42 C2 records, even preparation, debug, failed evaluation and the training interruption. The 33 selected fits cover 21 main and 12 ablation runs. C2 uses A's frozen feature cache.

The `comparison` field links each selected fit to one of the A, B or C models. Each has seeds 0, 1 and 2. A/C results are joined by the directory's final component and B results by training ID. Model name, seed, validation macro-F1, epoch counts and energy are verified before adding test scores. The earlier B comparison also retains its reported scores. Scores on fit records come from the linked evaluations. There is no extra test run for this join. The twelve `Replay/` rows use the released test score after matching checkpoint hashes were reported. They measure energy again and contribute no additional independent performance seeds.

The original stage, run type and status remain separate columns. A/C completed fits are labelled early-stopped when the last epoch equals the best epoch plus the patience of three and training ends before epoch 20. The C2 interruption is in the failed run category with status interrupted. Six other failed attempts involved evaluation or checking an exported interface. Four A and two C training records were superseded by other runs for their model and seed. Exact causes are marked unknown where the team did not log them.

`is_training` includes partial and diagnostic fits. `unreported_exploratory` identifies the 30 B search fits outside the released model comparisons, including search controls. These account for 3.6081 Wh. For a training-only wasted-compute ratio, the one interrupted fit adds 0.00784 Wh to the numerator. Total training in this ledger is 15.7944 Wh. The other six failures used 0.07295 Wh in non-training work. The six superseded A/C fits (1.7781 Wh) were originally registered as final runs and are kept separate for sensitivity analysis. Earlier B comparisons and checkpoint-verified metering replays are documented uses of compute.

## Measurement boundaries

Each operation retains its source's energy estimate. We verify kg CO₂e = kWh × g CO₂e/kWh ÷ 1,000. The factor implied by every A/C row is 217.41 g CO₂e/kWh. Their tracker rounds it to 217.4 for display. This is the offline CodeCarbon annual UK grid mix. B uses the repository's UK DESNZ 2026 location-based electricity factor of 130.96 g CO₂e/kWh, based on 2025 grid data. Both factors are annual averages. Electricity is operational only.

- A/C used CodeCarbon 3.3.3 on 16 GB Apple M1/M5 machines with CPU execution. For 65 runs the source estimates CPU power from load and models RAM, excluding Apple GPU use. For 15 M1 runs the tracker records CPU and GPU power via powermetrics and models RAM. The team corrected integration gaps using reported power over elapsed time. These 15 corrected records total 6.5081 Wh versus 1.5792 Wh in the raw tracker field. This large difference is a material measurement limitation. See `partA/tracking.py`.
- The script matches 77 A/C tracker rows using project name, checks raw energy, then recovers the unrounded durations to avoid zeros on very short operations. Three cache operations have main log rows only. The two corrected cache operations include the original tracker energy in that log. Corrections and the original tracker values represent the same operations.
- B used a Ryzen 9 9950X and one RTX 5080. For 103 historical runs the project integrated sampled GPU board power with a system estimate. Its original low and high columns are preserved. GPU readings every 0.25 s and host CPU utilisation enter the model below. The underlying sample streams are unavailable for independent integration. The general formula in watts is (idle CPU + dynamic CPU × CPU utilisation + RAM + other + GPU multiplier × GPU board power) × PUE ÷ PSU efficiency.
- B also has 13 CodeCarbon 3.3.3 machine-level observations, one warm-up and 12 training/validation replays with cached inputs. Their tracker IDs identify the corresponding raw rows. Both the historical and replay runs consume energy. The source summary tables and the raw tracker tables are alternate views and must never be added to those runs. Derived uncertainty bounds for records without native bounds belong in the group analysis.

| B engineering profile | CPU idle / dynamic (W) | RAM (W) | Other (W) | GPU multiplier | PSU efficiency | PUE |
|---|---:|---:|---:|---:|---:|---:|
| Low | 8 / 100 | 3 | 8 | 0.9 | 0.95 | 1 |
| Central | 20 / 150 | 6 | 18 | 1.0 | 0.90 | 1 |
| High | 35 / 185 | 12 | 30 | 1.1 | 0.85 | 1 |

Source profile and factor links are in `partB/baseline/energy_uk_5080.json`. Very short runs, contrasting hardware and different system boundaries limit cross-machine comparisons. The source ledger cannot account for activity that was never logged.

## Scaling convention

Fixed-size smoke tests, warm-up, tiny diagnostics, failed checks without data, selection locks, simple plotting and review of a fixed number of cases are assigned to `fixed`. Training operates on the full split except for fixed 256-example diagnostics. The `training` tag holds epoch and run budgets constant for a dataset-size scenario. The interrupted attempt is retained as a partial training cost. Remaining row-wise data preparation and scoring are assigned to `data`. These tags approximate dominant costs. Measured setup overhead within larger runs cannot be separated consistently across the machines.
