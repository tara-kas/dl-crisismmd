# Environmental impact data and analysis

The [group experiment log](experiment_log.csv) records 358 distinct activities across Parts A, B and C2. It combines 196 activities from the [team repository](inputs/github/README.md) with 162 [local development activities](inputs/local/README.md). The two input ledgers are already included in the total. Earlier prototypes count towards electricity use but do not contribute to the final model scores.

## Reproduce the results

Run these commands from the repository root with Python 3.9 or later. The first two commands use the standard library. The third needs Matplotlib, listed in the root requirements. No training, network access or raw images are needed.

```sh
python3 environment/inputs/local/build_local.py --check environment/inputs/local/local.csv
python3 environment/rebuild.py
python3 environment/plots.py
```

The rebuild reads the two included CSV inputs and writes the combined log and summary tables. The plot script writes PNG and SVG files. The input READMEs explain how to reconstruct the source ledgers separately. The original Mac mini records are needed only to rebuild the local input from scratch.

## Read the results

| Question | Evidence |
|---|---|
| How much electricity did each stage and model family use? | [Stages](tables/by_stage.csv), [families](tables/by_family.csv), [activity types](tables/by_run_type.csv) |
| How do cost and performance compare? | [Model scores and costs](tables/model_performance.csv), [B4 versus B3](tables/B4_minus_B3.csv) |
| How much did unsuccessful and unreported runs cost? | [Rows included in the coursework indicator](tables/brief_indicator_rows.csv), [training-only variant](tables/waste_rows.csv) |
| How would 10× and 100× more data affect the estimate? | [Scaling scenarios](tables/scenarios.csv) |
| What assumptions and uncertainty apply? | [Summary and sensitivity](tables/summary.json), [team methods](inputs/github/README.md), [local methods](inputs/local/README.md) |

The log uses seconds, kWh, g CO₂e per kWh and kg CO₂e. Model scores are fractions. Estimates use CodeCarbon where available and documented power assumptions for other runs. The energy replays contribute to the footprint but provide no additional independent test scores. In the Part B comparison, the original workstation estimates and CodeCarbon replays have different measurement boundaries.

[Electricity by stage](figures/stage_electricity.png) · [Energy per seed](figures/replay_by_seed.png) · [Projected electricity](figures/scaled_search.png)
