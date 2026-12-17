# Local development on the Mac mini

The group ledger includes Morgan’s separate prototypes because they consumed electricity during coursework development. Their scores are excluded from the released model comparisons. The local cut-off is 9 December 2026 at 10:02 UTC.

## Coverage

| Source directory | Activities | Runtime (s) | Energy (kWh) | Emissions (kg CO₂e) |
|---|---:|---:|---:|---:|
| `part_a/runs/logs` | 38 | 572.86 | 0.00548991 | 0.00071896 |
| `part_b/runs/logs` | 95 | 764.26 | 0.00732418 | 0.00095917 |
| `CodeCarbon_Addon/recordings/logs` | 29 | 19.05 | 0.00025677 | 0.00006101 |
| All local activities | 162 | 1,356.17 | 0.01307085 | 0.00173914 |

Values are rounded only for display. All entries belong to one 24 GB Mac mini with a 10-core Apple M4. Joint A/B report generation and packaging are booked once under A. The 162 intervals have distinct identifiers and do not overlap. No IDs or nonempty tracker run IDs match the team repository snapshot at `30fc19f`.

### How to reproduce the local totals

Run the following from this directory with Python 3.9 or later. No external packages, raw images or model inference are needed.

```sh
python3 build_local.py --check local.csv
```

This checks the supplied row-level ledger, the timestamp order, method-specific calculations, links to source experiments, record counts and frozen control totals. For a source-level rebuild on the original project workstation, use the three directories above and the companion `CodeCarbon_Addon/recordings/raw` directory.

```sh
python3 build_local.py --root /path/to/Year3_DeepLearning --out reconstructed.csv
cmp local.csv reconstructed.csv
```

The rebuild scans top-level JSON files only. It checks 29 individual CodeCarbon CSV files against the matching JSON activity and validates their energy, emissions, run identifier, duration and hardware assumptions. The accompanying `local.csv` contains relative source paths and SHA-256 hashes of the canonical JSON files. Each tracker CSV describes the same interval as its linked JSON file.

Earlier reports, packaged copies and reconstruction backups are excluded from the sum. All 133 canonical 1 December log files matched their packaged counterparts byte for byte. An older 131-entry report predates completion of the final combined report and packaging. Use the activity ledger for totals.

## Estimation and uncertainty

- On 1 December we used elapsed seconds times assumed whole-computer watts divided by 3,600,000. An arithmetic midpoint of 34.5 W gives 0.01281408 kWh for 133 activities. The 4 W idle and 65 W maximum values in [Apple's Mac mini power specifications](https://support.apple.com/en-us/103253) cover a 16 GB reference system. The corresponding 0.00148569 to 0.02414248 kWh is a power sensitivity range. This reference cannot establish actual wall draw on the 24 GB machine. The whole-computer model already includes memory and system overhead. The assumed PUE is 1. The 54 rows marked `reconstructed_from_runtime=1` use archived elapsed times.
- The historical intensity of 130.96 g CO₂e/kWh comes from the [UK 2026 conversion factors](https://www.gov.uk/government/publications/greenhouse-gas-reporting-conversion-factors-2026), methodology table 9, reporting annual generation for 2025. Upstream fuel emissions and transmission losses are outside that basis.
- On 9 December CodeCarbon 3.2.3 operated offline in machine mode, with GBR, PUE 1 and a 0.25 s sampling interval. Its country factor was 237.589 g CO₂e/kWh. The CPU was unrecognised. The raw logs show constant estimates of 42.5 W CPU, 6 W RAM and 0 W GPU. Thirteen activities ended within a single interval. Use the tracker energy directly. Application runtime and tracker duration were recorded independently. Blank energy bounds denote unavailable uncertainty estimates. Neither method metered wall electricity.
- CodeCarbon covered two audits, two input preparations, 24 checks of stored validation predictions and one energy report. The checks reproduced validation scores for all 24 original checkpoints over 30,852 model–example predictions. They added evaluation cost without adding training runs or test inferences.
- The local records omit some initial debugging and setup, the final refresh and packaging of the CodeCarbon supplement, and later untracked work. The boundary excludes original dataset downloads, ordinary writing, displays, room services, hardware manufacturing and external AI services. The figures estimate recorded operational impact only.

## Group classifications

The original study labelled 61 activities final. The group subsequently chose other implementations for its released comparisons. We reclassify these 61 local activities as exploratory, yielding 97 debug, 63 exploratory and two failed activities. Original labels are retained. Local fits count toward development. Evaluation and artefact activities keep their own stages. Historical test scores remain only on the old study’s actual test-evaluation rows for audit. A blank field means unavailable or inapplicable. Fractions refer to the relevant split, or to the synthetic fixture on flagged rows.

Of 50 training activities, 24 were full prototype fits, 24 were synthetic fits and two were timing and gradient pilots. The 24 full fits used 0.00951827 kWh and are tagged as unreported exploratory training because they were superseded. This classification measures work outside the group’s released model comparison. It does not establish that exploratory work had no value. The original study’s majority rule only counted labels, so its electricity remains in development outside the training denominator. Both failures occurred outside training, one during software verification and the other when generating the joint report. All 24 full fits stopped early after 196 epochs in total. Synthetic fits added 48 epochs.

Feature extraction belongs to the shared family. Part B computed 8,079 vectors. Part A reused these and computed 4,629 additional vectors. For the dataset scenarios, fixed-size synthetic runs, timing pilots and simple reports stay fixed. Full fits scale with training volume at constant epochs and run count. Data checks, validation preparation, full feature extraction and prediction scale with examples. The optional `fixed_runtime_s` field preserves any startup split recorded by the source.
