#!/usr/bin/env python3
"""Build or verify the Mac mini development ledger. No training or network access."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = """exp_id source part task stage run_type purpose status model family seed n_examples
data_fraction epochs batch_size best_epoch device hardware runtime_s energy_kwh low_kwh
high_kwh intensity_g_kwh intensity_source emissions_kg method val_macro_f1 test_macro_f1
cache_used rerun_reason is_training unreported_exploratory scaling source_file notes
fixed_runtime_s original_stage original_run_type original_model examples_processed training_examples
checkpoint_used source_experiment_id reconstructed_from_runtime synthetic start_utc end_utc
tracker_version codecarbon_run_id raw_csv codecarbon_duration_s shorter_than_interval source_sha256""".split()
SOURCES = ('part_a/runs/logs', 'part_b/runs/logs', 'CodeCarbon_Addon/recordings/logs')
FAMILIES = {
    'text': 'Text', 'text_cnn': 'Text', 'image': 'Image', 'fusion_cnn': 'Fusion',
    'fusion': 'Fusion', 'fusion_bilstm': 'Fusion', 'fusion_weighted': 'Weighted fusion',
    'majority': 'Baseline',
}
STAGES = {'development': 'Development', 'final_training': 'Development',
          'evaluation': 'Evaluation', 'artefacts': 'Artefact production'}
HARDWARE = '1 x Apple M4 Mac mini, 10 CPU cores, 24 GB unified memory'
SPECIAL = {
    'a_resnet18_cache_39c7beb46e5d': '8,079 cached vectors reused. Only 4,629 new vectors extracted.',
    'ab_report_e0b4fc879154': 'Combined report after the failed A/B report attempt',
    'code_tests_0711035340': 'Software verification after the failed check',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match(value, expected, label):
    require(math.isclose(float(value), float(expected), rel_tol=1e-9, abs_tol=1e-14),
            f'{label} differs: {value} vs {expected}')


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def verify_log(root, source, record):
    """Compare the machine estimate or the one matching raw tracker interval."""
    r = record
    key = r['experiment_id']
    require(key == source.stem and r['power_directly_measured'] is False, key)
    match(r['emissions_kg'], r['energy_kwh'] * r['carbon_intensity_g_per_kwh'] / 1000, key)
    if r['measurement_method'] == 'engineering_estimate':
        for field, watts in [('energy_kwh', 34.5), ('energy_low_kwh', 4), ('energy_high_kwh', 65)]:
            match(r[field], watts * r['runtime_seconds'] / 3600000, key)
        match(r['carbon_intensity_g_per_kwh'], 130.96, key)
        if r['reconstructed_from_runtime']:
            backup = root / ('part_' + r['part'].lower()) / r['original_log_backup']
            if backup.exists():
                raw = json.loads(backup.read_bytes())
                require(raw['experiment_id'] == key, key)
                match(raw['runtime_seconds'], r['runtime_seconds'], key)
        return ''
    require(r['measurement_method'] == 'codecarbon' and r['codecarbon_version'] == '3.2.3', key)
    raw_file = source.parent.parent / r['raw_csv']
    (raw,) = csv_rows(raw_file)
    require(raw['experiment_id'] == key and raw['run_id'] == r['codecarbon_run_id'], key)
    require(raw['country_iso_code'] == 'GBR' and raw['tracking_mode'] == 'machine', key)
    for name, value in [('energy_consumed', r['energy_kwh']), ('emissions', r['emissions_kg']),
                        ('cpu_power', 42.5), ('ram_power', 6), ('gpu_power', 0), ('pue', 1),
                        ('duration', r['codecarbon_duration_seconds'])]:
        match(raw[name], value, key)
    match(r['carbon_intensity_g_per_kwh'], 237.589, key)
    return raw_file.relative_to(root).as_posix()


def describe(r, training):
    if r.get('operation') == 'verify_validation':
        return 'Verify local checkpoint probabilities and validation score'
    if r.get('operation') == 'prepare_inputs':
        return 'Load cached features and prepare validation inputs'
    if r.get('operation') == 'generate_report':
        return 'Prepare local A/B energy tables and figure'
    if r['experiment_id'].startswith('a_runtime_pilot_'):
        return 'Training-only gradient and timing pilot on 256 pairs'
    if training:
        return 'Synthetic pipeline fit' if r.get('synthetic') else 'Independent local model fit superseded by group release'
    if r.get('model') == 'majority':
        return 'Evaluate local majority rule' if r['stage'] == 'evaluation' else 'Count training labels to set majority rule'
    if r['stage'] == 'evaluation':
        return 'Synthetic pipeline evaluation' if r.get('synthetic') else 'Evaluate local model in original study'
    if r.get('model') == 'resnet18_feature_extraction':
        return 'Build shared image-feature cache'
    return (r.get('model') or 'power_profile_check').replace('_',' ').capitalize()


def normalize(root, path, r, sidecar):
    key = r['experiment_id']
    cc = bool(sidecar)
    model = r.get('model') or 'power_profile_check'
    training = r['stage'] in ('development','final_training') and model in FAMILIES and model != 'majority'
    superseded = training and r['stage'] == 'final_training'
    synthetic = bool(r.get('synthetic'))
    scaling = r['scaling_kind']
    if synthetic or model == 'resnet18_pilot':
        scaling = 'fixed'
    if r.get('operation') == 'prepare_inputs':
        scaling = 'data'
    kind = 'exploratory' if r['run_type'] == 'final' else r['run_type']
    notes = []
    if r['run_type'] == 'final':
        notes.append('Superseded local study. Exclude from group model comparisons.')
    if r.get('reconstructed_from_runtime'):
        notes.append('Estimate reconstructed from the original elapsed time.')
    if synthetic:
        notes.append('Fixed synthetic fixture. Fraction refers to this fixture.')
    if r.get('shorter_than_interval'):
        notes.append('Duration below the 0.25 s tracker interval.')
    if r.get('error_message'):
        notes.append(r['error_message'])
    if key.startswith('a_resnet18_cache_'):
        notes.append(SPECIAL[key])
    if r['task'].startswith('joint'):
        notes.append('Shared local A/B cost booked once under A.')
    if not r.get('device'):
        notes.append('CPU inferred from local configuration.')
    reason = r.get('rerun_reason') or ''
    if not reason and key in SPECIAL and not key.startswith('a_resnet18_cache_'):
        reason = SPECIAL[key]
    if not reason and superseded:
        reason = 'Planned local comparison across seeds 0, 1 and 2'
    fraction = r.get('dataset_fraction')
    if fraction is None and r['part'] == 'A' and r['num_examples'] in (9601,1534,12708):
        fraction = 1.0
        notes.append('Full fraction inferred from official count.')
    family = FAMILIES.get(model, 'Shared')
    original = r.get('source_experiment_id')
    if not original and key.startswith('test_'):
        original = key[5:].rsplit('_',1)[0]
    # Retain the source score of a genuine local test evaluation for audit only.
    # The group analysis chooses released checkpoints independently.
    test_score = r.get('test_macro_f1') if r['stage'] == 'evaluation' and not synthetic else None
    return dict(
        exp_id=key, source='Morgan local', part=r['part'], task=r['task'], stage=STAGES[r['stage']],
        run_type=kind, purpose=describe(r, training), status=r['status'].replace('_','-'),
        model=model, family=family, seed=r.get('seed'), n_examples=r.get('num_examples'),
        data_fraction=fraction, epochs=r.get('epochs_completed'), batch_size=r.get('batch_size'),
        best_epoch=r.get('selected_epoch'), device=r.get('device') or 'cpu', hardware=HARDWARE,
        runtime_s=r['runtime_seconds'], energy_kwh=r['energy_kwh'], low_kwh=r['energy_low_kwh'],
        high_kwh=r['energy_high_kwh'], intensity_g_kwh=r['carbon_intensity_g_per_kwh'],
        intensity_source='CodeCarbon 3.2.3 offline GBR' if cc else 'UK DESNZ 2026 Table 9, 2025 annual generation',
        emissions_kg=r['emissions_kg'], method='CodeCarbon 3.2.3' if cc else 'Engineering estimate',
        val_macro_f1=r.get('validation_macro_f1'), test_macro_f1=test_score,
        cache_used=r.get('cache_used'), rerun_reason=reason, is_training=int(training),
        unreported_exploratory=int(superseded), scaling=scaling, source_file=path.relative_to(root).as_posix(),
        notes=' '.join(notes), fixed_runtime_s=r.get('fixed_runtime_seconds'),
        original_stage=r['stage'], original_run_type=r['run_type'], original_model=r.get('model'),
        examples_processed=r.get('examples_processed', r.get('predictions_checked')),
        training_examples=r.get('training_examples'), checkpoint_used=r.get('checkpoint_used'),
        source_experiment_id=original, reconstructed_from_runtime=int(r['reconstructed_from_runtime']),
        synthetic=int(synthetic), start_utc=r['started_at'], end_utc=r['finished_at'],
        tracker_version=r.get('codecarbon_version', r.get('tracker_version')),
        codecarbon_run_id=r.get('codecarbon_run_id'), raw_csv=sidecar,
        codecarbon_duration_s=r.get('codecarbon_duration_seconds'),
        shorter_than_interval=int(r['shorter_than_interval']) if cc else None,
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify(rows):
    """Verify the shipped CSV independently of the private workstation folders."""
    originals = {r['exp_id']:r for r in rows}
    require(len(originals) == len(rows) == 162, 'Expected 162 distinct source IDs in the frozen snapshot')
    require(Counter(r['run_type'] for r in rows) == {'debug':97,'exploratory':63,'failed':2}, 'Run types')
    previous_end = None
    linked = []
    for r in rows:
        key = r['exp_id']
        start, end = map(datetime.fromisoformat, (r['start_utc'],r['end_utc']))
        require((previous_end is None or start >= previous_end) and end >= start, f'Overlapping time range {key}')
        previous_end = end
        require(r['scaling'] in {'fixed','data','training'}, key)
        require(0 <= float(r['fixed_runtime_s'] or 0) <= float(r['runtime_s']), key)
        match(r['emissions_kg'], float(r['energy_kwh']) * float(r['intensity_g_kwh'])/1000, key)
        if r['method'] == 'Engineering estimate':
            for field, watts in [('energy_kwh',34.5),('low_kwh',4),('high_kwh',65)]:
                match(r[field], float(r['runtime_s']) * watts / 3600000, key)
        if r['source_experiment_id']:
            f = originals[r['source_experiment_id']]
            require(all(f[k]==r[k] for k in ('part','model','seed')), key)
            if r['codecarbon_run_id']:
                match(f['val_macro_f1'], r['val_macro_f1'], key)
                linked.append(f['exp_id'])
    require(len(set(linked)) == len(linked) == 24, 'Validation coverage')
    require(len({r['codecarbon_run_id'] for r in rows if r['codecarbon_run_id']}) == 29, 'Tracker IDs')
    require(sum(int(r['is_training']) for r in rows) == 50, 'Training activity count')
    require(sum(int(r['unreported_exploratory']) for r in rows) == 24, 'Superseded fit count')
    sums = {k: math.fsum(float(r[k] or 0) for r in rows) for k in
            ('energy_kwh','emissions_kg','runtime_s','epochs','reconstructed_from_runtime','shorter_than_interval')}
    for field, expected in [('energy_kwh',0.01307085083982875),('emissions_kg',0.0017391375190923983),
                            ('runtime_s',1356.174756377),('epochs',244),('reconstructed_from_runtime',54),
                            ('shorter_than_interval',13)]:
        match(sums[field], expected, field)
    return sums


def build(root):
    rows = []
    for folder in SOURCES:
        for path in sorted((root/folder).glob('*.json')):
            r = json.loads(path.read_bytes())
            sidecar = verify_log(root, path, r)
            rows.append(normalize(root,path,r,sidecar))
    rows.sort(key=lambda x:x['start_utc'])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--root',type=Path,help='Year3_DeepLearning root with canonical source records')
    mode.add_argument('--check',type=Path,help='Validate an existing local.csv only')
    parser.add_argument('--out',type=Path,default=HERE/'local.csv')
    args = parser.parse_args()
    if args.check:
        sums = verify(csv_rows(args.check))
    else:
        rows = build(args.root.resolve())
        sums = verify(rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        require(verify(csv_rows(args.out)) == sums,'CSV round trip')
    print(json.dumps(sums,indent=2))


if __name__=='__main__':
    main()
