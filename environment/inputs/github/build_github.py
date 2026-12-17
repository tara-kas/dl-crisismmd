"""Reconcile the frozen CrisisMMD team export at 30fc19f. Python 3.9+, standard library."""
from pathlib import Path
from collections import Counter, defaultdict
from math import isclose
import argparse
import csv
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
COMMIT = '30fc19f7ca86197959a60b2a81350545da1a6b89'
FIELDS = ('exp_id source part task stage run_type purpose status model family seed n_examples '
          'data_fraction epochs batch_size best_epoch device hardware runtime_s energy_kwh '
          'low_kwh high_kwh intensity_g_kwh intensity_source emissions_kg method val_macro_f1 '
          'test_macro_f1 cache_used rerun_reason is_training unreported_exploratory scaling '
          'source_file notes comparison start_time source_phase source_stage source_type '
          'source_status source_intensity_g_kwh source_row duplicate_copy tracker_id raw_kwh '
          'tracker_file result_file release_role test_accuracy trainable_parameters').split()
LOGS = ['partA/experiments/Artemis/experiment_log.csv', 'partA/experiments/tara/experiment_log.csv',
        'partB/experiments/experiment_log.csv', 'partC/experiments/experiment_log.csv']
RAW = ['partA/experiments/Artemis/codecarbon_raw.csv',
       'partA/experiments/Artemis/codecarbon_raw_testrun1.csv',
       'partA/experiments/tara/codecarbon_raw.csv',
       'partC/experiments/codecarbon_raw.csv',
       'partB/experiments/energy/codecarbon_raw.csv',
       'partB/experiments/energy/codecarbon_warmup.csv']
AC_RESULTS = ['partA/experiments/comparison/results_per_run.csv',
              'partC/experiments/comparison/results_per_run.csv',
              'partC/experiments/comparison_ablation/results_per_run.csv']
B_RESULTS = 'partB/experiments/comparison/test_by_seed.csv'
B_REFERENCE = 'partB/experiments/baseline/runs.csv'
B_REPLAY = 'partB/experiments/energy/codecarbon_by_seed.csv'
BM = {'B1':'text', 'B2':'image', 'B3':'fusion', 'B4':'weighted'}
AC_CACHE_IDS = {'A-feat-20261202-213854','A-feat-20261202-215020','A-featcheck-20261202-215834'}


def check(value, message):
    if not value:
        raise ValueError(message)


def near(a,b,msg):
    check(isclose(float(a),float(b),abs_tol=1e-16,rel_tol=1e-8), f'{msg} ({a} versus {b})')


def family(model):
    if model in ('textcnn','bilstm','text','training-corpus word embeddings'):
        return 'Text'
    if model == 'image':
        return 'Image'
    if model in ('weighted','selected B4'):
        return 'Weighted fusion'
    if model.startswith('fusion'):
        return 'Fusion'
    return 'Shared'


def clean(s):
    return '' if not s or s.startswith('n/a') else s


def add_note(row,msg):
    row['notes'] = (row['notes']+' '+msg).strip()


def reconcile(repo):
    files = {}
    def source(f):
        fp = repo / f
        files[f] = hashlib.sha256(fp.read_bytes()).hexdigest()
        return fp
    def read(f):
        with source(f).open(encoding='utf-8-sig',newline='') as stream:
            return list(csv.DictReader(stream))

    profile = json.loads(source('partB/baseline/energy_uk_5080.json').read_text())
    near(profile['carbon_g_per_kwh'],130.96,'B factor')
    results, reference, trackers, replays = {}, {}, {}, {}
    for file in AC_RESULTS+[B_RESULTS]:
        for item in read(file):
            if item['model']=='majority':  # Included within the joint evaluation.
                continue
            key = item['training_run_id'] if file==B_RESULTS else Path(item['run_dir']).name
            check(key not in results,'Repeated result '+key)
            results[key] = (file,item)
    for item in read(B_REFERENCE):
        reference[item['training_run_id']] = item
    for item in read(B_REPLAY):
        check(item['exact_checkpoint_match']=='True','Unverified replay')
        replays[item['run_id']] = item
    for file in RAW:
        for item in read(file):
            key = item['run_id'] if file.startswith('partB/') else item['project_name']
            check(key not in trackers, 'Repeated tracker entry '+key)
            trackers[key] = (file,item)
    check(len(trackers)==90 and len(results)==60 and len(replays)==12 and len(reference)==12,
          'Source coverage changed since the reviewed snapshot')
    used, data, src, duplicates = set(), {}, {}, []
    for file in LOGS:
        for n,r in enumerate(read(file),2):
            ident = r.get('exp_id') or r['run_id']
            if ident in src:
                check(src[ident]==r and ident in AC_CACHE_IDS, 'Conflicting experiment ID '+ident)
                data[ident]['duplicate_copy'] = f'{file} row {n}'
                duplicates.append(ident)
                continue
            src[ident] = r
            part = r['part']
            b = part=='B'
            is_cc = not b or bool(r['codecarbon_run_id'])
            cc_key = r.get('codecarbon_run_id') if b else ident
            energy = float(r['energy_kwh'])
            factor = 130.96 if b else 217.41
            near(energy*factor/1000, r['emissions_kg'],ident+' emissions')
            check(abs(float(r['carbon_intensity_g_per_kwh'])-factor)<.051, ident+' intensity')
            model = r['model']
            seed = clean(r['seed'])
            notes = re.sub(r"'/Users/[^']+'", "'[local checkpoint path]'", r.get('notes') or r.get('error') or '')
            if model=='n/a' and ident.startswith('A-eval-'):
                parsed = re.search(r'A-eval-A-(.*?)-s(\d)-',ident)
                if parsed:
                    model,seed = parsed.groups()
                    notes += ' Intended model and seed inferred from the attempted evaluation ID.'
            epochs = r['epochs'] if b else r['epochs_completed']
            best = r['selected_epoch'] if b else r['best_epoch']
            training = int(epochs or 0)>0 or (part=='C' and r['status']=='interrupted')
            final = ident in results
            replay = cc_key in replays
            typ = r['run_type']
            status = r['status']
            prior = typ=='final' and training and not final and not replay and status=='completed'
            search = training and not final and not replay and typ=='exploratory'
            if status in ('failed','interrupted'):
                typ = 'failed'
            elif final or replay:
                typ = 'final'
            if training and status=='completed' and best and int(epochs)<20 and int(epochs)-int(best)==3:
                status='early-stopped'
                notes += ' Early stop inferred from three epochs after the validation peak.'
            if part=='C':
                stage='Part C extension'
            elif training:
                stage='Final training' if (final or replay) else 'Development'
            elif r['stage'] in ('evaluation','verification') or r['purpose'] in ('review-errors','independent-verification'):
                stage='Evaluation'
            elif r['stage']=='artefacts':
                stage='Artefact production'
            else:
                stage='Development'
            examples = r['examples'] if b else r['n_examples']
            fraction = r['fraction'] if b else r['data_fraction']
            if part=='A' and ident in AC_CACHE_IDS and examples!='12708':
                fraction = str(int(examples)/12708)
            if b and not fraction and examples in ('6126','998','1953'):
                fraction='1'
                notes += ' Full relevant split coverage inferred from example count.'
            if training:
                scaling='fixed' if examples=='256' else 'training'
            elif status=='failed' or not examples or int(examples)<=128 or r['purpose'] in ('figures-and-case-report','review-errors'):
                scaling='fixed'
            else:
                scaling='data'
            if b:
                device = r['device'] or 'unspecified'
                hw = f"{r['cpu']}, {r['gpu_count_monitored']} x {r['gpu']}, {r['ram_gib']} GiB"
                method = ('CodeCarbon 3.3.3 machine, CPU + GPU + RAM' if is_cc else
                          'GPU board samples + estimated system AC')
                task='Humanitarian (5 classes)'
            else:
                device = r['device']
                hw = f"1 x {r['cpu_model']}, {r['ram_gb']} GB"
                method = ('CodeCarbon 3.3.3 corrected powermetrics + modelled RAM'
                          if 'powermetrics' in r['measurement_method']
                          else 'CodeCarbon 3.3.3 CPU load + modelled RAM, Apple GPU excluded')
                task = 'Shared image cache' if ident in AC_CACHE_IDS else (
                    'Informativeness (binary)' if part=='A' else 'C2 cross-event informativeness (binary)')
            t = dict.fromkeys(FIELDS,'')
            t.update(exp_id=ident,source='GitHub',part=part,task=task,stage=stage,run_type=typ,
                     purpose=r['purpose'],status=status,model=clean(model) or 'Shared preparation',
                     family=family(model),seed=seed,n_examples=examples,data_fraction=fraction,
                     epochs=epochs,batch_size=r['batch_size'],best_epoch=best,device=device,
                     hardware=hw,runtime_s=r['runtime_s'],energy_kwh=r['energy_kwh'],
                     low_kwh=r.get('energy_low_kwh',''),high_kwh=r.get('energy_high_kwh',''),
                     intensity_g_kwh=factor,intensity_source=r['carbon_source'] if b else r['intensity_source'],
                     emissions_kg=r['emissions_kg'],method=method,
                     val_macro_f1=clean(r['validation_macro_f1'] if b else r['val_macro_f1']),
                     test_macro_f1=clean(r['test_macro_f1']),cache_used=r['cache_used'],
                     rerun_reason=r['rerun_reason'],is_training=int(training),
                     unreported_exploratory=int(search),scaling=scaling,source_file=file,notes=notes.strip(),
                     start_time=r.get('start_utc') or r['started_at'],source_phase=r.get('phase',''),
                     source_stage=r['stage'],source_type=r['run_type'],source_status=r['status'],
                     source_intensity_g_kwh=r['carbon_intensity_g_per_kwh'],source_row=n,
                     trainable_parameters=r.get('trainable_parameters',''))
            data[ident]=t
            if is_cc and cc_key in trackers:
                raw_file, raw = trackers[cc_key]
                check(cc_key not in used, 'Tracker row reused '+ident)
                used.add(cc_key)
                check(abs(float(t['runtime_s'])-float(raw['duration']))<.051, 'Timer mismatch '+ident)
                near(raw['energy_consumed'], r['energy_kwh'] if b else r['tracker_raw_energy_kwh'],
                     'CodeCarbon raw '+ident)
                t.update(tracker_id=raw['run_id'],tracker_file=raw_file,raw_kwh=raw['energy_consumed'],
                         runtime_s=raw['duration'])
            elif is_cc:
                check(ident in AC_CACHE_IDS, 'Unmatched tracker '+ident)
                t['raw_kwh']=r['tracker_raw_energy_kwh']
                add_note(t,'Main log only. No separate tracker file row available.')
            else:
                check(float(t['low_kwh'])<=energy<=float(t['high_kwh']), 'Bounds missing or invalid')
            if final:
                result_file,x=results[ident]
                check(training and t['seed']==str(int(float(x['seed']))) and
                      t['model']==(BM[x['model']] if b else x['model']), 'Wrong model '+ident)
                near(t['val_macro_f1'],x['val_macro_f1'],ident+' validation')
                near(energy,float(x['training_system_Wh'])/1000 if b else x['energy_kwh'],ident+' energy')
                near(t['best_epoch'],x['best_epoch'],ident+' selected epoch')
                near(t['epochs'],x['epochs' if b else 'epochs_completed'],ident+' epochs')
                t.update(comparison=part+'/'+x['model'],test_macro_f1=x['macro_f1' if b else 'test_macro_f1'],
                         test_accuracy=x['accuracy' if b else 'test_accuracy'],
                         trainable_parameters=x['trainable' if b else 'trainable_parameters'],
                         result_file=result_file,release_role='Selected fit')
                if r['run_type']=='exploratory':
                    add_note(t,'Selected for the released comparison after validation.')
            elif replay:
                x=replays[cc_key]
                near(energy,float(x['energy_Wh'])/1000,ident+' replay energy')
                near(t['val_macro_f1'],x['validation_macro_f1'],ident+' replay validation')
                check(t['model']==BM[x['model']] and t['seed']==x['seed'],'Replay mismatch '+ident)
                t.update(comparison='Replay/'+x['model'],test_macro_f1=x['released_test_macro_f1'],
                         result_file=B_REPLAY,release_role='Metered replay')
                add_note(t,'Exact checkpoint match. Test score inherited from released evaluation.')
            elif ident in reference:
                x=reference[ident]
                near(t['val_macro_f1'],x['validation_macro_f1'],ident+' reference validation')
                t.update(test_macro_f1=x['macro_f1'],test_accuracy=x['accuracy'],result_file=B_REFERENCE,
                         release_role='Published earlier comparison')
            elif prior:
                t['release_role']='Superseded fit'
            elif search:
                t['release_role']='Search outside released comparison'
            elif training:
                t['release_role']='Incomplete fit' if status=='interrupted' else 'Diagnostic fit'
            else:
                t['release_role']='Non-training'
            if status=='interrupted':
                add_note(t,'Interruption cause and completed epoch count unrecorded.')
            if not t['rerun_reason'] and training and seed in ('1','2') and typ!='failed':
                t['rerun_reason']='Planned replication across random seeds'
    check(len(used)==90 and set(duplicates)==AC_CACHE_IDS and len(duplicates)==3, 'Duplicate or raw coverage changed')
    check(set(results)<=set(data) and set(reference)<=set(data),'Unresolved training IDs')
    # Record observed repeat patterns. Do not infer a reason when the original logs give none.
    for k,t in data.items():
        if t['comparison']=='A/bilstm' and t['seed']=='0':
            t['rerun_reason']='Repeated seed 0. Reason not logged.'
        if t['comparison']=='A/textcnn' and t['seed']=='2' and not src[k]['rerun_reason']:
            t['rerun_reason']='Repeated seed 2 after the earlier TextCNN series. Reason not logged for this seed.'
        if t['comparison']=='C/bilstm':
            t['rerun_reason']=('Earlier attempt interrupted. Cause not logged.' if t['seed']=='2'
                               else 'Repeated seed from first BiLSTM series. Reason not logged.')
        if t['release_role']=='Superseded fit':
            add_note(t,'Later run selected for the same model and seed. Both costs retained.')
        if k.startswith('C-eval-c2') and t['status']=='completed':
            t['rerun_reason']='First evaluation failed with duplicate BiLSTM seed 0 candidates.'
        if k.startswith('A-eval-A-fusion_bilstm-s2-20261205-163957-20261205-164210'):
            t['rerun_reason']='Second evaluation attempt after an unrecognised model error.'
    rows=list(data.values())
    check(Counter(t['part'] for t in rows)=={'A':38,'B':116,'C':42},'Check source counts')
    check(Counter(t['comparison'].split('/')[0] for t in rows if t['comparison'])==
          {'A':15,'B':12,'C':33,'Replay':12}, 'Incomplete comparison sets')
    for t in rows:
        if t['comparison']:
            check(t['status']=='early-stopped','Unexpected stopping state')
        if t['is_training'] and t['status']!='interrupted':
            check(all(t[c] for c in ['epochs','batch_size','n_examples','val_macro_f1']),t['exp_id']+' incomplete')
    return rows,files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo',type=Path,help='Path to the team repository root at '+COMMIT)
    parser.add_argument('--out',type=Path,default=HERE/'github.csv')
    args=parser.parse_args()
    rows,files=reconcile(args.repo)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w', newline='',encoding='utf-8') as out:
        w=csv.DictWriter(out,fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    args.out.with_suffix('.sha256').write_text(''.join(f'{sha}  {k}\n' for k,sha in sorted(files.items())))
    for field in ('part','stage','method','release_role','status','scaling'):
        for value in sorted(set(t[field] for t in rows)):
            items=[t for t in rows if t[field]==value]
            print(f'{field:<15} {value:<57} {len(items):>3} rows '
                  f'{sum(float(t["energy_kwh"]) for t in items)*1e3:.7f} Wh '
                  f'{sum(float(t["emissions_kg"]) for t in items)*1e3:.7f} g CO2e')


if __name__=='__main__':
    main()
