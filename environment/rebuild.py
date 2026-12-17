"""Reproduce the group totals from the frozen, harmonised run logs. Python 3.9+."""
from pathlib import Path
import csv, json, math, statistics as st
from collections import Counter, defaultdict
HERE=Path(__file__).resolve().parent
OUT=HERE/'tables'
OUT.mkdir(exist_ok=True)
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))
def write(p,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader();w.writerows(rows)
def num(r,k):
    if str(r.get(k,'')).lower() in ('n/a','na','none','unknown',''): return 0.
    return float(r[k])
def total(rows,k): return math.fsum(num(r,k) for r in rows)
def pick(key,target,rr=None):return [r for r in (rows if rr is None else rr) if r.get(key)==target]
def sumrow(rr):
    return dict(runs=len(rr),runtime_s=total(rr,'runtime_s'),epochs=total(rr,'epochs'),
                energy_kwh=total(rr,'energy_kwh'),emissions_kg=total(rr,'emissions_kg'),
                share_pct=100*total(rr,'energy_kwh')/energy)
def by(key,order=None):
    data=[{key:k,**sumrow(pick(key,k))} for k in (order or sorted(set(r[key] for r in rows)))]
    assert sum(i['runs'] for i in data)==len(rows)
    assert math.isclose(sum(i['energy_kwh'] for i in data),energy)
    write(OUT/('by_'+key+'.csv'),data)
    return data
gh=read(HERE/'inputs/github/github.csv')
local=read(HERE/'inputs/local/local.csv')
rows=gh+local
assert (len(gh),len(local),len(set(r['exp_id'] for r in rows)))==(196,162,358)
for r in rows:
    r['intensity_g_kwh']=round(float(r['intensity_g_kwh']),3)
    assert r['run_type'] in ('debug','exploratory','final','failed')
    assert r['scaling'] in ('data','training','fixed')
    assert r['is_training'] in ('1','0') and r['unreported_exploratory'] in ('1','0')
    assert num(r,'energy_kwh')>=0 and num(r,'runtime_s')>=0
    assert math.isclose(num(r,'energy_kwh')*num(r,'intensity_g_kwh')/1000,
                        num(r,'emissions_kg'),rel_tol=1e-5,abs_tol=1e-11),r['exp_id']
    # Unprofiled CodeCarbon rows do not have engineering bounds. Hold them fixed.
    for k in ('low_kwh','high_kwh'):
        r['scenario_'+k]=num(r,k) if r.get(k,'') not in ('','NA','n/a',None) else num(r,'energy_kwh')
        r['scenario_'+k.replace('kwh','kg')]=r['scenario_'+k]*num(r,'intensity_g_kwh')/1000
    assert r['scenario_low_kwh']<=num(r,'energy_kwh')+1e-12<=r['scenario_high_kwh']+2e-12
    r['cohort']=('Local A/B' if r in local else 'Team '+r['part'])
    r['training_waste_flag']=int(r['is_training']=='1' and (r['run_type']=='failed' or r['unreported_exploratory']=='1'))
    r['brief_waste_flag']=int(r['run_type']=='failed' or (r['is_training']=='1' and r['unreported_exploratory']=='1'))
energy,carbon=total(rows,'energy_kwh'),total(rows,'emissions_kg')
assert abs(energy-.031253282)<1e-8 and abs(carbon-.005032459)<1e-8
write(HERE/'experiment_log.csv',rows)
stages=by('stage',['Development','Final training','Evaluation','Part C extension','Artefact production'])
families=by('family'); types=by('run_type'); methods=by('method'); statuses=by('status'); cohorts=by('cohort')
scale=by('scaling');by('part');by('intensity_g_kwh')
write(OUT/'by_part_and_stage.csv',[dict(part=p,stage=s['stage'],**sumrow(pick('stage',s['stage'],pick('part',p)))) for p in ('A','B','C') for s in stages])
cmp=defaultdict(list)
for r in gh:
    if r.get('comparison'):cmp[r['comparison']].append(r)
perf=[]
for k,rr in sorted(cmp.items()):
    assert sorted([int(float(r['seed'])) for r in rr])==[0,1,2],k
    assert all(num(r,'test_macro_f1')>0 for r in rr),k
    f=[num(r,'test_macro_f1') for r in rr]
    e=total(rr,'energy_kwh'); c=total(rr,'emissions_kg')
    perf.append(dict(model=k,seeds=3,epochs=total(rr,'epochs'),test_macro_f1=st.mean(f),
                     sample_sd=st.stdev(f),energy_kwh=e,emissions_kg=c,f1_per_kwh=st.mean(f)/e,
                     f1_per_kg=st.mean(f)/c,hardware=' | '.join(sorted(set(r['hardware'] for r in rr))),
                     run_ids=' | '.join(r['exp_id'] for r in rr)))
assert len(perf)==24,len(perf)
write(OUT/'model_performance.csv',perf)
m={i['model']:i for i in perf}
marg=[]
for kind in ('B','Replay'):
    a,b=m[kind+'/B3'],m[kind+'/B4']
    df=b['test_macro_f1']-a['test_macro_f1']
    dc=b['emissions_kg']-a['emissions_kg']
    marg.append(dict(series=kind,delta_f1=df,energy_change_pct=100*(b['energy_kwh']/a['energy_kwh']-1),
                     delta_kg=dc,kg_per_f1_unit=dc/df,g_per_percentage_point=10*dc/df))
write(OUT/'B4_minus_B3.csv',marg)
fits=pick('is_training','1');waste=pick('training_waste_flag',1);unrep=pick('unreported_exploratory','1',fits)
fail=pick('run_type','failed')
w={'all_training':sumrow(fits),'failed_training':sumrow(pick('run_type','failed',fits)),
   'all_failures':sumrow(fail),'unreported_training':sumrow(unrep),
   'local_unreported_training':sumrow([r for r in unrep if r in local]),
   'flagged_training':sumrow(waste),'training_only_ratio_pct':100*total(waste,'energy_kwh')/total(fits,'energy_kwh'),
   'including_nontraining_failures_pct':100*(total(fail,'energy_kwh')+total(unrep,'energy_kwh'))/total(fits,'energy_kwh')}
w["brief_ratio_pct"]=w["including_nontraining_failures_pct"]
w["waste_pct"]=w["brief_ratio_pct"]
brief=pick('brief_waste_flag',1)
assert math.isclose(100*total(brief,'energy_kwh')/total(fits,'energy_kwh'),w['brief_ratio_pct'])
write(OUT/'brief_indicator_rows.csv',[{k:r[k] for k in ('exp_id','part','model','purpose','run_type','is_training','energy_kwh','emissions_kg')} for r in brief])
write(OUT/'waste_rows.csv',[{k:r[k] for k in ('exp_id','part','model','purpose','run_type','energy_kwh','emissions_kg')} for r in waste])
scale_table=[]
for s,h,rep in ((1,1.,1),(10,1.,1),(100,1.,1),(10,1.2,2),(100,1.2,2)):
    a={'fixed':1,'data':s,'training':s*h*rep}
    scale_table.append(dict(dataset_factor=s,relative_epochs=h,relative_training_runs=rep,
        energy_kwh=math.fsum(num(r,'energy_kwh')*a[r['scaling']] for r in rows),
        emissions_kg=math.fsum(num(r,'emissions_kg')*a[r['scaling']] for r in rows),
        **{k+'_kwh':total(pick('scaling',k),'energy_kwh')*v for k,v in a.items()}))
write(OUT/'scenarios.csv',scale_table)
summary=dict(total=sumrow(rows),by_stage=stages,by_family=families,by_run_type=types,by_cohort=cohorts,by_status=statuses,
   sensitivity={k:total(rows,'scenario_'+k) for k in ['low_kwh','high_kwh','low_kg','high_kg']},
   uniform_130_96_kg=energy*.13096,comparison=marg,waste=w,by_scaling=scale,scenarios=scale_table)
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Verified',len(rows),'unique activities,',len(perf),'three-seed comparisons including four replays.')
print(json.dumps(summary,indent=2))
