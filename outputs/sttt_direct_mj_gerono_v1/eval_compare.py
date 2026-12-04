"""OMP_NUM_THREADS=1 uv run --no-sync python outputs/sttt_direct_mj_gerono_v1/eval_compare.py
No rollouts. Consume only the originally prescribed 6.4 s trials.
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
ARMS = ('oat','sttt','direct')


def metrics(rows):
    return {'windows': len(rows), 'weighted_window_loss': np.mean([r['weighted_loss'] for r in rows]).item(),
            'velocity_mae': np.abs([r['velocity_error'] for r in rows]).mean(axis=0).tolist()}


def compare():
    read = lambda name: json.loads((OUT/f'eval_long_{name}.json').read_text())
    docs, rows = {a: read(a) for a in ARMS}, {a: read(f'{a}_windows') for a in ARMS}
    for field in ('protocol_sha256','origins','initial_theta_sha256','tracker_sha256','axis_weights','axes','artifacts'):
        assert all(docs[a][field] == docs['oat'][field] for a in ARMS)
    assert len({docs[a]['theta_sha256'] for a in ARMS}) == len(ARMS)
    assert all(d['learner_updates'] == 0 and d['tracker_equal_checkpoint'] for d in docs.values())
    design = [(r['seed'],r['schedule'],r['prescribed_windows'],r['schedule_sha256']) for r in docs['oat']['runs']]
    assert len(design)==9
    for d in docs.values(): assert design == [(r['seed'],r['schedule'],r['prescribed_windows'],r['schedule_sha256']) for r in d['runs']]
    case = lambda r:(r['seed'],r['schedule'])
    order = [(i,s) for i,s,_,_ in design]
    outcomes = {a:{case(r):r for r in docs[a]['runs']} for a in ARMS}
    complete = [c for c in order if all(outcomes[a][c]['terminal'] is None for a in ARMS)]
    out = {'arm_order':list(ARMS), 'axes':docs['oat']['axes'], 'axis_weights':docs['oat']['axis_weights'],
           'nominal_runs':len(design),'completed_runs':{a:len(design)-docs[a]['terminated_or_truncated'] for a in ARMS},
           'observed_windows':{a:len(rows[a]) for a in ARMS},'prescribed_windows_per_arm':sum(t[2] for t in design),
           'original_outcomes_all':[{ 'seed':c[0], 'schedule':c[1],
               'arms':{a:{k:outcomes[a][c][k] for k in ('prescribed_windows','windows','terminal','velocity_mae','weighted_window_loss','by_knot')} for a in ARMS}} for c in order],
           'common_completed_case_ids':complete, 'all_nine_full_horizon_aggregate':None,
           'note':'Conditional complete-case scores accompany, not replace, all nine original outcomes. No imputation or unequal-duration pooling.'}
    def group(select):
        subset={a:[r for r in rows[a] if select(r)] for a in ARMS}
        key=lambda r:(r['seed'],r['schedule'],r['window'],r['knot'],r['command_first'],r['command_last'],r['target_delta'])
        assert subset['oat'] and all(list(map(key,subset[a])) == list(map(key,subset['oat'])) for a in ARMS)
        m = {a:metrics(subset[a]) for a in ARMS}
        d = {}
        for before, after in [('oat','sttt'),('oat','direct'),('sttt','direct')]:
            x,y=m[before],m[after]
            d[f'{after}_minus_{before}']={'weighted_window_loss':y['weighted_window_loss']-x['weighted_window_loss'],
                    'relative_loss_change_percent':100*(y['weighted_window_loss']/x['weighted_window_loss']-1),
                    'velocity_mae':(np.array(y['velocity_mae'])-x['velocity_mae']).tolist()}
        return {'metrics':m,'differences':d}
    def breakdown(cases, select):
        command_keys=sorted({(r['schedule'],r['knot']) for r in rows['oat'] if select(r)})
        return {'overall':group(select), 'by_seed':{i:group(lambda r:select(r) and r['seed']==i) for i in sorted({i for i,_ in cases})},
               'by_schedule':{s:group(lambda r:select(r) and r['schedule']==s) for s in sorted({s for _,s in cases})},
               'by_seed_schedule':[{'seed':i,'schedule':s, **group(lambda r:select(r) and case(r)==(i,s))} for i,s in cases],
               'by_command':[{'schedule':s,'knot':k,**group(lambda r:select(r) and (r['schedule'],r['knot'])==(s,k))} for s,k in command_keys]}
    out['common_completed_cases']=breakdown(complete, lambda r: case(r) in complete) if complete else None
    if len(complete)==len(design): out['all_nine_full_horizon_aggregate']=out['common_completed_cases']['overall']
    n=json.loads((OUT/'eval_analysis_protocol.json').read_text())['fixed_prefix_windows']
    out['fixed_prefix_windows_per_run']=n
    out['all_nine_original_fixed_prefix']=None
    if all(outcomes[a][c]['windows'] >= n for c in order for a in ARMS):
        out['all_nine_original_fixed_prefix']=breakdown(order,lambda r:r['window'] < n)
        assert out['all_nine_original_fixed_prefix']['overall']['metrics']['oat']['windows'] == n*len(order)
    return out


if __name__=='__main__':
    result=compare()
    for k in ('completed_runs','observed_windows','common_completed_case_ids'):print(k,result[k])
    for k in ('common_completed_cases','all_nine_original_fixed_prefix'):
        if result[k]: print(k,result[k]['overall']); print('by_schedule', {s:x['metrics'] for s,x in result[k]['by_schedule'].items()})
    dest=OUT/'eval_comparison.json'; temp=dest.with_suffix('.tmp'); temp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temp.replace(dest)
