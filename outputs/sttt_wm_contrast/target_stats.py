import json
from pathlib import Path
import numpy as np
p=Path('outputs/sttt_wm_contrast/target.jsonl')
rows=list(map(json.loads,p.read_text().splitlines())); assert [x['id'] for x in rows]==list(range(8,185,16)); assert all(x['wm_updates']==x['id']+1 for x in rows)
for key in ['base','online']:
 a=np.array([[r['real'],r[key]['real_wm'],r[key]['imag_sim'],r[key]['imag_wm'],r[key]['Jd']] for r in rows]); print(key,'mean absolute observed effect',abs(a[:,0]).mean(),'mean abs errors real_actions_wm, imagined_actions_sim, imag_wm, Jd vs actual',np.abs(a[:,1:]-a[:,:1]).mean(0),'signed mean error', (a[:,1:]-a[:,:1]).mean(0),'median abs errors',np.median(np.abs(a[:,1:]-a[:,:1]),axis=0),'same direction',np.sum(a[:,1:]*a[:,:1]>0,axis=0)); print('same imagined actions wm vs sim MAE',np.abs(a[:,2]-a[:,3]).mean())
for metric in ['real_wm','imag_sim','imag_wm','Jd']:
 b=np.array([abs(r['base'][metric]-r['real']) for r in rows]); a=np.array([abs(r['online'][metric]-r['real']) for r in rows]); print(metric,'improves',sum(a<b),'MAE without 24',b[[r['id']!=24 for r in rows]].mean(),a[[r['id']!=24 for r in rows]].mean())
for r in rows: print(r['id'],*(round(x,4) for x in (r['real'],r['base']['imag_wm'],r['online']['imag_wm'],r['base']['Jd'],r['online']['Jd'])))
