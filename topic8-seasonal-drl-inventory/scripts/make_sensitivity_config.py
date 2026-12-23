# Writes configs/sensitivity.json: one-factor-at-a-time PPO runs around 7/3, l=2, p=4, season 4+4.
# Run from the repository root. Runs that already have results are skipped by run_experiments.py.
import json
def lams(hi,lo,half=4): return ','.join([str(hi)]*half+[str(lo)]*half)
base=dict(algo='ppo',lams=lams(7,3),p=4,l=2,steps=2_000_000,lr=0.0003,ent=0.0,eval_freq=100_000)
settings =[dict(p=p) for p in (2,4,6,8,10,12)]
settings+=[dict(l=l) for l in (1,3,4)]
settings+=[dict(lams=lams(h,10-h)) for h in (5,6,8,9)]
settings+=[dict(lams=lams(7,3,n),tag=f'_len{n}') for n in (2,6,8)]   # tag keeps file names unique
jobs=[{**base,**s,'seed':seed} for s in settings for seed in (0,1,2)]
json.dump(jobs,open('configs/sensitivity.json','w'),indent=1)
print(len(jobs),'jobs')
