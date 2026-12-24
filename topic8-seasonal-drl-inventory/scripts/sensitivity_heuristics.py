# Optimum and heuristic gaps for every setting in configs/sensitivity.json.
# Run from the repository root. Writes results/sensitivity_heuristics.json.
import sys, json; sys.path.insert(0,'src')
from seasonal_inventory import *
jobs=json.load(open('configs/sensitivity.json'))
settings=sorted({(j['lams'],j['p'],j['l']) for j in jobs})
out=[]
for lams,p,l in settings:
    if l>=4: continue        # l = 4 is already in results/B_seasonal_gaps_l4.txt
    s=Season([float(x) for x in lams.split(',')],p,l); opt=s.average_cost()
    gap=lambda a: 100*(s.average_cost(a)/opt-1)
    caps=(3,4,5,6,7,8,9,10,12,Q_MAX)
    lt=min(gap(base_stock_actions(s,seasonal_levels(s,z,True),cap=c)) for z in np.arange(-1,2.01,.125) for c in caps)
    mean=sum(s.lams)/s.K
    one=min(gap(base_stock_actions(s,[S]*s.K,cap=c)) for S in range(int(mean*(l+1))-4,int(mean*(l+1))+17) for c in (3,4,5,6,7,8,9,10,12,Q_MAX))
    row=dict(lams=lams,p=p,l=l,optimum=opt,LT_capped=lt,myopic2=gap(myopic_actions(s,2)),one_level_capped=one)
    out.append(row); print({k:(round(v,2) if isinstance(v,float) else v) for k,v in row.items()},flush=True)
    json.dump(out,open('results/sensitivity_heuristics.json','w'),indent=1)
