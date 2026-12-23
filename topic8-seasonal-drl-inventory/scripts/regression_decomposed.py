# Decomposed surrogate regression (season 7/3, p=4, l=2 and 4). Run from the repository root.
# Coefficient order: s0..s(l-1), constant, arrival demand, mean demand before arrival.
import sys; sys.path.insert(0,'src'); sys.path.insert(0,'scripts')
import numpy as np
from policy_regression import *
L=np.array(LAMS)
for l in (2,4):
    s=Season(LAMS,4,l); opt=s.optimal_actions(); c0=s.average_cost(opt)
    D=visited(s,opt,demand_path(s,100_000,seed=7)); k=D[:,0]; P=D[:,1:1+l]
    arr=np.array([L[(i+l)%8] for i in range(8)]); way=np.array([np.mean([L[(i+j)%8] for j in range(l)]) for i in range(8)])
    pols={'Optimal':[opt],'PPO':[greedy_actions(PPO.load(f'results/rl/models/ppo_s7-3_p4_l{l}_phase_seed{i}.zip',device='cpu'),s,True) for i in range(3)]}
    for name,al in pols.items():
        for m in ('inv','inv+arr','inv+arr+way','inv+phase'):
            res=[]
            for A in al:
                q=np.stack(A)[(k,)+tuple(P.T)].astype(float)
                def feats(ph,pipe):
                    f=[pipe]
                    if m=='inv+phase': f.append(np.eye(8)[ph])
                    else:
                        f.append(np.ones((len(ph),1)))
                        if 'arr' in m: f.append(arr[ph][:,None])
                        if 'way' in m: f.append(way[ph][:,None])
                    return np.hstack(f)
                X=feats(k,P); b=np.linalg.lstsq(X,q,rcond=None)[0]
                r2=1-np.var(q-X@b)/np.var(q)
                shape=A[0].shape; grid=np.indices(shape).reshape(l,-1).T
                rule=[np.clip(np.rint(feats(np.full(len(grid),ph),grid)@b),0,20).astype(int).reshape(shape) for ph in range(8)]
                res.append((r2,100*(s.average_cost(rule)/c0-1),b))
            b=np.mean([r[2] for r in res],axis=0)
            print(l,name,m,'R2',round(np.mean([r[0] for r in res]),2),'formula_gap',round(np.mean([r[1] for r in res]),1),'range',[round(r[1],1) for r in res],'coef',np.round(b[:l+3] if m!='inv+phase' else b[:l],2),flush=True)
