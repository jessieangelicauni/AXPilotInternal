import json,glob,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score
I=json.load(open('/tmp/om/ws_items.json'));T=np.array([i[0] for i in I]);S=np.array([i[1] for i in I]);Y=np.array([i[2] for i in I])
def load(n):
    H=None
    for f in glob.glob(f'/tmp/om/ws_{n}*/*.npz'):
        d=np.load(f)
        if H is None:H=np.full((len(I),*d['h'].shape[1:]),np.nan,np.float32)
        H[d['i']]=d['h']
    assert not np.isnan(H).any();return H
P=lambda:make_pipeline(StandardScaler(),LogisticRegression(C=1e-3,max_iter=500))

import sys
C={'08B':('0.8B',[16,20,24]),'2B':('2B',[12,16,20,24]),'4B':('4B',[8,12,16])};C={sys.argv[1]:C[sys.argv[1]]};out={'best':{},'at_cut':{}}
for f,(n,cuts) in C.items():
    H=load(f);acc={c:[[],[]] for c in cuts}
    for t in dict.fromkeys(T):
        a,b=(T==t)&(S=='train'),(T==t)&(S=='validation')
        cv={l:cross_val_score(P(),H[a,l],Y[a],cv=5,n_jobs=1).mean() for l in range(3,max(cuts))}
        for c in cuts:
            for j,l in enumerate((max((l for l in cv if l<c),key=cv.get),c-1)):acc[c][j].append(P().fit(H[a,l],Y[a]).score(H[b,l],Y[b]))
    for c in cuts:
        for j,k in enumerate(('best','at_cut')):out[k][f'{n}/{c}']=round(100*float(np.mean(acc[c][j])),2)
        print(n,c,out['best'][f'{n}/{c}'],out['at_cut'][f'{n}/{c}'],[round(100*x,1) for x in acc[c][0]],flush=True)
json.dump(out,open('/tmp/om/probe_'+sys.argv[1]+'.json','w'),indent=1)
