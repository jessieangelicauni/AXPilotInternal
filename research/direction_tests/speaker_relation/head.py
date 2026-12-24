import pickle,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
R=sum([pickle.load(open(f'/tmp/sc/f{i}.pkl','rb')) for i in(0,1)],[]);g=np.array([r[1] for r in R]);F=np.stack([r[2] for r in R]);print(len(R),'majority',np.bincount(g).max()/len(g))
cl=lambda:make_pipeline(StandardScaler(),PCA(100,svd_solver='randomized',random_state=0),StandardScaler(),LogisticRegression(C=3e-3,max_iter=300))
import sys
for l,L in [(int(sys.argv[1]),(4,8,12,16,20)[int(sys.argv[1])])]:
    a,b,e=F[:,l,0],F[:,l,1],F[:,l,2];S={k:[] for k in('ordinary','ordinary+swapped examples','antisymmetric')}
    for sd in range(3):
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=sd).split(a,g):
            X=np.hstack([a,b]);Y=np.hstack([b,a]);S['ordinary'].append((cl().fit(X[tr],g[tr]).predict(X[te])==g[te]).mean())
            S['ordinary+swapped examples'].append((cl().fit(np.vstack([X[tr],Y[tr]]),np.r_[g[tr],2-g[tr]]).predict(X[te])==g[te]).mean())
            # equal vs not from symmetric parts, direction from the difference only
            sy=np.hstack([a+b,abs(a-b)]);h=tr[g[tr]!=1];pe=cl().fit(sy[tr],g[tr]==1).predict_proba(sy[te])[:,1]
            c=make_pipeline(StandardScaler(with_mean=False),PCA(100,svd_solver='randomized',random_state=0),StandardScaler(with_mean=False),LogisticRegression(C=3e-3,fit_intercept=False,max_iter=300)).fit(np.vstack([(a-b)[h],(b-a)[h]]),np.r_[g[h]==0,g[h]==2]);q=c.predict_proba((a-b)[te])[:,1]
            S['antisymmetric'].append((np.stack([(1-pe)*q,pe,(1-pe)*(1-q)],1).argmax(1)==g[te]).mean())
    print('layer',L,{k:round(float(np.mean(v)),3) for k,v in S.items()})
