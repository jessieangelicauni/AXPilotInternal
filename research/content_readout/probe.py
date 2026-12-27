# Frozen states: states.py MODEL NAME LAYERS THREADS. Then: probe.py NAME. Paths are those of the cloud run.
import sys
import json,glob,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
I=json.load(open('/tmp/om/op_items.json'));T=np.array([i[0] for i in I]);S=np.array([i[1] for i in I]);Y=np.array([i[2] for i in I]);K=np.array([i[3] for i in I])
def load(n):
    X=L=None
    for f in glob.glob(f'/tmp/om/op_{n}/*.npz'):
        d=np.load(f)
        if X is None:X=np.zeros((len(I),*d['h'].shape[1:]),np.float32);L=np.zeros((len(I),*d['last'].shape[1:]),np.float32)
        X[d['i']]=d['h'];L[d['i']]=d['last']
    return X,L
def letter(L,l,a,b):
    m=make_pipeline(StandardScaler(),LogisticRegression(C=1e-3,max_iter=500)).fit(L[a,l],Y[a]);return m.predict(L[b,l])==Y[b]
def content(X,l,a,b):
    k=K[a][0];x=X[a,:k,l];s=x.reshape(-1,x.shape[-1]);mu,sd=s.mean(0),s.std(0)+1e-6
    z=(x-x.mean(0)-0)/sd;D=[];  # subtract the mean per position, so position alone carries nothing
    for i,y in enumerate(Y[a]):D+=[z[i,y]-z[i,j] for j in range(k) if j!=y]
    D=np.array(D);m=LogisticRegression(C=1e-3,max_iter=500,fit_intercept=False).fit(np.r_[D,-D],np.r_[np.ones(len(D)),np.zeros(len(D))])
    zb=(X[b,:k,l]-x.mean(0))/sd;return (zb@m.coef_[0]).argmax(1)==Y[b]
n=sys.argv[1];X,L=load(n);depth=X.shape[2]
for l in range(1,depth,2):
    c=[];e=[]
    for t in('copa','hellaswag'):
        a,b=(T==t)&(S=='train'),(T==t)&(S=='validation');c.append(content(X,l,a,b).mean());e.append(letter(L,l,a,b).mean())
    print(n,l+1,'content %.1f letter %.1f'%(100*np.mean(c),100*np.mean(e)),[round(100*v) for v in c],flush=True)
