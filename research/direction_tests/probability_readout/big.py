exec(open('/tmp/cal/exp.py').read().split("for m in(125")[0])
from sklearn.model_selection import KFold
X=sum([pickle.load(open(f'/tmp/cal/x{i}.pkl','rb')) for i in(0,1)],[]);xy=np.array([r[2] for r in X]);xs=np.array([r[1] for r in X]);xh=np.stack([r[3][0][1][-1] for r in X]).astype('f4');xz=np.stack([r[3][0][0][-1] for r in X]).astype('f8');xz-=xz.mean(-1,keepdims=True);xf=np.isin(xs,S[:len(S)//2]);print('extra English',len(X),'acc',(xz.argmax(-1)==xy).mean().round(3))
last=H[:,:,3];P={}
def put(k,te,p):P.setdefault(k,np.zeros((n,4)))[te]=p
def best(h,t):
    s=StandardScaler().fit(h);pc=PCA(200,svd_solver='randomized',random_state=0,whiten=True).fit(s.transform(h));q=pc.transform(s.transform(h));R=[]
    for k in(40,100,200):
        for C in(.001,.01,.05,.3):R.append((np.mean([nll(LogisticRegression(C=C,max_iter=300).fit(q[a,:k],t[a]).predict_proba(q[b,:k]),t[b]).mean() for a,b in KFold(4,shuffle=True,random_state=0).split(q)]),k,C))
    v,k,C=min(R);m=LogisticRegression(C=C,max_iter=500).fit(q[:,:k],t);print('  picked',k,C,round(v,3),'n',len(t));return lambda w:m.predict_proba(pc.transform(s.transform(w))[:,:k])
for f,g in((half,xf),(~half,~xf)):
    te=~f;h=np.vstack([last[0][f],xh[g]]);t=np.r_[y[f],xy[g]];ez=np.vstack([Z[0][f][:,-1],xz[g]])
    put('final layer as is',te,sm(Z[1][te][:,-1]));put('temperature, English',te,sm(Z[1][te][:,-1]*T(ez,t)));put('ordinary head, English',te,best(h,t)(last[1][te]));put('[ref] temperature, Korean labels',te,sm(Z[1][te][:,-1]*T(Z[1][f][:,-1],y[f])));put('[ref] ordinary head, Korean labels',te,best(last[1][f],y[f])(last[1][te]))
def ece(p):
    ok=p.argmax(-1)==y;c=p.max(-1);b=np.minimum((c*10).astype(int),9);return sum(abs(c[b==k].mean()-ok[b==k].mean())*(b==k).mean() for k in range(10) if (b==k).any())
for k,p in P.items():print(f'{k:36s} acc {(p.argmax(-1)==y).mean():.3f} NLL {nll(p,y).mean():.4f} ECE {ece(p):.3f}')
B=np.random.default_rng(0).integers(0,n,(4000,n))
for k in P:
    if 'ref' in k:
        d=nll(P['ordinary head, English'],y)-nll(P[k],y);print('ordinary head minus',k,d.mean().round(4),np.percentile(d[B].mean(1),[2.5,97.5]).round(4))
print('--- exploratory: label-free rival using question pairs, no Korean labels')
Q={}
for f in(half,~half):
    te=~f;pe=sm(Z[0][f][:,-1]*T(Z[0][f][:,-1],y[f]));zk=Z[1][f][:,-1]
    for nm,t in(('soft English answers',pe),):
        g=G[np.argmin([-(t*np.log(sm(zk*g).clip(1e-9))).sum(-1).mean() for g in G])];Q.setdefault(nm,np.zeros((n,4)))[te]=sm(Z[1][te][:,-1]*g);print('scale',g.round(3),'Korean-label scale',T(zk,y[f]).round(3),'English scale',T(Z[0][f][:,-1],y[f]).round(3))
for k,p in Q.items():
    d=nll(p,y)-nll(P['[ref] temperature, Korean labels'],y);print(f'{k:36s} NLL {nll(p,y).mean():.4f} ECE {ece(p):.3f}','minus ref',d.mean().round(4),np.percentile(d[B].mean(1),[2.5,97.5]).round(4))
