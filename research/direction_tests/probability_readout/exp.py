exec(open('/tmp/cal/fit.py').read().split("P={}\n")[0].replace("[l][1][-1]","[l][1]"))
def run(name,fn):
    p=np.zeros((n,4))
    for f in(half,~half):p[~f]=fn(f,~f)
    ok=p.argmax(-1)==y;c=p.max(-1);b=np.minimum((c*10).astype(int),9);e=sum(abs(c[b==k].mean()-ok[b==k].mean())*(b==k).mean() for k in range(10) if (b==k).any())
    print(f'{name:46s} acc {ok.mean():.3f} NLL {nll(p,y).mean():.4f} ECE {e:.3f}')
def head(li,src,m,C,k=40):
    def fn(f,te):
        r=np.random.default_rng(1);tr=r.permutation(np.where(f)[0])[:m];s=StandardScaler().fit(H[src][f][:,li]);pc=PCA(k,random_state=0,whiten=True).fit(s.transform(H[src][f][:,li]));g=lambda h:pc.transform(s.transform(h));return LogisticRegression(C=C,max_iter=500).fit(g(H[src][tr][:,li]),y[tr]).predict_proba(g(H[1][te][:,li]))
    return fn
for m in(125,250,600):run(f'ordinary head, English n<={m}, last',head(3,0,m,.01))
for li,nm in((1,'layer16'),(2,'layer20')):run('ordinary head, English, '+nm,head(li,0,600,.01))
run('ordinary head, Korean labels, last',head(3,1,600,.01))
def pit(kind):
    def fn(f,te):
        def phi(l,q):
            z=Z[l][q];d=np.diff(z,axis=1)[:,-10:];nr=np.linalg.norm(d,axis=-1);end=z[:,-1:];cs=(d*end).sum(-1)/(nr*np.linalg.norm(end,axis=-1)+1e-6);return np.hstack([np.log(nr+1e-3),cs,np.log(np.linalg.norm(end[:,0],axis=-1,keepdims=True)+1e-3)])
        s=StandardScaler().fit(phi(0,f));a,b=[torch.tensor(s.transform(phi(l,q))) for l,q in((0,f),(1,te))];zz=torch.tensor(Z[0][f][:,-1]);w=torch.zeros(a.shape[1]+1,dtype=torch.float64,requires_grad=True);o=torch.optim.LBFGS([w],max_iter=100,line_search_fn='strong_wolfe')
        def c():
            o.zero_grad();l=torch.nn.functional.cross_entropy(zz*torch.exp((a@w[1:]+w[0]).clamp(-6,3))[:,None],torch.tensor(y[f]))+.02*(w[1:]**2).sum();l.backward();return l
        o.step(c);w=w.detach();return sm((torch.tensor(Z[1][te][:,-1])*torch.exp((b@w[1:]+w[0]).clamp(-6,3))[:,None]).numpy())
    return fn
run('per-question temperature from depth, English',pit(0))
