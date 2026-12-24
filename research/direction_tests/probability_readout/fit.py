import pickle,sys,numpy as np,torch,warnings
warnings.filterwarnings('ignore')
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
torch.set_num_threads(4)
R=sum([pickle.load(open(f'/tmp/cal/r{i}.pkl','rb')) for i in(0,1)],[]);n=len(R);y=np.array([r[2] for r in R]);sb=np.array([r[1] for r in R]);Z=np.stack([[r[3][l][0] for r in R] for l in(0,1)]).astype('f8');Z-=Z.mean(-1,keepdims=True);H=np.stack([[r[3][l][1][-1] for r in R] for l in(0,1)]).astype('f4')
S=sorted(set(sb));np.random.default_rng(0).shuffle(S);half=np.isin(sb,S[:len(S)//2]);L=Z.shape[2]
sm=lambda z:np.exp(z-z.max(-1,keepdims=True))/np.exp(z-z.max(-1,keepdims=True)).sum(-1,keepdims=True)
nll=lambda p,t:-np.log(p[np.arange(len(t)),t].clip(1e-9))
def lay(z,th,disc):
    z=torch.tensor(z);d=torch.diff(z,dim=1);x=torch.linspace(0,1,d.shape[1],dtype=torch.float64);s=torch.exp(th[0]+th[1]*x+th[2]*x*x);lam=torch.sigmoid(th[3]) if disc else 0.;c=1e-9*torch.ones_like(z[:,0])+z[:,0]*0
    for l in range(d.shape[1]):
        cs=(d[:,l]*c).sum(-1)/(d[:,l].norm(dim=-1)*c.norm(dim=-1)+1e-6);c=c+s[l]*(1-lam*cs.clamp(min=0))[:,None]*d[:,l]
    return c
def fitlay(z,t,disc):
    best=(9e9,None)
    for i0 in((-1.,0,0,0),(-3.,2.,0,1.),(0.,-1.,0,-1.)):
        th=torch.tensor(i0,dtype=torch.float64,requires_grad=True);o=torch.optim.LBFGS([th],max_iter=80,line_search_fn='strong_wolfe')
        def c():
            o.zero_grad();l=torch.nn.functional.cross_entropy(lay(z,th,disc),torch.tensor(t))+1e-3*(th[:3]**2).sum();l.backward();return l
        o.step(c);v=float(c())
        if v<best[0]:best=(v,th.detach().clone())
    return best[1]
G=np.exp(np.linspace(-4,3,141));T=lambda z,t:G[np.argmin([nll(sm(z*g),t).mean() for g in G])]
P={}
for f in(half,~half):
    te=~f;ze,zk=Z[0][f],Z[1][te]
    def put(k,p):P.setdefault(k,np.zeros((n,4)))[te]=p
    put('final layer as is',sm(zk[:,-1]));put('temperature, English',sm(zk[:,-1]*T(ze[:,-1],y[f])));put('[ref] temperature, Korean labels',sm(zk[:,-1]*T(Z[1][f][:,-1],y[f])))
    b=min(range(8,L),key=lambda l:nll(sm(ze[:,l]*T(ze[:,l],y[f])),y[f]).mean());put('best layer, English',sm(zk[:,b]*T(ze[:,b],y[f])))
    for k,dc in(('layer, no discount',0),('NEW LAYER',1)):
        th=fitlay(ze,y[f],dc);put(k,sm(lay(zk,th,dc).numpy()));print(k,'params',th.numpy().round(2),'best single',b)
    s=StandardScaler().fit(H[0][f]);pc=PCA(40,random_state=0,whiten=True).fit(s.transform(H[0][f]));g=lambda h:pc.transform(s.transform(h));c=LogisticRegression(C=.01,max_iter=500).fit(g(H[0][f]),y[f]);put('hidden-state head',c.predict_proba(g(H[1][te])))
def ece(p,ok):
    c=p.max(-1);b=np.minimum((c*10).astype(int),9);return sum(abs(c[b==k].mean()-ok[b==k].mean())*(b==k).mean() for k in range(10) if (b==k).any())
print('n',n,'English acc',(Z[0][:,-1].argmax(-1)==y).mean().round(3),'English raw NLL',nll(sm(Z[0][:,-1]),y).mean().round(3),'ECE',ece(sm(Z[0][:,-1]),Z[0][:,-1].argmax(-1)==y).round(3))
for k,p in P.items():print(f'{k:32s} Korean acc {(p.argmax(-1)==y).mean():.3f} NLL {nll(p,y).mean():.4f} ECE {ece(p,p.argmax(-1)==y):.3f}')
r=np.random.default_rng(0);B=r.integers(0,n,(2000,n))
for a,b in[('temperature, English','[ref] temperature, Korean labels')]+[('NEW LAYER',k) for k in P if k not in('NEW LAYER',)]:
    d=nll(P[a],y)-nll(P[b],y);print(f' {a} minus {b}: {d.mean():.4f}',np.percentile(d[B].mean(1),[2.5,97.5]).round(4))
