import sys,pickle,re,numpy as np,torch,torch.nn as nn,torch.nn.functional as Fn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
import pyarrow.parquet as pq
torch.set_num_threads(1);li=int(sys.argv[1]);R=sum([pickle.load(open(f'/tmp/sc/u{i}.pkl','rb')) for i in(0,1)],[]);old={r[0]:r[2] for i in(0,1) for r in pickle.load(open(f'/tmp/sc/f{i}.pkl','rb'))}
R=[r for r in R if r[0] in old];g=np.array([r[1] for r in R]);n=len(R);F=np.stack([old[r[0]] for r in R]);D=pq.read_table('/tmp/sc/d/ko.parquet').to_pylist()
src=open('/tmp/sc/s/combo.py').read();exec(src[src.index('hon=re'):src.index('N=np.array')])
N=np.array([num(D[r[0]]['dialogue']) for r in R]);sN=N[:,[1,0,2]]
mx=max(len(r[2]) for r in R)
class Led(nn.Module):
    def __init__(s,tied):
        super().__init__();s.t=tied;s.g=nn.Linear(100,1);s.m=nn.Linear(100,1);s.o=nn.Linear(200,3);[nn.init.zeros_(p) for p in s.parameters()]
    def forward(s,x,sp,mk):
        c=mk.sum(1).clamp(min=1)
        if s.t:
            d=(sp*mk*s.g(x)[...,0]).sum(1)/c.sqrt();t=Fn.softplus((mk*s.m(x)[...,0]).sum(1)/c);return torch.stack([d-t,0*d,-d-t],1)
        A=mk*(sp>0);B=mk*(sp<0);return s.o(torch.cat([(x*A[...,None]).sum(1)/A.sum(1).clamp(min=1)[:,None],(x*B[...,None]).sum(1)/B.sum(1).clamp(min=1)[:,None]],1))
def fit(tied,x,sp,mk,y,te,wd=.05):
    if not tied: x,sp,mk,y=torch.cat([x,x]),torch.cat([sp,-sp]),torch.cat([mk,mk]),torch.cat([y,2-y])
    M=Led(tied);o=torch.optim.LBFGS(M.parameters(),max_iter=60,line_search_fn='strong_wolfe')
    def c():
        o.zero_grad();l=Fn.cross_entropy(M(x,sp,mk),y)+wd*sum((p**2).sum() for k,p in M.named_parameters() if 'weight' in k);l.backward();return l
    o.step(c)
    with torch.no_grad(): return M(*te).argmax(1).numpy()
S=torch.zeros(n,mx);K=torch.zeros(n,mx)
for i,r in enumerate(R):S[i,:len(r[2])]=torch.tensor(r[2]);K[i,:len(r[2])]=1
H={k:[] for k in('new layer','ordinary, same endings','ordinary + counts','counts')}
a,b=F[:,{0:1,1:2,2:4}[li],0],F[:,{0:1,1:2,2:4}[li],1];X=np.hstack([a,b]);Y=np.hstack([b,a])
for sd in range(4):
    P={k:np.zeros(n,int) for k in H}
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=sd).split(g,g):
        Z=np.concatenate([R[i][3][li] for i in tr]);s=StandardScaler().fit(Z);pc=PCA(100,svd_solver='randomized',random_state=0,whiten=True).fit(s.transform(Z));x=torch.zeros(n,mx,100)
        for i,r in enumerate(R):x[i,:len(r[2])]=torch.tensor(pc.transform(s.transform(r[3][li]))/10,dtype=torch.float32)*3
        T=lambda q:(x[q],S[q],K[q])
        P['new layer'][te]=fit(True,*T(tr),torch.tensor(g[tr]),T(te));P['ordinary, same endings'][te]=fit(False,*T(tr),torch.tensor(g[tr]),T(te))
        gg=np.r_[g[tr],2-g[tr]];W=np.vstack([X[tr],Y[tr]]);s=StandardScaler().fit(W);q=PCA(100,svd_solver='randomized',random_state=0,whiten=True).fit(s.transform(W));f=lambda V:q.transform(s.transform(V));B=np.vstack([N[tr],sN[tr]]);s2=StandardScaler().fit(B);B=s2.transform(B);v=s2.transform(N[te])
        P['ordinary + counts'][te]=LogisticRegression(C=3e-3,max_iter=300).fit(np.hstack([f(W),B*5]),gg).predict(np.hstack([f(X[te]),v*5]));P['counts'][te]=LogisticRegression().fit(B,gg).predict(v)
    for k in H:H[k].append(P[k]==g)
M={k:np.mean(v,0) for k,v in H.items()};r=np.random.default_rng(0)
print('n',n,'layer',(8,12,20)[li],{k:round(float(v.mean()),3) for k,v in M.items()})
for k in('ordinary, same endings','ordinary + counts'):
    d=M['new layer']-M[k];print('  new minus',k,round(float(d.mean()),3),np.percentile([d[r.integers(0,n,n)].mean() for _ in range(2000)],[2.5,97.5]).round(3))
