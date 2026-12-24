import sys,io,contextlib,pickle,re,numpy as np,pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
l=int(sys.argv[1]);R=sum([pickle.load(open(f'/tmp/sc/f{i}.pkl','rb')) for i in(0,1)],[]);g=np.array([r[1] for r in R]);F=np.stack([r[2] for r in R]);D=pq.read_table('/tmp/sc/d/ko.parquet').to_pylist()
hon=re.compile(r'(요|니다|니까|시오|세요|죠|십시오)$')
def num(t):
    c={'A':[0,0],'B':[0,0]}
    for m in re.finditer(r'(?m)^\[?([AB])\]?\s*:(.*)$',t):
        for s in re.split(r'[.?!~…,\n]+',re.sub(r'\(.*?\)','',m[2])):
            if s.strip():c[m[1]][bool(hon.search(s.strip()))]+=1
    p=[(c[k][1]+.5)/(sum(c[k])+1) for k in'AB'];return [p[0],p[1],p[0]*p[1]]
N=np.array([num(D[r[0]]['dialogue']) for r in R]);sN=N[:,[1,0,2]];a,b=F[:,l,0],F[:,l,1];X=np.hstack([a,b]);Y=np.hstack([b,a]);O={k:[] for k in('counts only','model only','model+counts')}
for sd in range(4):
    P={k:np.zeros(len(g),int) for k in O}
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=sd).split(X,g):
        gg=np.r_[g[tr],2-g[tr]];s=StandardScaler().fit(np.vstack([X[tr],Y[tr]]));pc=PCA(100,svd_solver='randomized',random_state=0,whiten=True).fit(s.transform(np.vstack([X[tr],Y[tr]])));f=lambda V:pc.transform(s.transform(V))
        s2=StandardScaler().fit(np.vstack([N[tr],sN[tr]]));A=np.vstack([f(X[tr]),f(Y[tr])]);B=s2.transform(np.vstack([N[tr],sN[tr]]));u,v=f(X[te]),s2.transform(N[te])
        P['counts only'][te]=LogisticRegression().fit(B,gg).predict(v)
        P['model only'][te]=LogisticRegression(C=3e-3,max_iter=300).fit(A,gg).predict(u)
        P['model+counts'][te]=LogisticRegression(C=3e-3,max_iter=300).fit(np.hstack([A,B*5]),gg).predict(np.hstack([u,v*5]))
    for k in O:O[k].append(P[k]==g)
M={k:np.mean(v,0) for k,v in O.items()};r=np.random.default_rng(0);d=M['model+counts']-M['counts only'];bs=[d[r.integers(0,len(d),len(d))].mean() for _ in range(2000)]
print('layer index',l,{k:round(v.mean(),3) for k,v in M.items()},'combined minus counts',d.mean().round(3),np.percentile(bs,[2.5,97.5]).round(3))
