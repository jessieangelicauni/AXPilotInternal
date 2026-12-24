import sys,pickle,numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
li=int(sys.argv[1]);G=pickle.load(open('/tmp/kc/G.pkl','rb'));C={**pickle.load(open('/tmp/kc/C0.pkl','rb')),**pickle.load(open('/tmp/kc/C1.pkl','rb'))};E='(없음)'
I=[(c,x,y,p,t+1) for g in G for t,(c,x,y,p) in enumerate(g)];n=len(I);y=np.array([i[2] for i in I]);t=np.array([i[4] for i in I]);posts=sorted({i[3] for i in I});p=np.array([posts.index(i[3]) for i in I])
h=lambda c,x:C[c,x][0][li]
J=np.array([h(i[0],i[1]) for i in I]);X=np.array([h(E,i[1]) for i in I]);K=np.array([h(i[0],E) for i in I]);O=h(E,E);F={'ordinary joint':J,'ordinary all four':np.hstack([J,X,K]),'interaction only':J-X-K+O,'comment alone':X,'context alone':K}
z=np.array([C[i[0],i[1]][1] for i in I]);ba=lambda pr,w=None:np.mean([(pr[(y==k)]==k).mean() for k in(0,1)])
S={k:[] for k in list(F)+['tfidf']};AU=lambda s:np.mean([(s[3*g]>s[3*g+1]) for g in range(n//3)]),lambda s:np.mean([(s[3*g]>s[3*g+2]) for g in range(n//3)])
for sd in range(4):
    r=np.random.default_rng(sd);f=r.permutation(len(posts))%5;fo=f[p];sc={k:np.zeros(n) for k in S}
    for q in range(5):
        tr,te=fo!=q,fo==q
        for k,V in F.items():
            s=StandardScaler().fit(V[tr]);pc=PCA(100,svd_solver='randomized',random_state=0,whiten=True).fit(s.transform(V[tr]));g=lambda W:pc.transform(s.transform(W));sc[k][te]=LogisticRegression(C=.01,class_weight='balanced',max_iter=300).fit(g(V[tr]),y[tr]).decision_function(g(V[te]))
        T=[TfidfVectorizer(analyzer='char',ngram_range=(1,3)).fit([I[i][j] for i in np.where(tr)[0]]) for j in(0,1)];Z=hstack([v.transform([i[j] for i in I]) for j,v in enumerate(T)]).tocsr();sc['tfidf'][te]=LogisticRegression(C=3,class_weight='balanced',max_iter=500).fit(Z[tr],y[tr]).decision_function(Z[te])
    for k in S:S[k].append(sc[k])
S['untrained 2B']=[z]
w=np.where(y==1,.5/(y==1).sum(),.5/(y==0).sum());print('layer',(12,16,20)[li],'items',n)
def line(k):
    v=S[k];ok=np.mean([(s>0)==y for s in v],0);return ok
for k in S: print(f'{k:20s} balanced acc {(line(k)*w).sum():.3f} recall {line(k)[y==1].mean():.2f} | same comment, right order {np.mean([AU[0](s) for s in S[k]]):.3f} | same context, right order {np.mean([AU[1](s) for s in S[k]]):.3f}')
r=np.random.default_rng(1);ix=[np.where(p==q)[0] for q in range(len(posts))]
def bal(ok,b):return (ok[b][y[b]==1].mean()+ok[b][y[b]==0].mean())/2
a=line('interaction only')
for k in('ordinary joint','ordinary all four','tfidf'):
    b=line(k);d=[(lambda q:bal(a,q)-bal(b,q))(np.concatenate([ix[j] for j in r.integers(0,len(ix),len(ix))])) for _ in range(1000)];print(' interaction minus',k,round((a*w).sum()-(b*w).sum(),3),np.percentile(d,[2.5,97.5]).round(3))
