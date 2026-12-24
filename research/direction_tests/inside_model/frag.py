import pickle,re,numpy as np
from transformers import AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
tk=AutoTokenizer.from_pretrained('/tmp/q2');nt=lambda s:len(tk(s,add_special_tokens=False).input_ids);L=lambda f:pickle.load(open('/tmp/cal/'+f,'rb'))
T={o[0]:(o[3],o[4]) for o in L('I.pkl')};E2={o[0]:o[3] for o in L('I2.pkl')};K2={o[0]:o[3] for o in L('I3.pkl')};D=[]
for i in(0,1):
    for r in L(f'r{i}.pkl'):D.append((*T[r[0]],r[1],r[3][0][0][-1].argmax()==r[2],r[3][1][0][-1].argmax()==r[2]))
en={r[0]:r for i in(0,1) for r in L(f'x{i}.pkl')}
for i in(0,1):
    for r in L(f'k{i}.pkl'):D.append((E2[r[0]],K2[r[0]],r[1],en[r[0]][3][0][0][-1].argmax()==r[2],r[3][0][0][-1].argmax()==r[2]))
F=[]
for e,k,s,a,b in D:
    te,tq=' '.join(e),' '.join(k);h=re.findall(r'[가-힣]+',tq);F.append((nt(tq)/nt(te),np.mean([nt(' '+w) for w in h]) if h else 1,len(re.findall('[가-힣]',tq))/max(1,len(tq)),np.log(nt(te)),np.mean([bool(re.search(r'(은|는|이|가|을|를|에|의|로|와|과|도)$',w)) for w in h]) if h else 0))
F=np.array(F);a=np.array([d[3] for d in D]);b=np.array([d[4] for d in D]);print('n',len(D),'en',a.mean().round(3),'ko',b.mean().round(3),'mean token ratio',F[:,0].mean().round(2),'tokens per Korean word',F[:,1].mean().round(2))
N=['ko/en token ratio','tokens per Korean word','Hangul share','log English length','particle share'];m=a
for j,nm in enumerate(N):
    q=np.quantile(F[m,j],[1/3,2/3]);g=np.digitize(F[m,j],q);print(f'{nm:24s} Korean acc where English is right, low/mid/high third',[round(b[m][g==t].mean(),3) for t in range(3)],'| English acc by same thirds',[round(a[np.digitize(F[:,j],q)==t].mean(),3) for t in range(3)])
X=StandardScaler().fit_transform(F[m]);r=np.random.default_rng(0);W=[]
for _ in range(400):
    i=r.integers(0,m.sum(),m.sum());W.append(LogisticRegression(C=10).fit(X[i],b[m][i]).coef_[0])
for nm,lo,hi in zip(N,*np.percentile(W,[2.5,97.5],axis=0)):print(' logit effect per sd',nm,round(lo,2),round(hi,2))
