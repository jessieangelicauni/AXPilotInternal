import re,numpy as np,pyarrow.parquet as pq
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack
G=['A>B','A=B','A<B'];D=[d for d in pq.read_table('/tmp/sc/d/ko.parquet').to_pylist() if d['hierarchy_gold'] in G and 60<len(d['dialogue'])<900]
hon=re.compile(r'(요|니다|니까|시오|세요|죠|십시오)$');X=[];T=[]
for d in D:
    c={'A':[0,0],'B':[0,0]};tx={'A':'','B':''}
    for m in re.finditer(r'(?m)^\[?([AB])\]?\s*:(.*)$',d['dialogue']):
        t=re.sub(r'\(.*?\)','',m[2]);tx[m[1]]+=' '+t
        for s in re.split(r'[.?!~…,\n]+',t):
            s=s.strip()
            if s:c[m[1]][bool(hon.search(s))]+=1
    p=[(c[k][1]+.5)/(sum(c[k])+1) for k in'AB'];X.append([p[0],p[1],p[0]-p[1],p[0]*p[1]]);T.append((tx['A'],tx['B']))
X=np.array(X);g=np.array([G.index(d['hierarchy_gold']) for d in D]);d=X[:,2]
r=np.where(d>.3,2,np.where(d<-.3,0,1));print(len(D),Counter(g),'fixed rule',(r==g).mean().round(3),[round((r[g==k]==k).mean(),2) for k in range(3)])
p=cross_val_predict(LogisticRegression(max_iter=1000),X,g,cv=5);print('4 numbers, 5-fold',(p==g).mean().round(3),[round((p[g==k]==k).mean(),2) for k in range(3)])
v=TfidfVectorizer(analyzer='char',ngram_range=(1,3),max_features=30000).fit([t for u in T for t in u]);Z=hstack([v.transform([t[0] for t in T]),v.transform([t[1] for t in T]),X*3]).tocsr();p=cross_val_predict(LogisticRegression(max_iter=2000,C=10),Z,g,cv=5);print('text+numbers',(p==g).mean().round(3))
