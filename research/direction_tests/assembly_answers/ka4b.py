import re,pandas as pd
R=pd.read_pickle('/tmp/kh/R.pkl')
def last(q): return re.split(r'(?<=[.!?…])\s+',q)[-1]
R['lq']=R.q.map(last)
# drop A-not-A questions, wh-questions and clause-final fragments
alt=[bool(re.search(r'(\w{2,}?)\S*[,]?\s*안\s?\1',x)) or x.count(l[:-1] if len(l)>1 else l)>1 and '안 ' in x and ',' in x for x,l in zip(R.lq,R.lem)]
wh=R.lq.str.contains(r'왜|누가|어디|언제|어떻|얼마|무슨|무엇|뭐|몇|어느')
gen=R.lem.isin(['그렇','맞','이렇'])
print('dropped alternation',sum(alt),'wh',int((wh&~pd.Series(alt,index=R.index)).sum()),'generic verbs',int(gen.sum()))
S=R[~pd.Series(alt,index=R.index)&~wh]; S.to_pickle('/tmp/kh/S.pkl')
from ast import literal_eval
exec(open('/tmp/chk/ka3.py').read().split('def w')[1].join(['def w','']).split('g=R.groupby')[0].replace("import pandas as pd\n",'')) if 0 else None
from math import sqrt
def w(s,n,z=1.96):
    p=s/n;c=(p+z*z/2/n)/(1+z*z/n);h=z*sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);return f'{c-h:.2f}-{c+h:.2f}'
for nm,Z in(('all',S),('without 그렇다/맞다',S[~S.lem.isin(['그렇','맞','이렇'])])):
    g=Z.groupby(['neg_form','no']).agg(did=('did','sum'),n=('did','size'),meetings=('conf','nunique')); g['rate']=(g.did/g.n).round(3); g['ci']=[w(a,b) for a,b in zip(g.did,g.n)]; print(nm);print(g)
N=S[~S.lem.isin(['그렇','맞','이렇'])].copy(); N['q']=N.lq; N['full']=N.full; N.to_pickle('/tmp/dlg/natK6.pkl')
