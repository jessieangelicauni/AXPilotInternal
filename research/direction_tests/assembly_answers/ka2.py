import re,sys,pandas as pd,numpy as np
from math import sqrt
src=open('/tmp/chk/echo2.py').read(); g0=src.index('k=Kiwi'); g1=src.index('Q=list(')
from kiwipiepy import Kiwi
exec(src[g0:g1])
t=sys.argv[1]; P=pd.read_pickle(f'/tmp/kh/p{t}.pkl'); P=P[P.q.str.contains('안|않')&(P.rest.str.len()>2)].copy(); P['term']=t
P['no']=P.a.str.startswith('아'); Q=list(k.tokenize(P.q.str[-120:].tolist())); A_=list(k.tokenize(P.rest.str[:80].tolist())); rows=[]
BAD=re.compile(r'없|모르|아니|만큼|싶|면|수 |적이|더라도|어도|아도|지만|는데|은데|ㄴ데|한데|인데')
for p,q,a in zip(P.itertuples(),Q,A_):
    q=list(q);a=list(a);pq,pa=preds(q),preds(a)
    if not pq or not pa: continue
    i,l,nf=pq[-1]
    if nf not in('short','long'): continue
    tail=q[i+1:]
    if any(B(z) in('NNG','NNB','NP','VCP','VCN','MM','VV') or (B(z)=='EC' and z.form not in('지','어','아','고')) or B(z)=='ETM' for z in tail): continue
    ai,al,an=pa[0]
    if al!=l or an=='multi': continue
    c=p.rest.strip()
    if len(c)>40 or BAD.search(c) or not re.search(r'[.!]$',c) or c.endswith('?'): continue
    neg=bool(re.search(r'안|않|못',c))
    if neg!=(an!='pos') or len(pa)>1: continue
    form='안' if nf=='short' else ('-진 않' if re.search(r'(?:진|지는|지도|지가)\s?(?:않|안)[^지]*\?$',p.q) else '-지 않')
    rows.append((t,form,p.no,not neg,l,p.q,p.full,c,p.conf,p.sp))
R=pd.DataFrame(rows,columns='term neg_form no did lem q full c conf sp'.split()).drop_duplicates(['q','full']); R.to_pickle(f'/tmp/kh/r{t}.pkl')
