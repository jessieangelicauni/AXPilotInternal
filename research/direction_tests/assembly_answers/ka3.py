import pandas as pd
from math import sqrt
R=pd.concat([pd.read_pickle(f'/tmp/kh/r{t}.pkl') for t in('17','18','19','20','21','22')]).reset_index(drop=True)
def w(s,n,z=1.96):
    p=s/n;c=(p+z*z/2/n)/(1+z*z/n);h=z*sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);return f'{c-h:.3f}-{c+h:.3f}'
g=R.groupby(['neg_form','no']).agg(did=('did','sum'),n=('did','size'),meetings=('conf','nunique'),speakers=('sp','nunique')); g['rate']=(g.did/g.n).round(3); g['ci']=[w(a,b) for a,b in zip(g.did,g.n)]; print(g)
print(R.groupby(['term','neg_form','no']).did.agg(['size','mean']).round(2))
R.to_pickle('/tmp/kh/R.pkl')
import sys
if len(sys.argv)>1:
    for s,z in R.groupby(['neg_form','no','did']):
        print('##',s,len(z),z.lem.value_counts().head(5).to_dict()); [print('   ',x.q[-60:],'→',x.full[:50]) for x in z.sample(min(8,len(z)),random_state=2).itertuples()]
