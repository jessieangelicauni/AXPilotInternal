import torch,pickle,numpy as np
I,_=torch.load('/tmp/dn/F.pt',weights_only=False);y=np.array([i['label'] for i in I['real']]);no=np.array([i['no'] for i in I['real']]);A=['cancel','ordinary','learned','product'];B={a:np.mean([(o['real']>0)==y for o in pickle.load(open(f'/tmp/dn/o_{a}.pkl','rb'))],0) for a in A};B['hand rule']=(no==y).astype(float)
bal=lambda k,b:(k[b][y[b]==1].mean()+k[b][y[b]==0].mean())/2;al=np.arange(len(y));r=np.random.default_rng(0);bs=[r.integers(0,len(y),len(y)) for _ in range(2000)]
V=I['validation']
for a in B:
    s='' if a=='hand rule' else ' scripted talk, two negations %.3f'%np.mean([[(o['validation'][n]>0)==i['label'] for n,i in enumerate(V) if i['group']=='talk_composed'] for o in pickle.load(open(f'/tmp/dn/o_{a}.pkl','rb'))])
    print(f"{a:10s} real balanced {bal(B[a],al):.3f}  안+예 {B[a][~no].mean():.3f}  안+아니 {B[a][no].mean():.3f}{s}")
for a in list(B)[1:]:
    print(' cancel minus',a,round(bal(B['cancel'],al)-bal(B[a],al),3),np.percentile([bal(B['cancel'],b)-bal(B[a],b) for b in bs],[2.5,97.5]).round(3))
