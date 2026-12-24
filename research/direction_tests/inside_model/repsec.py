import pickle,sys,numpy as np
R=sum([pickle.load(open(f,'rb')) for f in sys.argv[1:]],[]);y=np.array([r[1] for r in R]);Z=np.stack([r[2] for r in R]);n=len(y);N=['en BASE','en WARM','en REP','ko BASE','ko WARM','ko REP'];NL=[]
for j in range(6):
    b=None
    for T in np.exp(np.linspace(-1,2.5,60)):
        p=Z[:,j]/T;l=np.log(np.exp(p-p.max(1,keepdims=True)).sum(1))-(p[np.arange(n),y]-p.max(1));b=l if b is None or l.mean()<b.mean() else b
    NL.append(b)
NL=np.array(NL);ok=(Z.argmax(-1)==y[:,None])*1.;B=np.random.default_rng(0).integers(0,n,(4000,n));c=lambda d:(d.mean().round(3),np.percentile(d[B].mean(1),[2.5,97.5]).round(3));print('n',n)
for j in range(6):print(N[j],'acc',ok[:,j].mean().round(3),'nll',NL[j].mean().round(3))
for m,t in((1,'WARM'),(2,'REP')):
    e=NL[0]-NL[m];k=NL[3]-NL[3+m];print(t,'nll gain en',*c(e),'ko',*c(k),'ko-en',*c(k-e),'| acc gain en',*c(ok[:,m]-ok[:,0]),'ko',*c(ok[:,3+m]-ok[:,3]))
print('ko WARM minus REP nll (positive = WARM worse)',*c(NL[4]-NL[5]))
