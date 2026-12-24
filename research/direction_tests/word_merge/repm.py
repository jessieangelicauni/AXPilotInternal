import pickle,sys,numpy as np
R=sum([pickle.load(open(f,'rb')) for f in sys.argv[1:]],[]);y=np.array([r[1] for r in R]);Z=np.stack([r[2] for r in R]);n=len(y);N=['NONE','WORD L4','EVEN L4','WORD L8','EVEN L8'];NL=[]
for j in range(5):
    b=None
    for T in np.exp(np.linspace(-1,2.5,60)):
        p=Z[:,j]/T;l=np.log(np.exp(p-p.max(1,keepdims=True)).sum(1))-(p[np.arange(n),y]-p.max(1));b=l if b is None or l.mean()<b.mean() else b
    NL.append(b)
NL=np.array(NL);ok=(Z.argmax(-1)==y[:,None])*1.;B=np.random.default_rng(0).integers(0,n,(4000,n));c=lambda d:(d.mean().round(3),np.percentile(d[B].mean(1),[2.5,97.5]).round(3));print('n',n,'vectors kept',round(sum(r[4] for r in R)/sum(r[3] for r in R),3))
for j in range(5):print(N[j],'acc',ok[:,j].mean().round(3),'nll',NL[j].mean().round(3),'| acc vs NONE',*c(ok[:,j]-ok[:,0]),'| same answer as NONE',(Z[:,j].argmax(1)==Z[:,0].argmax(1)).mean().round(3))
for a,b in((1,2),(3,4)):print(N[a],'nll gain over',N[b],*c(NL[b]-NL[a]),'acc',*c(ok[:,a]-ok[:,b]))
