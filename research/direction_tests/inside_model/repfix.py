import pickle,sys,numpy as np
R=sum([pickle.load(open(f,'rb')) for f in sys.argv[1:]],[]);y=np.array([r[1] for r in R]);Z=np.stack([r[2] for r in R]);n=len(y);N=['KK','KE','NORM','SPEC','OFF'];NL=[]
for j in range(5):
    best=None
    for T in np.exp(np.linspace(-1,2.5,60)):
        p=Z[:,j]/T;l=np.log(np.exp(p-p.max(1,keepdims=True)).sum(1))-(p[np.arange(n),y]-p.max(1))
        if best is None or l.mean()<best.mean():best=l
    NL.append(best)
NL=np.array(NL);ok=Z.argmax(-1)==y[:,None];B=np.random.default_rng(0).integers(0,n,(4000,n));print('n',n)
for j in range(5):
    d=NL[0]-NL[j];a=ok[:,j]*1.-ok[:,0];print(f'{N[j]:5s} acc {ok[:,j].mean():.3f} nll {NL[j].mean():.3f} | nll gain {d.mean():+.3f}',np.percentile(d[B].mean(1),[2.5,97.5]).round(3),'| acc gain',a.mean().round(3),np.percentile(a[B].mean(1),[2.5,97.5]).round(3))
g=np.stack([r[3] for r in R]).mean(0);print('norm ratio Ko/En by layer',(g[2]/g[0]).round(2));print('stable rank En',g[1].round(1));print('stable rank Ko',g[3].round(1))
