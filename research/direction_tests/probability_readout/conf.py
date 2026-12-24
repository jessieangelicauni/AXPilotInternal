import pickle,sys,numpy as np
G=np.exp(np.linspace(-4,2,241));sm=lambda z:np.exp(z-z.max(-1,keepdims=True))/np.exp(z-z.max(-1,keepdims=True)).sum(-1,keepdims=True)
nll=lambda p,t:-np.log(p[np.arange(len(t)),t].clip(1e-9));Th=lambda z,t:G[np.argmin([nll(sm(z*g),t).mean() for g in G])];Ts=lambda z,q:G[np.argmin([-(q*np.log(sm(z*g).clip(1e-9))).sum(-1).mean() for g in G])]
def ece(p,y):
    ok=p.argmax(-1)==y;c=p.max(-1);b=np.minimum((c*10).astype(int),9);return sum(abs(c[b==k].mean()-ok[b==k].mean())*(b==k).mean() for k in range(10) if (b==k).any())
def rep(nm,fe,fk,y,new,ny,extra=''):
    te=Th(fe,y);tk=Ts(fk,sm(fe*te));tr=Th(fk,y);P={'untouched':sm(new),'T_en':sm(new*te),'question pairs':sm(new*tk),'ref Korean labels':sm(new*tr)};n=len(ny);B=np.random.default_rng(0).integers(0,n,(4000,n))
    print(f'## {nm} n={n} scales en {te:.3f} pairs {tk:.3f} ref {tr:.3f} {extra}')
    for k,p in P.items():print(f'  {k:18s} acc {(p.argmax(-1)==ny).mean():.3f} NLL {nll(p,ny).mean():.4f} ECE {ece(p,ny):.3f}')
    for k in('T_en','ref Korean labels'):
        d=nll(P['question pairs'],ny)-nll(P[k],ny);print('  pairs minus',k,d.mean().round(4),np.percentile(d[B].mean(1),[2.5,97.5]).round(4))
if __name__=='__main__':
    for tag in sys.argv[1:]:
        if tag=='q2':
            R=sum([pickle.load(open(f'/tmp/cal/r{i}.pkl','rb')) for i in(0,1)],[]);N=sum([pickle.load(open(f'/tmp/cal/k{i}.pkl','rb')) for i in(0,1)],[]);rep('Qwen3.5-2B fresh MMMLU',*[np.stack([r[3][l][0][-1] for r in R]).astype('f8') for l in(0,1)],np.array([r[2] for r in R]),np.stack([r[3][0][0][-1] for r in N]).astype('f8'),np.array([r[2] for r in N]))
        D={}
        for i in(0,1):
            try:D.update(pickle.load(open(f'/tmp/cal/g_{tag}_{i}.pkl','rb')))
            except Exception:pass
        if tag!='q2':
            K=sorted(k[1] for k in D if k[0]=='fit_en' and ('fit_ko',k[1]) in D);fe,fk=[np.stack([D[j,k][1] for k in K]).astype('f8') for j in('fit_en','fit_ko')];y=np.array([D['fit_en',k][0] for k in K]);W=sorted(k for k in D if k[0]=='new_ko')
            rep(tag+' fresh MMMLU',fe,fk,y,np.stack([D[k][1] for k in W]).astype('f8'),np.array([D[k][0] for k in W]),f'fit {len(K)} letters mass {np.mean([D[k][2] for k in W]):.2f} English acc {(fe.argmax(-1)==y).mean():.3f}')
        else:fe,fk=[np.stack([r[3][l][0][-1] for r in R]).astype('f8') for l in(0,1)];y=np.array([r[2] for r in R])
        W=sorted(k for k in D if k[0]=='bel_ko')
        if W:rep(tag+' Belebele, scales from MMLU',fe,fk,y,np.stack([D[k][1] for k in W]).astype('f8'),np.array([D[k][0] for k in W]))
