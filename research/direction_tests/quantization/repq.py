import pickle,sys,numpy as np
D=[pickle.load(open(f,'rb')) for f in sys.argv[1:]];y=np.concatenate([d[0] for d in D]);Z=np.concatenate([d[1] for d in D],1);Z=Z.reshape(Z.shape[0],-1,2,4);p=Z.argmax(-1);n=len(y);B=np.random.default_rng(0).integers(0,n,(4000,n));c=lambda d:(d.mean().round(3),np.percentile(d[B].mean(1),[2.5,97.5]).round(3));ok=(p==y[None,:,None])*1.
print('n',n,'16 bit acc en/ko',ok[0].mean(0).round(3))
for j,b in enumerate((4,3)[:Z.shape[0]-1],1):
    f=(p[j]!=p[0])*1.;d=ok[0]-ok[j];print(b,'bit acc en/ko',ok[j].mean(0).round(3),'changed en/ko',f.mean(0).round(3),'ko-en changed',*c(f[:,1]-f[:,0]),'| accuracy lost en',*c(d[:,0]),'ko',*c(d[:,1]),'ko-en',*c(d[:,1]-d[:,0]))
