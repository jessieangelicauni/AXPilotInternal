import pickle,sys,numpy as np
R=[r for f in sys.argv[1:] for r in pickle.load(open(f,'rb'))]
g=np.array([r[0] for r in R]);c=np.array([r[1] for r in R]);z=np.array([r[2] for r in R]);kl=(np.exp(c)[:,None]*(c[:,None]-z)).sum(-1)
print('n',len(R),'tokens',np.mean([r[3] for r in R]).round(1),np.mean([r[4] for r in R]).round(1),'clean acc',(c.argmax(-1)==g).mean().round(3))
N=['typo',0,1,3,5,8,11,15] if z.shape[1]==8 else ['typo']+[f'L{L} {k}' for L in(0,3,7,11) for k in('full','one','drop')]
for i,L in enumerate(N): print(L,'acc',(z[:,i].argmax(-1)==g).mean().round(3),'agree',(z[:,i].argmax(-1)==c.argmax(-1)).mean().round(3),'KL',kl[:,i].mean().round(4))
