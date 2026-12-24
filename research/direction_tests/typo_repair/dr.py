import pickle,numpy as np
R=[r for i in(0,1) for r in pickle.load(open(f'/tmp/ty/dn{i}.pkl','rb'))];g=np.array([r[0] for r in R]);P=np.array([r[1] for r in R]).clip(1e-6);print(len(g))
for i,k in enumerate(['clean','typo','freq','lm hard','soft']):print(k,'acc',(P[:,i].argmax(-1)==g).mean().round(3),'NLL',-np.log(P[range(len(g)),i,g]).mean().round(3),'KL from clean',(P[:,0]*np.log(P[:,0]/P[:,i])).sum(-1).mean().round(4))
