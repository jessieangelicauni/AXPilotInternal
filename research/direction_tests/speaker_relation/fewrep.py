import pickle,numpy as np,glob
O=sum([pickle.load(open(f,'rb')) for f in sorted(glob.glob('/tmp/sc/few_*.pkl'))],[]);NAM=['layer','endings','words','counts','words+counts'];n=410
def M(k,ms):
    s=np.zeros(n);c=np.zeros(n)
    for a,m,te,ok in O:
        if a==k and m in ms:s[te]+=ok;c[te]+=1
    return s,c
for ms in((32,),(64,),(128,),(32,64,128),(300,),('long',)):
    V={k:M(k,ms) for k in NAM};print(ms,{k:round(v[0].sum()/v[1].sum(),3) for k,v in V.items()})
    if ms in((32,64,128),('long',)):
        r=np.random.default_rng(0);B=r.integers(0,n,(2000,n));a=V['layer']
        for k in NAM[1:]:
            b=V[k];d=a[0][B].sum(1)/a[1][B].sum(1)-b[0][B].sum(1)/b[1][B].sum(1);print('   layer minus',k,(a[0].sum()/a[1].sum()-b[0].sum()/b[1].sum()).round(3),np.percentile(d,[2.5,97.5]).round(3))
