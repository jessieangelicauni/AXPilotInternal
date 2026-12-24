import sys;src=open('/tmp/sc/s/form2.py').read();sys.argv=[sys.argv[0],'1']+sys.argv[1:];exec(src[:src.index("H={k:[]")].replace('def fit(tied,x,sp,mk,y,te,wd=.05)','def fit(tied,x,sp,mk,y,te,wd=.05)'))
import warnings;warnings.filterwarnings('ignore')
job=sys.argv[2];a,b=F[:,2,0],F[:,2,1];X=np.hstack([a,b]);Y=np.hstack([b,a]);NAM=['layer','endings','words','counts','words+counts'];cnt=np.array([len(r[2]) for r in R])
def scale(tr):
    Z=np.concatenate([R[i][3][1] for i in tr]);s=StandardScaler().fit(Z);pc=PCA(100,svd_solver='randomized',random_state=0,whiten=True).fit(s.transform(Z));x=torch.zeros(n,mx,100)
    for i,r in enumerate(R):x[i,:len(r[2])]=torch.tensor(pc.transform(s.transform(r[3][1]))*.3,dtype=torch.float32)
    W=np.vstack([X[tr],Y[tr]]);s=StandardScaler().fit(W);q=PCA(100,svd_solver='randomized',random_state=0,whiten=True).fit(s.transform(W));s2=StandardScaler().fit(np.vstack([N[tr],sN[tr]]))
    f=lambda V:q.transform(s.transform(V));return x,f(X),f(Y),s2.transform(N),s2.transform(sN)
def run(k,h,E,tr,te):
    x,wa,wb,ca,cb=E
    if k in('layer','endings'):return fit(k=='layer',x[tr],S[tr],K[tr],torch.tensor(g[tr]),(x[te],S[te],K[te]),wd=h)
    A,B={'words':(wa,wb),'counts':(ca,cb),'words+counts':(np.hstack([wa,ca*5]),np.hstack([wb,cb*5]))}[k]
    return LogisticRegression(C=h,max_iter=200).fit(np.vstack([A[tr],B[tr]]),np.r_[g[tr],2-g[tr]]).predict(A[te])
HP={'layer':(.005,.02,.08,.3),'endings':(.005,.02,.08,.3),'words':(3e-4,3e-3,.03,.3),'counts':(.03,.3,3,30),'words+counts':(3e-4,3e-3,.03,.3)}
def tuned(k,E,tr,te,sd):
    best=(-1,None);sp=list(StratifiedKFold(4,shuffle=True,random_state=sd).split(tr,g[tr]))
    for h in HP[k]:
        v=np.mean([(run(k,h,E,tr[i],tr[j])==g[tr[j]]).mean() for i,j in sp])
        if v>best[0]:best=(v,h)
    return run(k,best[1],E,tr,te)
O=[]
if job=='long':
    med=np.median(cnt);tr=np.where(cnt<=med)[0];te=np.where(cnt>med)[0];E=scale(tr)
    for k in NAM:
        for sd in range(5):O.append((k,'long',te,tuned(k,E,tr,te,sd)==g[te]))
else:
    for sd in range(int(job),20,4):
        r=np.random.default_rng(sd);p=r.permutation(n);te,po=p[:110],p[110:];E=scale(po)
        for m in(32,64,128,300):
            tr=po[:m]
            for k in NAM:O.append((k,m,te,tuned(k,E,tr,te,sd)==g[te]))
pickle.dump(O,open(f'/tmp/sc/few_{job}.pkl','wb'))
