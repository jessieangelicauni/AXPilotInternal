import re,glob
import numpy as np
P={}
for f in glob.glob('pr_all_cuts.log'):
    for l in open(f):
        m=re.match(r'(\S+) (\d+) ([\d.]+) ([\d.]+) \[',l)
        if m:P[m[1],int(m[2])]=(float(m[3]),float(m[4]))
L={('0.8B',16):24.49,('0.8B',20):29.58,('0.8B',24):36.26,('2B',12):19.69,('2B',16):25.69,('2B',20):31.04,('2B',24):38.09,('4B',8):15.99,('4B',12):24.88,('4B',16):33.64}
A={('0.8B',16):75.2,('0.8B',20):75.7,('0.8B',24):78.1,('2B',12):78.4,('2B',16):84.6,('2B',20):85.5,('2B',24):86.0,('4B',8):43.4,('4B',12):52.7,('4B',16):91.3}
W={'0.8B':20.75,'2B':57.22,'4B':111.56};D={'0.8B':24,'2B':24,'4B':32}
fit={s:np.polyfit(*zip(*[(k[1],v) for k,v in L.items() if k[0]==s]),1) for s in W}
def picks(C,lat):
    last=None
    for b in np.arange(14,42,.1):
        c=[k for k in C if lat(k)<=b]
        if not c:continue
        pr=tuple(max(c,key=lambda k:(P[k][j],-lat(k))) for j in(0,1))
        h=[k for k in c if 2*k[1]>=D[k[0]]];h=max(h,key=lambda k:W[k[0]]*k[1]) if h else None
        best=max((A[k] for k in c if k in A),default=0)
        r=(pr,h)
        if r!=last:
            lose=lambda k:round(best-A[k],1) if k in A else '?'
            print(f'from {b:.1f} ms: probe {pr[0]} loses {lose(pr[0])} | at cut {pr[1]} loses {lose(pr[1])} | half rule {h} loses {lose(h)}','DIFFER' if h and pr[0]!=h else '')
            last=r
print('trained ten');picks(list(A),lambda k:L[k]);print('all 25');picks(list(P),lambda k:L.get(k,np.polyval(fit[k[0]],k[1])))
