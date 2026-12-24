import sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('/tmp/ty/s/spell.py').read().split("D=pq.read")[0])
import torch,time,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
sh=int(sys.argv[1]);torch.set_num_threads(2);tk=AutoTokenizer.from_pretrained('/tmp/q');M=AutoModelForCausalLM.from_pretrained('/tmp/q',dtype=torch.float32).eval()
D=pq.read_table('/tmp/ty/d/copa.parquet').to_pylist();random.Random(0).shuffle(D);D=D[76:][sh::2]
@torch.inference_mode()
def lp(t):
    x=tk('\n'+t,return_tensors='pt').input_ids;z=M(input_ids=x,use_cache=False).logits[0,:-1].float().log_softmax(-1);return float(z.gather(1,x[0,1:,None]).sum())
O=[];t0=time.time();st=Counter()
for n,d in enumerate(D):
    if time.time()-t0>200: break
    rng=random.Random(n*31+sh);it=dict(label=d['label'],q=d['question'],clean=[],typo=[],freq=[],lm=[],samp=[[] for _ in range(6)])
    for f in(d['premise'],d['alternative_1'],d['alternative_2']):
        W=f.split(' ');Y=[typo(w,rng) if rng.random()<.4 else w for w in W];P={}
        for i,(w,y) in enumerate(zip(W,Y)):
            if w==y: continue
            a=re.match(r'^(.*?)([.,!?"\']*)$',y);q=keys(a[1]);cs={v for s in {q}|{q[:j]+q[j+1:] for j in range(len(q))} for v in dl.get(s,())}-{a[1]}
            P[i]=[c+a[2] for c in sorted(cs,key=lambda v:-L[v])[:5]] or [y]
        B=[P[i][0] if i in P else y for i,y in enumerate(Y)];X=list(B);PR={}
        for i,c in P.items():
            s=np.array([lp(' '.join(X[:i]+[v]+X[i+1:])) for v in c]) if len(c)>1 else np.zeros(1)
            p=np.exp(s-s.max());p/=p.sum();PR[i]=p;X[i]=c[int(p.argmax())];st['n']+=1;st['freq']+=c[0]==W[i];st['lm']+=X[i]==W[i];st['cover']+=W[i] in c
            st['conf']+=p.max()
        r=np.random.default_rng(n)
        for S in it['samp']:
            Z=list(X)
            for i,p in PR.items(): Z[i]=P[i][r.choice(len(p),p=p)]
            S.append(' '.join(Z))
        for k,v in(('clean',W),('typo',Y),('freq',B),('lm',X)): it[k].append(' '.join(v))
    O.append(it)
pickle.dump(O,open(f'/tmp/ty/po{sh}.pkl','wb'));print(len(O),{k:round(v/st['n'],3) for k,v in st.items()},st['n'])
