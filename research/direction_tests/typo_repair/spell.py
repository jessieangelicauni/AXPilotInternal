import sys,random,pickle,re;sys.path.insert(0,'/tmp/ty/s')
from noise import *
from collections import Counter,defaultdict
import pyarrow.parquet as pq
L=Counter()
for i in (0,1,2):L+=pickle.load(open(f'/tmp/ty/lex{i}.pkl','rb'))
SP={'ㄳ':'ㄱㅅ','ㄵ':'ㄴㅈ','ㄶ':'ㄴㅎ','ㄺ':'ㄹㄱ','ㄻ':'ㄹㅁ','ㄼ':'ㄹㅂ','ㄽ':'ㄹㅅ','ㄾ':'ㄹㅌ','ㄿ':'ㄹㅍ','ㅀ':'ㄹㅎ','ㅄ':'ㅂㅅ','ㅘ':'ㅗㅏ','ㅙ':'ㅗㅐ','ㅚ':'ㅗㅣ','ㅝ':'ㅜㅓ','ㅞ':'ㅜㅔ','ㅟ':'ㅜㅣ','ㅢ':'ㅡㅣ'}
def keys(w):
    o=''
    for c in w:
        if '가'<=c<='힣': a,b,d=dec(c);t=[CHO[a],JUNG[b]]+([JONG[d]] if d else [])
        else:t=[c]
        o+=''.join(SP.get(x,x) for x in t)
    return o
dl=defaultdict(list)          # one-deletion index gives edit distance <=1 plus swaps
for w,c in L.items():
    k=keys(w)
    for s in {k}|{k[:i]+k[i+1:] for i in range(len(k))}: dl[s].append(w)
print('lexicon',len(L))
D=pq.read_table('/tmp/ty/d/copa.parquet').to_pylist();rng=random.Random(3);S=defaultdict(Counter);ex=[]
for d in D[:1200]:
    for f in(d['premise'],d['alternative_1'],d['alternative_2']):
        for w in re.findall(r'[가-힣]+',f):
            if len(w)<2: continue
            k=rng.choice(['sub','jong','trans','rep']);y=typo(w,rng,k)
            if y==w: continue
            q=keys(y);cs={v for s in {q}|{q[:i]+q[i+1:] for i in range(len(q))} for v in dl.get(s,())}-{y}
            r=sorted(cs,key=lambda v:-L[v]);t=S[k];t['n']+=1;t['looks real']+=y in L;t['truth in lexicon']+=w in L;t['truth in cand']+=w in cs;t['top1 freq']+=bool(r) and r[0]==w;t['top5']+=w in r[:5];t['cands']+=len(cs)
for k,t in S.items(): print(k,{a:round(b/t['n'],3) if a!='n' else b for a,b in t.items()})
