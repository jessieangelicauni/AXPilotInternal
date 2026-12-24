import pickle,unicodedata,random,collections as c
from kiwipiepy import Kiwi
C=[r for i in range(3) for r in pickle.load(open(f'/tmp/hj/c{i}.pkl','rb'))]
V=str.maketrans('国学会発戦図数体単対実経済権気伝帰万当','國學會發戰圖數體單對實經濟權氣傳歸萬當')
C=[(a,t,h,unicodedata.normalize('NFKC',z).translate(V),l,r) for a,t,h,z,p,l,r in C]
art=c.defaultdict(lambda:c.defaultdict(set))
for a,t,h,z,l,r in C: art[h][z].add(a)
k=Kiwi(num_workers=4)
H=[h for h in art if sum(len(s)>=4 for s in art[h].values())>=2]
print('homographs any',len(H))
G=set()
for h,o in zip(H,k.analyze(iter(H),top_n=1)):
    if len(o[0][0])==1 and o[0][0][0].tag=='NNG': G.add(h)
print('common noun homographs',len(G))
inv={h:sorted([(len(s),z) for z,s in art[h].items() if len(s)>=4],reverse=True)[:5] for h in G}
seen=set();D=[]
for a,t,h,z,l,r in C:
    if h in G and (a,h) not in seen and any(z==q for _,q in inv[h]) and len(l)+len(r)>=80 and not any('\u4e00'<=ch<='\u9fff' for ch in l[-40:]+r[:40]):
        seen.add((a,h)); D.append(dict(a=a,t=t,h=h,z=z,l=l,r=r,c=[q for _,q in inv[h]],top=z==inv[h][0][1]))
print('cases',len(D),'most-frequent acc',sum(d['top'] for d in D)/len(D),'words',len({d['h'] for d in D}))
pickle.dump(D,open('/tmp/hj/D.pkl','wb'))
random.seed(1)
for h in random.sample(sorted(G),35): print(h,inv[h][:3],end=' | ')
for d in random.sample(D,8): print('\n',d['h'],d['z'],d['c'],d['l'][-60:],'[]',d['r'][:50])
