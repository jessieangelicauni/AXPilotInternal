import pickle,random,unicodedata,collections as c
W=c.defaultdict(set)
for l in open('/tmp/hj/hanja.txt'):
    p=l.split(':')
    if len(p)>1 and l[0]!='#': W[p[0]].add(unicodedata.normalize('NFKC',p[1]))
D=pickle.load(open('/tmp/hj/D.pkl','rb'));random.seed(0);O=[]
for d in D:
    q=[z for z in d['c'] if z in W[d['h']]]
    if d['z'] in q and len(q)>1:
        f=random.choice([z for z in q if z!=d['z']]); O.append(dict(d,c=q,foil=f,top=d['z']==q[0]))
print(len(O),len({d['h'] for d in O}),'majority',sum(d['top'] for d in O)/len(O))
random.shuffle(O);pickle.dump(O,open('/tmp/hj/O.pkl','wb'))
# balanced eval: one per (word,hanja), pair both senses
by=c.defaultdict(dict)
for d in O: by[d['h']].setdefault(d['z'],d)
E=[]
for h,m in by.items():
    if len(m)>1:
        a,b=random.sample(sorted(m),2); E+=[dict(m[a],foil=b),dict(m[b],foil=a)]
print('paired eval',len(E));pickle.dump(E,open('/tmp/hj/E.pkl','wb'))
