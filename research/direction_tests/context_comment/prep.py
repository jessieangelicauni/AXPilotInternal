import csv,random,pickle
from collections import defaultdict,Counter
D=list(csv.DictReader(open('/home/user/eparkatgithub/kocoh/KOCOH_v.2.csv',encoding='utf-8-sig')));print(len(D),Counter((d['Type'],d['Hate speech']) for d in D))
T={k:[d for d in D if d['Type']==k] for k in'123'};t2=defaultdict(list);t3=defaultdict(list)
for d in T['2']:t2[(d['Set'],d['Comment'])].append(d)
for d in T['3']:t3[d['Context']].append(d)
A=[d for d in T['1'] if t2[(d['Set'],d['Comment'])] and t3[d['Context']] and d['Hate speech']=='1'];print('type1 with both partners',len(A),'posts',len({d['Context'] for d in A}))
random.seed(0);random.shuffle(A);G=[]
for d in A:
    b=[x for x in t2[(d['Set'],d['Comment'])] if x['Hate speech']=='0'];c=[x for x in t3[d['Context']] if x['Hate speech']=='0' and not x.get('u')]
    if b and c:
        c=random.choice(c);c['u']=1;G.append([(x['Context'],x['Comment'],int(x['Hate speech']),d['Context']) for x in(d,b[0],c)])
    if len(G)==200:break
pickle.dump(G,open('/tmp/kc/G.pkl','wb'));print('groups',len(G),'posts',len({g[0][3] for g in G}))
