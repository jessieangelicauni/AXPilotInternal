import pandas as pd,random,pickle
k=pd.read_csv('/tmp/cal/d/ko.csv');e=pd.read_parquet('/tmp/cal/d/en.parquet');print(k.columns.tolist(),len(k),len(e));L='ABCD'
same=(k.Subject.values==e.subject.values).mean();ans=(k.Answer.values==[L[a] for a in e.answer]).mean();print('row match',same,ans)
I=[i for i in range(len(k)) if k.Subject[i]==e.subject[i] and k.Answer[i]==L[e.answer[i]] and len(str(k.Question[i]))+sum(len(str(k[c][i])) for c in L)<330 and len(e.question[i])+sum(map(len,e.choices[i]))<600]
random.seed(0);random.shuffle(I);O=[(i,k.Subject[i],e.answer[i],(e.question[i],*e.choices[i]),(k.Question[i],*[str(k[c][i]) for c in L])) for i in I[:1200]];pickle.dump(O,open('/tmp/cal/I.pkl','wb'));print(len(I),O[0])
