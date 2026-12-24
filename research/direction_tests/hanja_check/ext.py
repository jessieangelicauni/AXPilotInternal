import pyarrow.parquet as pq,re,sys,pickle
from collections import Counter
P=re.compile(r'(?<![가-힣])([가-힣]{2,4})\s?\(([\u4e00-\u9fff\uf900-\ufaff]{2,4})\)')
i=sys.argv[1];C=[];n=0
for b in pq.ParquetFile(f'/tmp/wk/{i}.parquet').iter_batches(2000,columns=['id','title','text']):
    for a,t,x in zip(*[b.column(j).to_pylist() for j in range(3)]):
        n+=1
        for m in P.finditer(x):
            if len(m[1])==len(m[2]): C.append((a,t,m[1],m[2],m.start(),x[max(0,m.start()-150):m.start()],x[m.end():m.end()+100]))
pickle.dump(C,open(f'/tmp/hj/c{i}.pkl','wb'));print(i,n,len(C))
