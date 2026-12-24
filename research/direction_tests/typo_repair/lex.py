import pyarrow.parquet as pq,re,sys,pickle
from collections import Counter
i,mx=sys.argv[1],int(sys.argv[2]);C=Counter();B=Counter()
for n,b in enumerate(pq.ParquetFile(f'/tmp/wk/{i}.parquet').iter_batches(1000,columns=['text'])):
    if n>=mx: break
    for x in b.column(0).to_pylist():
        w=re.findall(r'[가-힣]+',x);C.update(w)
pickle.dump(Counter({k:v for k,v in C.items() if v>1}),open(f'/tmp/ty/lex{i}.pkl','wb'))
