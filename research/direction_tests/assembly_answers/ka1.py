import sys,re,pyarrow.parquet as pq,pandas as pd
t=sys.argv[1]; f=pq.ParquetFile(f'/tmp/kh/t{t}.parquet')
if t=='22': print(f.schema.names)
cols=[c for c in('conf_num','turn_seq','speaker_name','role','speech_date') if c in f.schema.names]; tc='text_spoken' if 'text_spoken' in f.schema.names else next(c for c in f.schema.names if c.startswith('text') or 'spoken' in c)
A=re.compile(r'^\s*(예|네|응|아니요|아니오|아닙니다|아니에요|아뇨|아니)(?=[\s,.…]|$)[\s,.…]*(.*)$',re.S); P=[];n=nq=0;prev=None
for b in f.iter_batches(200000,columns=cols+[tc]):
    d=b.to_pydict()
    for c,s,sp,x in zip(d['conf_num'],d['turn_seq'],d['speaker_name'],d[tc]):
        n+=1; x=x or ''
        if prev and prev[0]==c and prev[1]!=sp and prev[2]:
            m=A.match(x)
            if m: P.append((c,s,prev[2],m[1],re.split(r'(?<=[.!?])\s+',m[2].strip())[0][:200],x[:200],sp))
        q=re.split(r'(?<=[.!?…])\s+',x.strip()[-300:])[-1]; q=q if q.endswith('?') else None; nq+=q is not None; prev=(c,sp,q)
D=pd.DataFrame(P,columns='conf seq q a rest full sp'.split()); D.to_pickle(f'/tmp/kh/p{t}.pkl')
print(t,tc,'turns',n,'questions',nq,'pairs',len(D),D.a.value_counts().to_dict(),'neg',D.q.str.contains('안|않').sum())
