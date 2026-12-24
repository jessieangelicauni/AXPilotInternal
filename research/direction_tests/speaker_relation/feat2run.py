import sys,time,random,torch,pickle,re,numpy as np,pyarrow.parquet as pq
from transformers import AutoTokenizer,AutoModelForCausalLM
Q,out,sh=sys.argv[1],sys.argv[2],int(sys.argv[3]);torch.set_num_threads(2);tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();G=['A>B','A=B','A<B']
D=[(i,d) for i,d in enumerate(pq.read_table('/tmp/sc/d/ko.parquet').to_pylist()) if d['hierarchy_gold'] in G and 60<len(d['dialogue'])<900][sh::2]
R=[];t0=time.time()
with torch.inference_mode():
    for i,d in D:
        if time.time()-t0>500:break
        t=d['dialogue']+'\n';e=tk(t,return_offsets_mapping=True,add_special_tokens=False);o=np.array(e.offset_mapping)
        U=[]
        for m in re.finditer(r'(?m)^\[?([AB])\]?\s*:(.*)$',t):
            for q in re.finditer(r'[^.?!~…,\n]+',re.sub(r'\(.*?\)',lambda z:','*len(z[0]),m[2])):
                w=q[0].rstrip()
                if not w.strip(): continue
                p=m.start(2)+q.start()+len(w)-1;k=[j for j in range(len(o)) if o[j][0]<=p<o[j][1]]
                if k:U.append((1 if m[1]=='A' else -1,k[-1]))
        if len({u[0] for u in U})<2:print('skip',i);continue
        h=M(input_ids=torch.tensor([e.input_ids]),output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
        K=[u[1] for u in U];R.append((i,G.index(d['hierarchy_gold']),np.array([u[0] for u in U]),np.stack([h[L][0,K].float().numpy() for L in(8,12,20)])))
pickle.dump(R,open(out,'wb'));print(len(R),time.time()-t0)
