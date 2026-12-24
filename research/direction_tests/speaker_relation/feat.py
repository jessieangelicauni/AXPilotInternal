import sys,time,random,torch,pickle,re,numpy as np,pyarrow.parquet as pq
from transformers import AutoTokenizer,AutoModelForCausalLM
Q,out,sh=sys.argv[1],sys.argv[2],int(sys.argv[3]);torch.set_num_threads(2);tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();G=['A>B','A=B','A<B']
D=[(i,d) for i,d in enumerate(pq.read_table('/tmp/sc/d/ko.parquet').to_pylist()) if d['hierarchy_gold'] in G and 60<len(d['dialogue'])<900][sh::2]
R=[];t0=time.time()
with torch.inference_mode():
    for i,d in D:
        if time.time()-t0>500:break
        t=d['dialogue']+'\n';e=tk(t,return_offsets_mapping=True,add_special_tokens=False);o=np.array(e.offset_mapping)
        S={'A':[],'B':[]}
        for m in re.finditer(r'(?m)^\[?([AB])\]?\s*:(.*)$',t):S[m[1]]+=[k for k in range(len(o)) if o[k][0]>=m.start(2) and o[k][1]<=m.end(2)+1]
        if not S['A'] or not S['B']:continue
        h=M(input_ids=torch.tensor([e.input_ids]),output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
        R.append((i,G.index(d['hierarchy_gold']),np.stack([np.stack([h[L][0,S['A']].float().mean(0),h[L][0,S['B']].float().mean(0),h[L][0,-1].float()]) for L in(4,8,12,16,20)]).astype('f4')))
pickle.dump(R,open(out,'wb'));print(len(R),time.time()-t0)
