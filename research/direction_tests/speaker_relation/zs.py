import sys,time,random,torch,pickle,re,numpy as np,pyarrow.parquet as pq
from transformers import AutoTokenizer,AutoModelForCausalLM
Q,out,lim,lg=sys.argv[1],sys.argv[2],float(sys.argv[3]),sys.argv[4];torch.set_num_threads(2)
tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();lab=[tk.encode(x,add_special_tokens=False)[0] for x in '123']
G=['A>B','A=B','A<B'];D=[(i,d) for i,d in enumerate(pq.read_table(f'/tmp/sc/d/{lg}.parquet').to_pylist()) if d['hierarchy_gold'] in G and 60<len(d['dialogue'])<900];random.Random(0).shuffle(D)
P={'ko':"다음 대화를 읽고, A와 B의 사회적 위아래 관계를 고르세요.\n\n{x}\n\n1. A가 B보다 윗사람이다\n2. A와 B는 대등하다\n3. B가 A보다 윗사람이다\n\n번호 하나로만 답하세요.",'en':"Read the dialogue and choose the social hierarchy between A and B.\n\n{x}\n\n1. A has higher status than B\n2. A and B are equals\n3. B has higher status than A\n\nAnswer with one number only."}[lg]
sw=lambda t:re.sub(r'(?m)^(\[?)([AB])(\]?\s*:)',lambda m:m[1]+('B' if m[2]=='A' else 'A')+m[3],t)
R=[];t0=time.time()
with torch.inference_mode():
    for i,d in D:
        if time.time()-t0>lim:break
        z=[]
        for t in(d['dialogue'],sw(d['dialogue'])):
            s=tk.apply_chat_template([{'role':'user','content':P.format(x=t)}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            z.append(M(input_ids=tk(s,return_tensors='pt',add_special_tokens=False).input_ids,use_cache=False,logits_to_keep=1).logits[0,-1,lab].float().log_softmax(-1).numpy())
        R.append((i,G.index(d['hierarchy_gold']),z[0],z[1]));pickle.dump(R,open(out,'wb'))
g=np.array([r[1] for r in R]);a=np.array([r[2] for r in R]);b=np.array([r[3] for r in R])[:,::-1];f=lambda z:[round((z.argmax(-1)[g==k]==k).mean(),2) for k in range(3)]
print(Q,lg,len(R),'acc',(a.argmax(-1)==g).mean().round(3),f(a),'swapped',(b.argmax(-1)==g).mean().round(3),f(b),'same answer after swap',(a.argmax(-1)==b.argmax(-1)).mean().round(3),'averaged',((a+b).argmax(-1)==g).mean().round(3),f(a+b))
