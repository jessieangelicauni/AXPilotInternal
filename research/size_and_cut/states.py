"""Last-token state after every layer. Resumable: python states.py /tmp/q4 4B 400"""
import sys,os,time,torch,numpy as np
sys.path.insert(0,'/home/user/axpilotinternal/scripts')
import run_korean_student as S, json, random
from transformers import AutoTokenizer,AutoModelForCausalLM
path,name,limit=sys.argv[1],sys.argv[2],float(sys.argv[3]);cut=int(sys.argv[4]) if len(sys.argv)>4 else 0
out=f'/tmp/om/ws_{name}';os.makedirs(out,exist_ok=True);torch.set_num_threads(4)
tk=AutoTokenizer.from_pretrained(path);items=[]
for t in('copa','hellaswag','wic','boolq'):
    for sp,n in(('train',250),('validation',150)):
        R=[S.convert(t,json.loads(l)) for l in open(f'/tmp/kb/{t}-{sp}.jsonl',encoding='utf-8')];random.Random(7).shuffle(R)
        R=[r for r in R if len(r[0])<700][:n];assert len(R)==n
        items+=[(t,sp,r) for r in R]
json.dump([(t,s,r[3]) for t,s,r in items],open('/tmp/om/ws_items.json','w'))
rows=[S.encode(tk,*r[:3]) for _,_,r in items]
order=sorted(range(len(rows)),key=lambda i:len(rows[i]));groups=[order[k:k+8] for k in range(0,len(order),8)]
todo=[g for g in range(len(groups)) if not os.path.exists(f'{out}/{g}.npz')]
print('left',len(todo),'of',len(groups),flush=True)
if todo:
    m=AutoModelForCausalLM.from_pretrained(path,dtype=torch.bfloat16).model;m=getattr(m,'language_model',m);m.eval()
    if cut:m.layers=m.layers[:cut];m.config.num_hidden_layers=cut
    import gc;gc.collect();m.float()
    H=[];[l.register_forward_hook(lambda mod,i,o:H.append((o[0] if isinstance(o,tuple) else o).float())) for l in m.layers]
    t0=time.time();random.Random(1).shuffle(todo)
    for n,g in enumerate(todo):
        if time.time()-t0>limit:break
        r=[rows[i] for i in groups[g]];L=max(map(len,r));H.clear()
        ids=torch.tensor([[tk.pad_token_id or 0]*(L-len(x))+x for x in r]);mask=torch.tensor([[0]*(L-len(x))+[1]*len(x) for x in r])
        with torch.no_grad():m(input_ids=ids,attention_mask=mask,use_cache=False)
        np.savez(f'{out}/{g}.npz',i=np.array(groups[g]),h=torch.stack([h[:,-1] for h in H],1).numpy().astype(np.float32))
    print('done now',n+1,round(time.time()-t0),'s',flush=True)
