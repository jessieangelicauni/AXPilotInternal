import sys,os,time,torch,numpy as np,json,random,gc
sys.path.insert(0,'/home/user/axpilotinternal/scripts')
import run_korean_student as S,run_content_readout as C
from transformers import AutoTokenizer,AutoModelForCausalLM
path,name,cut,th=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);out=f'/tmp/om/op_{name}';os.makedirs(out,exist_ok=True);torch.set_num_threads(th)
tk=AutoTokenizer.from_pretrained(path);items=[]
for t in('copa','hellaswag'):
    for sp,n in(('train',250),('validation',150)):
        R=[S.convert(t,json.loads(l)) for l in open(f'/tmp/kb/{t}-{sp}.jsonl',encoding='utf-8')];random.Random(7).shuffle(R)
        items+=[(t,sp,r) for r in [r for r in R if len(r[0])<700][:n]]
rows,ends=[],[]
for _,_,(text,ask,opts,_) in items:
    r=C.encode(tk,text,ask,opts);e=list(r.ends)
    rows.append(r);ends.append(e)
print(repr(tk.decode(rows[0])),[repr(tk.decode(rows[0][:e+1])[-12:]) for e in ends[0]],flush=True)
json.dump([(t,s,r[3],len(r[2])) for t,s,r in items],open('/tmp/om/op_items_tmp.json','w'))
order=sorted(range(len(rows)),key=lambda i:len(rows[i]));G=[order[k:k+8] for k in range(0,len(order),8)]
todo=[g for g in range(len(G)) if not os.path.exists(f'{out}/{g}.npz')]
from transformers import AutoConfig
cf=AutoConfig.from_pretrained(path);tc=cf.get_text_config();tc.num_hidden_layers=cut;tc.layer_types=(tc.layer_types or [])[:cut] or None
m=AutoModelForCausalLM.from_pretrained(path,config=cf,dtype=torch.bfloat16).model;m=getattr(m,'language_model',m);m.eval();m.layers=m.layers[:cut];m.config.num_hidden_layers=cut;gc.collect()
for l in m.layers:l.float()
m.norm.float();m.rotary_emb.float();m.embed_tokens.register_forward_hook(lambda a,b,o:o.float())
H=[];[l.register_forward_hook(lambda mod,i,o:H.append((o[0] if isinstance(o,tuple) else o).float())) for l in m.layers]
t0=time.time()
for g in todo:
    r=[rows[i] for i in G[g]];L=max(map(len,r));H.clear();ids=torch.zeros(len(r),L,dtype=torch.long)
    for j,x in enumerate(r):ids[j,:len(x)]=torch.tensor(x)
    with torch.no_grad():m(input_ids=ids,use_cache=False)
    X=np.full((len(r),4,len(H),H[0].shape[-1]),np.nan,np.float32);last=np.zeros((len(r),len(H),H[0].shape[-1]),np.float32)
    for j,i in enumerate(G[g]):
        for l,h in enumerate(H):
            last[j,l]=h[j,len(rows[i])-1]
            for q,e in enumerate(ends[i]):X[j,q,l]=h[j,e]
    np.savez(f'{out}/{g}.npz',i=np.array(G[g]),h=X,last=last)
print('done',round(time.time()-t0))
