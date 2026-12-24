import sys,time,random,torch,pickle,re,numpy as np,pyarrow.parquet as pq
sys.path.insert(0,'/tmp/ty/s')
from noise import noise
from transformers import AutoTokenizer,AutoModelForCausalLM
Q,out,lim=sys.argv[1],sys.argv[2],float(sys.argv[3]);torch.set_num_threads(int(sys.argv[4]));sh,ns=int(sys.argv[5]),int(sys.argv[6])
tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.float32 if 'q2' not in Q else torch.bfloat16).eval();LY=M.model.layers;nL=len(LY)
Ls=[0,1,3,5,8,11,15] ; lab=[tk.encode(x,add_special_tokens=False)[0] for x in 'AB']
D=pq.read_table('/tmp/ty/d/copa.parquet').to_pylist();random.Random(0).shuffle(D);D=D[sh::ns]
T="다음 문장의 {q}로 더 알맞은 것을 고르세요.\n\n문장: {p}\nA. {a}\nB. {b}\n\n기호 하나로만 답하세요."
def enc(d,rng):
    f=[d['premise'],d['alternative_1'],d['alternative_2']]
    if rng: f=[noise(x,.4,rng) for x in f]
    s=tk.apply_chat_template([{'role':'user','content':T.format(q=d['question'],p=f[0],a=f[1],b=f[2])}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    e=tk(s,return_offsets_mapping=True,add_special_tokens=False);W=[(m.start(),m.end(),m[0]) for m in re.finditer(r'\S+',s)]
    last=[];j=0
    for a,b,w in W:
        while j+1<len(e.offset_mapping) and e.offset_mapping[j+1][0]<b: j+=1
        last.append(j)
    return torch.tensor([e.input_ids]),W,last
R=[];t0=time.time()
with torch.inference_mode():
    for n,d in enumerate(D):
        if time.time()-t0>lim: break
        rng=random.Random(n*97+sh);x,W,l=enc(d,None);y,V,m=enc(d,rng)
        C=[(l[i],m[i]) for i in range(len(W)) if W[i][2]!=V[i][2]]
        if len(W)!=len(V) or not C: continue
        a=torch.tensor([c[0] for c in C]);b=torch.tensor([c[1] for c in C])
        o=M(input_ids=x,output_hidden_states=True,use_cache=False,logits_to_keep=1);hs=o.hidden_states
        H=[]
        for r,L in enumerate(Ls):
            def f(mod,i,ou,r=r,L=L):
                h=(ou[0] if isinstance(ou,tuple) else ou).clone();h[r+1,b]=hs[L+1][0,a].to(h.dtype);return (h,)+tuple(ou[1:]) if isinstance(ou,tuple) else h
            H.append(LY[L].register_forward_hook(f))
        z=M(input_ids=y.expand(len(Ls)+1,-1),use_cache=False,logits_to_keep=1).logits[:,-1,lab].float()
        for h in H:h.remove()
        R.append((d['label'],(o.logits[0,-1,lab].float()).log_softmax(-1).numpy(),z.log_softmax(-1).numpy(),len(x[0]),len(y[0])))
pickle.dump(R,open(out,'wb'));print(len(R),time.time()-t0)
