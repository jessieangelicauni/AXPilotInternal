import sys,time,pickle,re,torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
sh,lim,out=int(sys.argv[1]),float(sys.argv[2]),sys.argv[3];torch.set_num_threads(2);Q='/tmp/q';tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();lab=[tk.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
I=pickle.load(open('/tmp/cal/I3.pkl','rb'))[sh::2];P="다음 질문에 맞는 답을 하나 고르세요.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\n기호 하나로만 답하세요."
G=None
def mk(L):
    def h(mod,args,kw):
        if G is None or G[0]!=L:return
        x=args[0] if args else kw['hidden_states'];g=G[1];n=int(g.max())+1;w=torch.zeros(n,x.shape[1],dtype=torch.float32);w[g,torch.arange(len(g))]=1;w/=w.sum(1,keepdim=True)
        st['x']=(w@x[0].float()).to(x.dtype)[None];st['last']=torch.tensor([int((g==i).nonzero().max()) for i in range(n)])
    return h
st={}
import types
base=M.model
def fwd(ids,L=None,g=None):
    n=ids.shape[1];pos=torch.arange(n)[None];h=base.embed_tokens(ids);pe=base.rotary_emb(h,pos[None].expand(3,-1,-1)) if ROT3 else base.rotary_emb(h,pos)
    for i,l in enumerate(base.layers):
        if i==L:
            m=int(g.max())+1;w=torch.zeros(m,n);w[g,torch.arange(n)]=1;w/=w.sum(1,keepdim=True);h=(w@h[0].float()).to(h.dtype)[None];last=torch.tensor([int((g==j).nonzero().max()) for j in range(m)]);pos=pos[:,last];pe=tuple(p[...,last,:] for p in pe)
        r=l(h,position_embeddings=pe,attention_mask=None,position_ids=pos);h=r[0] if isinstance(r,tuple) else r
    return M.lm_head(base.norm(h)[:,-1:])[0,-1,lab].float().numpy()
ROT3=False;R=[];t0=time.time()
with torch.inference_mode():
    for i,s,a,q in I:
        if time.time()-t0>lim:break
        body='\n'.join(P.split('\n')[2:-2]).format(*q);t=tk.apply_chat_template([{'role':'user','content':P.format(*q)}],tokenize=False,add_generation_prompt=True,enable_thinking=False);b=t.index(body);e=b+len(body);z=tk(t,add_special_tokens=False,return_offsets_mapping=True);ids=torch.tensor(z.input_ids)[None]
        inn=[j for j,(u,v) in enumerate(z.offset_mapping) if u>=b-1 and v<=e and v>u]
        if ids.shape[1]>400 or not inn:continue
        if not R:
            f=M(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1,lab].float().numpy()
            for ROT3 in(False,True):
                try:c=fwd(ids);print('check',ROT3,f,c,flush=True)
                except Exception as x:print('bad',ROT3,repr(x)[:150],flush=True);continue
                if np.abs(f-c).max()<.6:break
        w=[];cur=-1;pw=None
        words=[(m.start()+b,m.end()+b) for m in re.finditer(r'\S+',body)];key=[]
        for j in inn:
            u,v=z.offset_mapping[j];c=next((k for k,(p,r) in enumerate(words) if p<v and r>u and (v-1)<r+0 and (t[u:v].strip())),None);key.append(c if c is not None else ('x',j))
        grp=[0]
        for k in range(1,len(key)):grp.append(grp[-1]+(key[k]!=key[k-1]))
        m=grp[-1]+1;ev=[int(k*m/len(inn)) for k in range(len(inn))];n=ids.shape[1]
        def full(gr):return torch.tensor(list(range(inn[0]))+[inn[0]+x for x in gr]+[inn[0]+m+x for x in range(n-inn[-1]-1)])
        assert inn==list(range(inn[0],inn[-1]+1))
        r=[fwd(ids)]
        for L in(4,8):r+=[fwd(ids,L,full(grp)),fwd(ids,L,full(ev))]
        R.append((i,a,np.array(r),len(inn),m));pickle.dump(R,open(out,'wb'))
