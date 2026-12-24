# keep only word-final tokens after layer L; compare with equal-count controls
import sys,re,torch,numpy as np,pandas as pd,time
from transformers import AutoTokenizer,AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask
Q,task,N,Ls=sys.argv[1],sys.argv[2],int(sys.argv[3]),[int(x) for x in sys.argv[4].split(',')]
torch.set_num_threads(int(sys.argv[5])); tk=AutoTokenizer.from_pretrained(Q); M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval()
T=M.model; layers=T.layers; nL=len(layers); LET='ABCD'
if task=='nsmc':
    d=pd.read_csv('/tmp/kd/nsmc_test.txt',sep='\t').dropna(); d=d[d.document.str.len()>40].sample(N,random_state=int(sys.argv[6]))
    I=[(t,'이 영화평의 감정은?',['긍정','부정'],0 if y else 1) for t,y in zip(d.document,d.label)]
elif task=='nli':
    d=pd.read_parquet('/tmp/kd/nli.parquet').sample(N,random_state=int(sys.argv[6]))
    I=[(p,f'위 글로 볼 때 다음 문장은? "{h}"',['참','알 수 없음','거짓'],int(y)) for p,h,y in zip(d.premise,d.hypothesis,d.label)]
else:
    d=pd.read_parquet('/tmp/kd/boolq.parquet').sample(N,random_state=int(sys.argv[6]))
    I=[(p[:700],q+'?',['아니요','예'],int(y)) for p,q,y in zip(d.paragraph,d.question,d.label)]
ids=[tk.encode(c,add_special_tokens=False)[0] for c in LET]
def run(h,pos,a,b):
    pe=T.rotary_emb(h,pos.view(1,1,-1).expand(3,1,-1)); m=create_causal_mask(config=T.config,inputs_embeds=h,attention_mask=None,cache=None,position_ids=pos[None])
    for i in range(a,b):
        h=layers[i](h,position_embeddings=pe,attention_mask=m if T.config.layer_types[i]=='full_attention' else None,position_ids=pos[None],cache=None,use_cache=False)
    return h
def read(h,k): return M.lm_head(T.norm(h[:,-1:]))[0,-1,ids[:k]].float().log_softmax(-1)
rng=np.random.default_rng(0); R=[]
with torch.inference_mode():
    for n,(t,q,op,y) in enumerate(I):
        body='\n'.join(f'{c}. {o}' for c,o in zip(LET,op))
        s=tk.apply_chat_template([{'role':'user','content':f'§§\n\n{q}\n{body}\n기호 하나로만 답하세요.'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        t=re.sub(r'\s+',' ',t).strip(); a=s.index('§§'); s=s.replace('§§',t); e=tk(s,return_offsets_mapping=True,add_special_tokens=False); x=torch.tensor([e.input_ids]); off=e.offset_mapping
        inT=[k for k,(u,v) in enumerate(off) if u>=a-1 and v<=a+len(t) and v>a]
        # word id of each text token = number of spaces before its last character
        wid={k:t[:off[k][1]-a].rstrip().count(' ') for k in inT}
        fin=[k for j,k in enumerate(inT) if j+1==len(inT) or wid[inT[j+1]]!=wid[k]]; fst=[k for j,k in enumerate(inT) if j==0 or wid[inT[j-1]]!=wid[k]]
        S=set(inT); rest=[k for k in range(len(off)) if k not in S]; m=len(fin); P=torch.arange(len(off))
        rnd=sorted(rng.choice(inT,m,replace=False)); uni=[inT[int(z)] for z in np.linspace(0,len(inT)-1,m).round()]
        nonf=[k for k in inT if k not in set(fin)]
        h=T.embed_tokens(x); full=None; done=0; H={}
        for L in Ls: h=run(h,P,done,L); done=L; H[L]=h
        full=read(run(h,P,done,nL),len(op)); base=dict(n=n,y=y,tok=len(inT),kept=m,total=len(off)); R.append(dict(base,L=0,arm='full',p=int(full.argmax()),kl=0.,lp=float(full[y])))
        for L in Ls:
            for arm,K in (('word-final',fin),('word-first',fst),('random',rnd),('uniform',uni),('word-mean',fin),('no-text',[])):
                hh=H[L]
                if arm=='word-mean':
                    hh=hh.clone(); 
                    for k in fin: g=[j for j in inT if wid[j]==wid[k]]; hh[0,k]=H[L][0,g].mean(0)
                keep=torch.tensor(sorted(rest+[int(z) for z in K])); o=read(run(hh[:,keep],P[keep],L,nL),len(op))
                R.append(dict(base,L=L,arm=arm,p=int(o.argmax()),kl=float((full.exp()*(full-o)).sum()),lp=float(o[y])))
D=pd.DataFrame(R); f=D[D.arm=='full'].set_index('n').p; D['agree']=D.p==D.n.map(f); D['acc']=D.p==D.y; D.to_pickle(f'/tmp/kd/{task}_{sys.argv[6]}.pkl')
print(task,Q,'kept',round(D.kept.sum()/D.tok.sum(),2)); print(D.groupby(['L','arm'])[['acc','agree','kl']].mean().round(3))
