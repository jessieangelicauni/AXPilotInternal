# long-negation cells + frozen-feature head check (Korean only)
import sys,re,torch,numpy as np,pandas as pd
from transformers import AutoTokenizer,AutoModelForCausalLM
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
Q=sys.argv[1]; torch.set_num_threads(int(sys.argv[2])); tk=AutoTokenizer.from_pretrained(Q); M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval()
src=open('/tmp/chk/ans.py').read(); E=eval(re.search(r'^E=(\[.*\])$',src,re.M).group(1))
ST=dict(갔='가',먹었='먹',읽었='읽',냈='내',샀='사',잠갔='잠그',썼='쓰',봤='보',적었='적',닫았='닫',만났='만나',받았='받',탔='타',들었='듣',마셨='마시',지웠='지우',지켰='지키',바꿨='바꾸')
rows=[]
for i,(a,s,_,_) in enumerate(E):
    q=dict(pos=f'{a} {s}어?',neg=f'{a} 안 {s}어?',long=f'{a} {ST[s]}지 않았어?')
    for k,v in q.items():
        for r,rt in (('yes','응.'),('no','아니.')):
            for o in (0,1):
                x=[f'B는 {a} {s}다.',f'B는 {a} 안 {s}다.'][::-1 if o else 1]
                rows.append((i,k,r,o,f'다음 대화를 읽고 사실에 맞는 것을 고르세요.\n\nA: {v}\nB: {rt}\n\nA. {x[0]}\nB. {x[1]}\n\n기호 하나로만 답하세요.'))
D=pd.DataFrame(rows,columns='i k r o u'.split())
T=[tk(tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False).input_ids for u in D.u]
A,B=[tk.encode(l,add_special_tokens=False)[0] for l in 'AB']; m=np.zeros(len(T)); H=[None]*len(T); by={}
for k,t in enumerate(T): by.setdefault(len(t),[]).append(k)
with torch.inference_mode():
    for L,ks in by.items():
        for j in range(0,len(ks),16):
            b=ks[j:j+16]; o=M(input_ids=torch.tensor([T[k] for k in b]),logits_to_keep=1,output_hidden_states=True)
            z=o.logits[:,-1].float(); m[b]=(z[:,A]-z[:,B]).numpy(); n=len(o.hidden_states)
            h=torch.stack([o.hidden_states[int(n*f)][:,-1].float() for f in (.5,.75)]+[o.hidden_states[-1][:,-1].float()],1).numpy()
            for u,k in enumerate(b): H[k]=h[u]
D['did']=np.where(D.o==0,m,-m); g=D.groupby(['k','r','i']).did.mean().reset_index(); print(Q); print(g.groupby(['k','r']).did.agg(says_did=lambda v:(v>0).mean(),margin='mean').round(3))
X=np.stack(H); K=D[D.k!='long']; ix=K.index.values; did=((K.k=='pos')==(K.r=='yes')).values.astype(int)
y=np.where(K.o==0,did,1-did); held=((K.k=='neg')&(K.r=='no')).values
for l,nm in enumerate(('mid','3/4','last')):
    for mode in ('all four cells trained','neg+no never trained'):
        s=np.zeros(len(K))
        for f in range(6):
            te=(K.i%6==f).values; tr=~te&(~held if 'never' in mode else True)
            c=make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=2000)).fit(X[ix[tr],l],y[tr]); s[te]=c.predict(X[ix[te],l])==y[te]
        print(nm,mode,{f'{a}+{b}':round(s[((K.k==a)&(K.r==b)).values].mean(),2) for a in('pos','neg') for b in('yes','no')})
