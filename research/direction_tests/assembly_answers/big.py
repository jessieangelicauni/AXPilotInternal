import sys,time,torch,pandas as pd,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
Q,N,out,lim=sys.argv[1],int(sys.argv[2]),sys.argv[3],float(sys.argv[4]); torch.set_num_threads(int(sys.argv[5])); t0=time.time(); tk=AutoTokenizer.from_pretrained(Q); M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval()
D=pd.read_pickle('/tmp/kh/train.pkl'); D=D[D.lq.str.len()<70]; D['cell']=D.neg_form+np.where(D.no,'+아니','+예'); D=D.groupby('cell').head(N).copy(); D['r']=D.groupby('cell').cumcount(); D=D.sort_values('r')
A,B=[tk.encode(l,add_special_tokens=False)[0] for l in 'AB']; R=[]
with torch.inference_mode():
    for t in D.itertuples():
        if time.time()-t0>lim: break
        for k,ans in (('bare','아닙니다.' if t.no else '예.'),('full',('아닙니다, ' if t.no else '예, ')+t.c)):
            if k=='full' and t.r>=N//2: continue
            m=0
            for o in(0,1):
                x=[t.lem+'다',t.lem+'지 않다'][::-1 if o else 1]
                u=f'다음 대화를 읽고, B의 대답이 뜻하는 것을 고르세요.\n\nA: {t.lq}\nB: {ans}\n\nA. {x[0]}\nB. {x[1]}\n\n기호 하나로만 답하세요.'
                z=M(input_ids=tk(tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids,logits_to_keep=1,use_cache=False).logits[0,-1].float(); d=float(z[A]-z[B]); m+=-d if o else d
            R.append((t.cell,k,t.did,m>0))
R=pd.DataFrame(R,columns='cell kind did pred'.split()); R['ok']=R.did==R.pred; R.to_pickle(out); print(Q,round(time.time()-t0)); print(R.groupby(['kind','cell']).agg(n=('ok','size'),speaker_true=('did','mean'),model_true=('pred','mean'),acc=('ok','mean')).round(2))
