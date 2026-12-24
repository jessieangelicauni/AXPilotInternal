import sys,pickle,torch,time,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
sh=int(sys.argv[1]);torch.set_num_threads(2);Q='/tmp/q2';tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();lab=[tk.encode(x,add_special_tokens=False)[0] for x in 'AB']
T="다음 문장의 {q}로 더 알맞은 것을 고르세요.\n\n문장: {p}\nA. {a}\nB. {b}\n\n기호 하나로만 답하세요."
@torch.inference_mode()
def f(it,t):
    s=tk.apply_chat_template([{'role':'user','content':T.format(q=it['q'],p=t[0],a=t[1],b=t[2])}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return M(input_ids=tk(s,return_tensors='pt',add_special_tokens=False).input_ids,use_cache=False,logits_to_keep=1).logits[0,-1,lab].float().softmax(-1).numpy()
R=[];t0=time.time()
for it in pickle.load(open(f'/tmp/ty/po{sh}.pkl','rb')):
    if time.time()-t0>200: break
    C={}
    def g(t):
        k=tuple(t)
        if k not in C:C[k]=f(it,t)
        return C[k]
    R.append((it['label'],[g(it[k]) for k in('clean','typo','freq','lm')]+[np.mean([g(s) for s in it['samp']],0)]))
pickle.dump(R,open(f'/tmp/ty/dn{sh}.pkl','wb'))
