import sys,pickle,torch,time,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
sh=int(sys.argv[1]);torch.set_num_threads(2);Q='/tmp/q2';tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();lab=[tk.encode(x,add_special_tokens=False)[0] for x in '01'];C={};t0=time.time()
@torch.inference_mode()
def f(c,x):
    if (c,x) not in C:
        u=f"맥락을 고려할 때 다음 댓글이 혐오 표현인지 판단하세요.\n\n맥락: {c}\n댓글: {x}\n\n혐오 표현이면 1, 아니면 0으로만 답하세요."
        o=M(input_ids=tk(tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids,output_hidden_states=True,use_cache=False,logits_to_keep=1)
        z=o.logits[0,-1,lab].float();C[c,x]=(np.stack([o.hidden_states[L][0,-1].float().numpy() for L in(12,16,20)]),float(z[1]-z[0]))
    return C[c,x]
E='(없음)'
for g in pickle.load(open('/tmp/kc/G.pkl','rb'))[sh::2]:
    if time.time()-t0>540:break
    for c,x,y,p in g:f(c,x);f(E,x);f(c,E)
f(E,E);pickle.dump(C,open(f'/tmp/kc/C{sh}.pkl','wb'));print(len(C),time.time()-t0)
