import sys,time,pickle,torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
sh=int(sys.argv[1]);torch.set_num_threads(2);Q='/tmp/q2';tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();lab=[tk.encode(x,add_special_tokens=False)[0] for x in 'ABCD'];R=[];t0=time.time()
P=("Answer the question by choosing one option.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\nReply with one letter only.","다음 질문에 맞는 답을 하나 고르세요.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\n기호 하나로만 답하세요.")
W=M.lm_head.weight[lab].float()
with torch.inference_mode():
    for n,(i,s,a,e,k) in enumerate(pickle.load(open('/tmp/cal/I.pkl','rb'))[sh::2]):
        if time.time()-t0>1500:break
        r=[]
        for p,q in zip(P,(e,k)):
            o=M(input_ids=tk(tk.apply_chat_template([{'role':'user','content':p.format(*q)}],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids,output_hidden_states=True,use_cache=False,logits_to_keep=1)
            H=torch.stack([h[0,-1] for h in o.hidden_states]);z=M.model.norm(H[:-1]).float()@W.T;r.append((np.vstack([z.numpy(),o.logits[0,-1,lab].float().numpy()]),H[[12,16,20,23]].float().numpy().astype('f2')))
        R.append((i,s,int(a),r))
        if n%25==0:pickle.dump(R,open(f'/tmp/cal/r{sh}.pkl','wb'))
pickle.dump(R,open(f'/tmp/cal/r{sh}.pkl','wb'))
