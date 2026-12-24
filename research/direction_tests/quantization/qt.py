import sys,time,pickle,torch,numpy as np,torch.nn as nn
from transformers import AutoTokenizer,AutoModelForCausalLM
sh,out=int(sys.argv[1]),sys.argv[2];torch.set_num_threads(2);Q='/tmp/q';tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();lab=[tk.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
I=pickle.load(open('/tmp/cal/I.pkl','rb'))[600+sh::2];P={'en':"Answer the question by choosing one option.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\nReply with one letter only.",'ko':"다음 질문에 맞는 답을 하나 고르세요.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\n기호 하나로만 답하세요."}
W={n:m.weight.data.clone() for n,m in M.named_modules() if isinstance(m,nn.Linear) and 'lm_head' not in n}
def setq(b):
    for n,m in M.named_modules():
        if n in W:
            w=W[n].float()
            if b<16:
                r,c=w.shape;g=128 if c%128==0 else c;x=w.view(r,-1,g);s=x.abs().amax(-1,keepdim=True)/(2**(b-1)-1);x=(x/s.clamp_min(1e-9)).round().clamp(-2**(b-1),2**(b-1)-1)*s;w=x.view(r,c)
            m.weight.data.copy_(w.to(m.weight.dtype))
X=[(tk(tk.apply_chat_template([{'role':'user','content':P[l].format(*(e if l=='en' else k))}],tokenize=False,add_generation_prompt=True,enable_thinking=False),add_special_tokens=False,return_tensors='pt').input_ids) for i,s,a,e,k in I[:140] for l in('en','ko')]
R=[]
with torch.inference_mode():
    for b in(16,4,3):
        setq(b);R.append([M(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1,lab].float().numpy() for x in X]);pickle.dump(([int(o[2]) for o in I[:140]],np.array(R)),open(out,'wb'))
