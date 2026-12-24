# generic: model dir, tag, shard, jobs; saves centred option scores of the last layer only
import sys,time,pickle,json,torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
Q,tag,sh,lim=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]);jobs=sys.argv[5].split(',');torch.set_num_threads(2);tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();lab=[tk.encode(x,add_special_tokens=False)[-1] for x in 'ABCD'];t0=time.time()
P={'en':"Answer the question by choosing one option.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\nReply with one letter only.",'ko':"다음 질문에 맞는 답을 하나 고르세요.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}\n\n기호 하나로만 답하세요."};G='/tmp/cal/'
L=lambda f:pickle.load(open(G+f,'rb'));done={r[0] for i in(0,1) for r in L(f'r{i}.pkl')}
A=[o for o in L('I.pkl') if o[0] in done];S={'fit_en':[(o[0],o[2],'en',o[3]) for o in A],'fit_ko':[(o[0],o[2],'ko',o[4]) for o in A],'new_ko':[(o[0],o[2],'ko',o[3]) for o in L('I3.pkl')]}
for l,f in(('en','eng_Latn'),('ko','kor_Hang')):
    B={(r['link'],r['question_number']):r for r in map(json.loads,open(G+f'd/{f}.jsonl'))};K=sorted(B);import random;random.Random(3).shuffle(K);S['bel_'+l]=[(k,int(B[k]['correct_answer_num'])-1,l,(B[k]['flores_passage']+'\n\n'+B[k]['question'],*[B[k][f'mc_answer{j}'] for j in(1,2,3,4)])) for k in K[:400]]
out=f'{G}g_{tag}_{sh}.pkl'
try:R=pickle.load(open(out,'rb'))
except Exception:R={}
with torch.inference_mode():
    for j in jobs:
        for n,(i,a,l,q) in enumerate(S[j][sh::2]):
            if (j,i) in R:continue
            if time.time()-t0>lim:break
            s=tk.apply_chat_template([{'role':'user','content':P[l].format(*q)}],tokenize=False,add_generation_prompt=True,enable_thinking=False);z=M(input_ids=tk(s,return_tensors='pt',add_special_tokens=False).input_ids,use_cache=False,logits_to_keep=1).logits[0,-1].float();R[j,i]=(a,z[lab].numpy(),float(z.softmax(-1)[lab].sum()))
            if n%50==0:pickle.dump(R,open(out,'wb'))
        pickle.dump(R,open(out,'wb'));print(j,sum(k[0]==j for k in R),time.time()-t0,flush=True)
