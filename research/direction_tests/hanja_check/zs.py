import sys,time,torch,pickle,random
from transformers import AutoTokenizer,AutoModelForCausalLM
Q,out,lim=sys.argv[1],sys.argv[2],float(sys.argv[3]);torch.set_num_threads(int(sys.argv[4]))
tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval()
E=pickle.load(open('/tmp/hj/E.pkl','rb'));A,B=[tk.encode(x,add_special_tokens=False)[0] for x in 'AB'];R=[];t0=time.time()
with torch.inference_mode():
    for i,d in enumerate(E):
        if time.time()-t0>lim: break
        m=0
        for o in(0,1):
            x=[d['z'],d['foil']][::-1 if o else 1]
            u=f"다음 글을 읽으세요.\n\n{d['l'][-120:]}[{d['h']}]{d['r'][:80]}\n\n글에서 [{d['h']}]의 뜻에 맞는 한자를 고르세요.\nA. {x[0]}\nB. {x[1]}\n\n기호 하나로만 답하세요."
            z=M(input_ids=tk(tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False),return_tensors='pt',add_special_tokens=False).input_ids,logits_to_keep=1,use_cache=False).logits[0,-1].float();s=float(z[A]-z[B]);m+=-s if o else s
        R.append((i,m>0,d['top'],m))
pickle.dump(R,open(out,'wb'));n=len(R);f=lambda S:(len(S),round(sum(r[1] for r in S)/max(1,len(S)),3))
print(Q,'all',f(R),'frequent',f([r for r in R if r[2]]),'rare',f([r for r in R if not r[2]]),round(time.time()-t0))
if 'q4' in Q:
    for r in R:
        if not r[1]: d=E[r[0]];print(d['h'],d['z'],'not',d['foil'],'|',(d['l'][-45:]+'[]'+d['r'][:35]).replace('\n',' '))
