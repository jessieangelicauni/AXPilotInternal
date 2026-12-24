import sys,time,pickle,copy,torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
Q,sh,lim,out=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4];torch.set_num_threads(2);tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();ty=M.config.get_text_config().layer_types;lab=[tk.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
done={r[0] for i in(0,1) for r in pickle.load(open(f'/tmp/cal/r{i}.pkl','rb'))};I=[o for o in pickle.load(open('/tmp/cal/I.pkl','rb')) if o[0] in done][sh::2][300:]
H={'en':"Answer the question by choosing one option.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}",'ko':"다음 질문에 맞는 답을 하나 고르세요.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}"};SUF="\n\n기호 하나로만 답하세요."
def parts(l,q):
    s=tk.apply_chat_template([{'role':'user','content':H[l].format(*q)+SUF}],tokenize=False,add_generation_prompt=True,enable_thinking=False);i=s.rindex(SUF);return s[:i],s[i:]
ids=lambda s:tk(s,return_tensors='pt',add_special_tokens=False).input_ids
R=[];t0=time.time()
with torch.inference_mode():
    for i,s,a,e,k in I:
        if time.time()-t0>lim:break
        z=[];LN=[n for n in range(len(ty)) if ty[n]!='full_attention']
        for l,q in(('en',e),('ko',k)):
            p,suf=parts(l,q);x=ids(p);n=x.shape[1];y=ids(suf);b=ids("\n\n"+H[l].format(*q))
            c=DynamicCache(config=M.config);M.model(input_ids=x,cache=c,use_cache=True)
            w=DynamicCache(config=M.config)
            for j in LN:w.layers[j]=copy.deepcopy(c.layers[j])
            M.model(input_ids=x,cache=w,use_cache=True,position_ids=torch.arange(n)[None])
            r=copy.deepcopy(c);M.model(input_ids=b,cache=r,use_cache=True,position_ids=torch.arange(n,n+b.shape[1])[None])
            for cc,m in((c,n),(w,n),(r,n+b.shape[1])):z.append(M(input_ids=y,cache=cc,use_cache=True,position_ids=torch.arange(m,m+y.shape[1])[None],logits_to_keep=1).logits[0,-1,lab].float().numpy())
        if not R:
            v=M(input_ids=ids(p+"\n\n"+H['ko'].format(*k)+suf),use_cache=False,logits_to_keep=1).logits[0,-1,lab].float().numpy();print('check rep',z[5],v,flush=True)
        R.append((i,a,np.array(z)));pickle.dump(R,open(out,'wb'))
