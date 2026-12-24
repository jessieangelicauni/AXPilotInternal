import sys,time,pickle,copy,torch,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM,DynamicCache
Q,sh,lim,out=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4];torch.set_num_threads(2);tk=AutoTokenizer.from_pretrained(Q);M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval();ty=M.config.get_text_config().layer_types;lab=[tk.encode(x,add_special_tokens=False)[0] for x in 'ABCD']
done={r[0] for i in(0,1) for r in pickle.load(open(f'/tmp/cal/r{i}.pkl','rb'))};I=[o for o in pickle.load(open('/tmp/cal/I.pkl','rb')) if o[0] in done][sh::2][125:]
H={'en':"Answer the question by choosing one option.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}",'ko':"다음 질문에 맞는 답을 하나 고르세요.\n\n{}\nA. {}\nB. {}\nC. {}\nD. {}"};SUF="\n\n기호 하나로만 답하세요."
def parts(l,q):
    s=tk.apply_chat_template([{'role':'user','content':H[l].format(*q)+SUF}],tokenize=False,add_generation_prompt=True,enable_thinking=False);i=s.rindex(SUF);return s[:i],s[i:]
ids=lambda s:tk(s,return_tensors='pt',add_special_tokens=False).input_ids
R=[];t0=time.time();LN=[n for n in range(len(ty)) if ty[n]!='full_attention'];SM=0;cnt=0
def rs(c,n):
    d=c.layers[n].recurrent_states;return d[0]
def mk(ck,ce,mode):
    c=copy.deepcopy(ck)
    for n in LN:
        if mode=='KE':c.layers[n]=copy.deepcopy(ce.layers[n]);continue
        if mode=='KK':continue
        k=rs(ck,n).float();e=rs(ce,n).float()
        if mode=='NORM':z=k*(e.norm(dim=(-2,-1),keepdim=True)/k.norm(dim=(-2,-1),keepdim=True).clamp_min(1e-6))
        if mode=='SPEC':u,_,v=torch.linalg.svd(k,full_matrices=False);z=(u*torch.linalg.svdvals(e)[...,None,:])@v
        if mode=='OFF':z=k+SM[n]/cnt
        c.layers[n].recurrent_states[0]=z.to(rs(ck,n).dtype)
    return c
with torch.inference_mode():
    for i,s,a,e,k in I:
        if time.time()-t0>lim:break
        C={};L={}
        for l,q in(('E',e),('K',k)):
            p,suf=parts({'E':'en','K':'ko'}[l],q);x=ids(p);c=DynamicCache(config=M.config);M.model(input_ids=x,cache=c,use_cache=True);C[l]=c;L[l]=x.shape[1]
        if cnt<40:
            d={n:rs(C['E'],n).float()-rs(C['K'],n).float() for n in LN};SM=d if cnt==0 else {n:SM[n]+d[n] for n in LN};cnt+=1
            if cnt==1:print('check shape',rs(C['K'],0).shape,flush=True)
            continue
        z=[];y=ids(suf)
        for m in('KK','KE','NORM','SPEC','OFF'):
            z.append(M(input_ids=y,cache=mk(C['K'],C['E'],m),use_cache=True,position_ids=torch.arange(L['K'],L['K']+y.shape[1])[None],logits_to_keep=1).logits[0,-1,lab].float().numpy())
        g=[[f(rs(C[l],n).float()) for n in LN] for l in 'EK' for f in(lambda s:s.norm(dim=(-2,-1)).mean().item(),lambda s:(s.norm(dim=(-2,-1))**2/torch.linalg.matrix_norm(s,2)**2).mean().item())]
        R.append((i,a,np.array(z),np.array(g)));pickle.dump(R,open(out,'wb'))
