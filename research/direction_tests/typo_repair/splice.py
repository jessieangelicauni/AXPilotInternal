import sys;src=open('/tmp/ty/s/patch.py').read().split("R=[];t0=")[0].replace("Ls=[0,1,3,5,8,11,15]","Ls=[0,3,7,11]");exec(src)
import copy
base=M.model;ct=list(M.config.get_text_config().layer_types)
def tail(h,L):
    base.layers=LY[L+1:];cfg=base.config;cfg.layer_types=ct[L+1:]+ct[:L+1]
    try: return M(inputs_embeds=h,use_cache=False,logits_to_keep=1).logits[0,-1,lab].float().log_softmax(-1).numpy()
    finally: base.layers=LY;cfg.layer_types=ct
def span(l): return [(l[i-1]+1 if i else 0,l[i]+1) for i in range(len(l))]
R=[];t0=time.time();chk=0
with torch.inference_mode():
    for n,d in enumerate(D):
        if time.time()-t0>lim: break
        rng=random.Random(n*97+sh);x,W,l=enc(d,None);y,V,m=enc(d,rng)
        if len(W)!=len(V) or all(a[2]==b[2] for a,b in zip(W,V)): continue
        a=M(input_ids=x,output_hidden_states=True,use_cache=False,logits_to_keep=1);b=M(input_ids=y,output_hidden_states=True,use_cache=False,logits_to_keep=1)
        c=a.logits[0,-1,lab].float().log_softmax(-1).numpy();z=[b.logits[0,-1,lab].float().log_softmax(-1).numpy()]
        if n==0: print('check',c,tail(a.hidden_states[4],3))
        A,B=span(l),span(m)
        for L in Ls:
            ha,hb=a.hidden_states[L+1][0],b.hidden_states[L+1][0]
            for k in('full','one','drop'):
                P=[]
                for i in range(len(W)):
                    if W[i][2]==V[i][2]: P.append(hb[slice(*B[i])])
                    else: P.append(ha[slice(*A[i])] if k=='full' else ha[l[i]:l[i]+1] if k=='one' else hb[m[i]:m[i]+1])
                P.append(hb[B[-1][1]:]);z.append(tail(torch.cat(P)[None],L))
        R.append((d['label'],c,np.array(z),len(x[0]),len(y[0])))
        pickle.dump(R,open(out,'wb'))
print(len(R),time.time()-t0)
