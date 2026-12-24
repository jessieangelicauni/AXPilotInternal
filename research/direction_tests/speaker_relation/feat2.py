import re
s=open('/tmp/sc/s/feat.py').read()
a=s.index("        S={'A'");b=s.index("pickle.dump(R")
s=s[:a]+'''        U=[]
        for m in re.finditer(r'(?m)^\\[?([AB])\\]?\\s*:(.*)$',t):
            for q in re.finditer(r'[^.?!~…,\\n]+',re.sub(r'\\(.*?\\)',lambda z:','*len(z[0]),m[2])):
                w=q[0].rstrip()
                if not w.strip(): continue
                p=m.start(2)+q.start()+len(w)-1;k=[j for j in range(len(o)) if o[j][0]<=p<o[j][1]]
                if k:U.append((1 if m[1]=='A' else -1,k[-1]))
        if len({u[0] for u in U})<2:print('skip',i);continue
        h=M(input_ids=torch.tensor([e.input_ids]),output_hidden_states=True,use_cache=False,logits_to_keep=1).hidden_states
        K=[u[1] for u in U];R.append((i,G.index(d['hierarchy_gold']),np.array([u[0] for u in U]),np.stack([h[L][0,K].float().numpy() for L in(8,12,20)])))
'''+s[b:]
open('/tmp/sc/s/feat2run.py','w').write(s)
