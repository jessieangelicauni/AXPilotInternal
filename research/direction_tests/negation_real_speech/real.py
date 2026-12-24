import sys,json,re,random,pickle,time,torch,pandas as pd,numpy as np
sys.path[:0]=['/tmp/dn/src','/tmp/dn/scripts']
from transformers import AutoTokenizer,AutoModelForCausalLM
from kiwipiepy import Kiwi
from korean_decision.cancellation import encode,TEST_EVENTS
from korean_decision.composition import make_items
from korean_decision.double_negation import EVENTS
c=json.load(open('/tmp/dn/configs/composition_dev2.json'));old=[e[1:] for e in EVENTS]
ev=dict(train=old[:20]+TEST_EVENTS[:15],validation=old[40:45]+TEST_EVENTS[30:35]);I={s:make_items(e,s,c['amounts'][s],f"4-{s}") for s,e in ev.items()}
d=pd.read_pickle('/tmp/kh/train.pkl');d=d[d.neg_form=='안'];d=pd.concat([d[d.no],d[~d.no].sample(178,random_state=0)]);k=Kiwi();T=[]
for r in d.itertuples():
    past=k.join([(r.lem,'VV'),('었','EP'),('습니까','EF')]);pre=f'질문: {past}?\n글: ';t=pre+f"A: {r.lq} B: {'아닙니다' if r.no else '예'}."
    T.append(dict(text=t,start=len(pre),spans=[],others=[],label=int(r.did),form='real',group='real',no=bool(r.no)))
I['real']=T;print({s:len(v) for s,v in I.items()},T[0]['text'],T[-1]['text'],flush=True)
torch.set_num_threads(4);tk=AutoTokenizer.from_pretrained('/tmp/q2');M=AutoModelForCausalLM.from_pretrained('/tmp/q2',dtype=torch.bfloat16).eval();t0=time.time();F={}
for s in('real','validation','train'):
    F[s]=encode(M,tk,I[s],dtype=torch.bfloat16);print(s,time.time()-t0,flush=True)
torch.save((I,F),'/tmp/dn/F.pt')
