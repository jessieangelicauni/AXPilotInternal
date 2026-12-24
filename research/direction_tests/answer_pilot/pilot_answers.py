# no-training pilot: bare yes/no answers to negative questions, Korean vs English
import sys,torch,itertools,numpy as np,pandas as pd
from transformers import AutoTokenizer,AutoModelForCausalLM
Q=sys.argv[1]; torch.set_num_threads(int(sys.argv[2])); tk=AutoTokenizer.from_pretrained(Q)
M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval()
# prefix, past stem(+어), past declarative ; English subject phrase verb base / past
E=[('어제 회의에','갔','go to the meeting yesterday','went to the meeting yesterday'),('아침에 약을','먹었','take the medicine this morning','took the medicine this morning'),('그 메일을','읽었','read that email','read that email'),('어제 숙제를','냈','hand in the homework yesterday','handed in the homework yesterday'),('그 책을','샀','buy that book','bought that book'),('문을','잠갔','lock the door','locked the door'),('어제 비가 올 때 우산을','썼','use an umbrella in the rain yesterday','used an umbrella in the rain yesterday'),('그 영화를','봤','watch that movie','watched that movie'),('지난주에 병원에','갔','go to the hospital last week','went to the hospital last week'),('그 계약서에 이름을','적었','write your name on that contract','wrote their name on that contract'),('점심을','먹었','eat lunch','ate lunch'),('어젯밤에 창문을','닫았','close the window last night','closed the window last night'),('그 사람을','만났','meet that person','met that person'),('택배를','받았','receive the parcel','received the parcel'),('버스를','탔','take the bus','took the bus'),('그 노래를','들었','listen to that song','listened to that song'),('어제 술을','마셨','drink alcohol yesterday','drank alcohol yesterday'),('선생님께 편지를','썼','write a letter to the teacher','wrote a letter to the teacher'),('그 소식을','들었','hear the news','heard the news'),('오늘 커피를','마셨','drink coffee today','drank coffee today'),('회비를','냈','pay the membership fee','paid the membership fee'),('그 사진을','지웠','delete that photo','deleted that photo'),('어제 약속을','지켰','keep the promise yesterday','kept the promise yesterday'),('비밀번호를','바꿨','change the password','changed the password')]
def y(s): # past stem -> 어 form
    return s+'어'
rows=[]
for i,(a,s,b,p) in enumerate(E):
    pos,neg=f'{a} {s}어?',f'{a} 안 {s}어?'; did,didnt=f'B는 {a} {s}다.',f'B는 {a} 안 {s}다.'
    ko=[('pos+yes',pos,'응.',1),('pos+no',pos,'아니.',0),('neg+yes',neg,'응.',0),('neg+no',neg,'아니.',1),('neg+yes full',neg,f'응, 안 {s}어.',0),('neg+no full',neg,f'아니, {s}어.',1)]
    P,N=f'Did you {b}?',f"Didn't you {b}?"; d,dn=f'B {p}.',f'B did not {b}.'.replace('your','their')
    en=[('pos+yes',P,'Yes.',1),('pos+no',P,'No.',0),('neg+yes',N,'Yes.',1),('neg+no',N,'No.',0)]
    for lang,L in (('ko',ko),('en',en)):
        for c,q,r,g in L:
            for o in (0,1):
                x=(did,didnt) if lang=='ko' else (d,dn)
                if o: x=x[::-1]
                u=(f'다음 대화를 읽고 사실에 맞는 것을 고르세요.\n\nA: {q}\nB: {r}\n\nA. {x[0]}\nB. {x[1]}\n\n기호 하나로만 답하세요.' if lang=='ko' else f'Read the dialogue and choose the statement that is true.\n\nA: {q}\nB: {r}\n\nA. {x[0]}\nB. {x[1]}\n\nAnswer with one letter only.')
                rows.append((i,lang,c,o,g,u))
D=pd.DataFrame(rows,columns='i lang c o g u'.split())
def f(u): return tk.apply_chat_template([{'role':'user','content':u}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
A,B=[tk.encode(l,add_special_tokens=False)[0] for l in 'AB']; T=[tk(f(u),add_special_tokens=False).input_ids for u in D.u]
m=np.zeros(len(T)); by={}
for k,t in enumerate(T): by.setdefault(len(t),[]).append(k)
with torch.inference_mode():
    for L,ks in by.items():
        for j in range(0,len(ks),16):
            b=ks[j:j+16]; z=M(input_ids=torch.tensor([T[k] for k in b]),logits_to_keep=1).logits[:,-1].float(); m[b]=(z[:,A]-z[:,B]).numpy()
D['did']=np.where(D.o==0,m,-m); D.to_pickle(sys.argv[3])
g=D.groupby(['lang','c','i']).agg(did=('did','mean'),g=('g','first')).reset_index(); g['ok']=(g.did>0)==(g.g==1)
print(Q); print(g.groupby(['lang','c']).agg(acc=('ok','mean'),says_did=('did',lambda v:(v>0).mean()),margin=('did','mean'),gold=('g','first')).round(3))
