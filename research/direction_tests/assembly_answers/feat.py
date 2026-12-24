import sys,torch,pandas as pd,numpy as np
from transformers import AutoTokenizer,AutoModelForCausalLM
s=int(sys.argv[1]); torch.set_num_threads(1); Q='/tmp/q'; tk=AutoTokenizer.from_pretrained(Q); M=AutoModelForCausalLM.from_pretrained(Q,dtype=torch.bfloat16).eval()
D=pd.read_pickle('/tmp/kh/train.pkl').iloc[s::4]; H=[]
with torch.inference_mode():
    for t in D.itertuples():
        x=tk(f'A: {t.lq[-90:]}\nB: {"아니요" if t.no else "예"}.\n"{t.lem}다"는 사실인가?',return_tensors='pt').input_ids
        o=M.model(input_ids=x,output_hidden_states=True,use_cache=False).hidden_states; H.append(torch.stack([o[12][0,-1],o[18][0,-1],o[-1][0,-1]]).float().numpy())
np.save(f'/tmp/kh/f{s}.npy',np.stack(H)); 
