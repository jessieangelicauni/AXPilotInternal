# Meta-device cost count: FLOPs and tensors saved for backward, base frozen + LoRA-like trainable adapters. No weights needed.
import torch,sys,warnings; warnings.filterwarnings("ignore")
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from transformers import Qwen3_5TextConfig,Qwen3_5TextModel,Qwen3Config,Qwen3Model
import transformers.masking_utils as _m; _m.find_packed_sequence_indices=lambda p:None
class L(nn.Module):
    def __init__(s,b,r=16):
        super().__init__();s.b=b;s.a=nn.Linear(b.in_features,r,bias=False,device="meta",dtype=b.weight.dtype);s.c=nn.Linear(r,b.out_features,bias=False,device="meta",dtype=b.weight.dtype)
    @property
    def weight(s):return s.b.weight
    def forward(s,x):return s.b(x)+s.c(s.a(x))
def run(name,cfg,cls,B,T):
    cfg._attn_implementation="sdpa"
    with torch.device("meta"): m=cls(cfg).to(torch.bfloat16)
    n=sum(p.numel() for p in m.parameters())
    for p in m.parameters(): p.requires_grad_(False)
    for l in m.layers:
        blk=getattr(l,"linear_attn",None) or l.self_attn
        for k,v in list(blk.named_children()):
            if isinstance(v,nn.Linear) and v.out_features>64: setattr(blk,k,L(v))
    tr=sum(p.numel() for p in m.parameters() if p.requires_grad)
    seen={}
    own={id(p.untyped_storage()._cdata) for p in m.parameters()}; wt={p.untyped_storage()._cdata for p in m.parameters()}
    keep=[]
    def pack(t):
        c=t.untyped_storage()._cdata
        if c not in wt and c not in seen: seen[c]=t.untyped_storage().nbytes(); keep.append(t)
        return t
    x=torch.zeros(B,T,dtype=torch.long,device="meta")
    with FlopCounterMode(display=False) as f, torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        o=m(input_ids=x,use_cache=False).last_hidden_state; fw=f.get_total_flops()
        o.sum().backward()
    tot=f.get_total_flops()
    print(f"{name}: params {n/1e6:.0f}M ({n*2/2**30:.2f} GiB bf16), LoRA {tr/1e6:.2f}M, B{B}xT{T}: fwd {fw/B/T/1e9:.2f} GFLOP/tok, train {tot/B/T/1e9:.2f} GFLOP/tok, saved-for-backward {sum(seen.values())/2**30:.2f} GiB without checkpointing",flush=True)
h=dict(num_attention_heads=8,num_key_value_heads=2,num_hidden_layers=24,linear_num_value_heads=16,linear_num_key_heads=16,tie_word_embeddings=True)
for T in(128,256):
    run("Qwen3.5-0.8B",Qwen3_5TextConfig(hidden_size=1024,intermediate_size=3584,**h),Qwen3_5TextModel,8,T)
    run("Qwen3.5-2B  ",Qwen3_5TextConfig(hidden_size=2048,intermediate_size=6144,**h),Qwen3_5TextModel,8,T)
    run("Qwen3-0.6B  ",Qwen3Config(vocab_size=151936,hidden_size=1024,intermediate_size=3072,num_hidden_layers=28,num_attention_heads=16,num_key_value_heads=8,head_dim=128),Qwen3Model,8,T)
