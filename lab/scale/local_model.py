"""One local, exchangeable language model. No download, remote code or online grader."""
import json,os,time,hashlib
from pathlib import Path
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
ROOT=Path(__file__).resolve().parents[2]
WEIGHTS=Path(os.environ.get("BURGER_LM",ROOT.parent/"llm_codec/models/Qwen3.5-2B"))


class Model:
    def __init__(self):
        import torch,transformers
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.torch=torch
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        if self.device=='cuda':
            torch.cuda.reset_peak_memory_stats()
        self.tok=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False,padding_side="left")
        self.net=AutoModelForCausalLM.from_pretrained(WEIGHTS,local_files_only=True,trust_remote_code=False,
                    dtype=torch.bfloat16 if self.device=="cuda" else torch.float32,
                    device_map={"":self.device},attn_implementation="sdpa").eval()
        self.meta=dict(name=WEIGHTS.name,api=transformers.__version__,device=self.device,
          parameters=sum(p.numel() for p in self.net.parameters()),dtype=str(self.net.dtype),
          config_sha256=hashlib.sha256((WEIGHTS/"config.json").read_bytes()).hexdigest())
        print(self.meta,flush=True)

    def infer(self,messages,budget=128):
        prompts=[self.tok.apply_chat_template(dialog,tokenize=False,add_generation_prompt=True,
                                             enable_thinking=False) for dialog in messages]
        x=self.tok(prompts,padding=True,return_tensors="pt",add_special_tokens=False).to(self.device)
        start=time.perf_counter()
        with self.torch.inference_mode():
            y=self.net.generate(**x,max_new_tokens=budget,do_sample=False,use_cache=True,
                                pad_token_id=self.tok.pad_token_id)
        raw=self.tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        if self.device=="cuda":
            self.meta.update(peak_allocated_mib=round(self.torch.cuda.max_memory_allocated()/2**20,2),
                             peak_reserved_mib=round(self.torch.cuda.max_memory_reserved()/2**20,2))
        print("batch",len(messages),round(time.perf_counter()-start,2),"s",flush=True)
        return [s.strip() for s in raw]


if __name__=="__main__":
    m=Model()
    print(m.infer([[dict(role="user",content="Give a short instruction asking a robot to draw a small fish at the top center of a marked square on a bottle. Only the instruction.")],
                    [dict(role="user",content="请用一句中文口语指令让机器人在苹果上标出的正方形左上角画一只小号的蝴蝶。只给指令。")]],60))
    print(m.meta)
