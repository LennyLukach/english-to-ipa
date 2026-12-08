"""Run a local open-weights LLM zero-shot on every word of a split.

Needs a GPU (we use Kaggle, 2x T4). Writes word<TAB>prediction, which evaluate.py scores:
  python models/llm/src/run_llm.py --split data/processed/dev.tsv --out models/llm/outputs/llm_raw_dev.tsv
Also writes <out minus .tsv>_timing.json.

Backends: vllm (fast, batched) or hf (transformers generate; fallback if vLLM
won't run on the GPU). Greedy decoding, thinking off, one word per prompt.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompts import build_messages, clean_output

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
ap.add_argument("--tp", type=int, default=2, help="vLLM tensor parallel size (number of GPUs)")
ap.add_argument("--batch_size", type=int, default=64, help="hf backend only")
ap.add_argument("--max_tokens", type=int, default=64)
ap.add_argument("--limit", type=int, default=0, help="only the first N words (smoke test)")
a = ap.parse_args()

words = list(dict.fromkeys(l.split("\t")[0] for l in open(a.split, encoding="utf-8") if l.strip()))
if a.limit:
    words = words[: a.limit]
convs = [build_messages(w) for w in words]
print(f"{len(words)} words, zero-shot, model {a.model}, backend {a.backend}", flush=True)

t_load = time.time()
if a.backend == "vllm":
    import vllm
    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, tensor_parallel_size=a.tp, dtype="half",  # T4 has no bf16
              max_model_len=2048, enable_prefix_caching=True, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    load_s = time.time() - t_load
    t0 = time.time()
    outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False})
    texts = [o.outputs[0].text for o in outs]
    version = f"vllm {vllm.__version__}"
else:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float16, device_map="auto").eval()
    load_s = time.time() - t_load
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for c in convs]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # similar lengths -> less padding
    texts = [None] * len(prompts)
    t0 = time.time()
    for b in range(0, len(order), a.batch_size):
        idx = order[b : b + a.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        for i, g in zip(idx, gen[:, enc["input_ids"].shape[1]:]):
            texts[i] = tok.decode(g, skip_special_tokens=True)
        print(f"  {min(b + a.batch_size, len(order))}/{len(order)}", flush=True)
    version = f"transformers {transformers.__version__}"
infer_s = time.time() - t0

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    for w, t in zip(words, texts):
        f.write(f"{w}\t{clean_output(t)}\n")

try:
    import torch
    gpu = f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}"
except Exception:
    gpu = "unknown"
timing = {
    "split": a.split, "n_words": len(words), "setting": "zero-shot", "model": a.model,
    "backend": version, "gpu": gpu, "model_load_s": round(load_s, 1),
    "inference_s": round(infer_s, 1), "words_per_s": round(len(words) / infer_s, 1),
    "training_time_s": 0,
}
json.dump(timing, open(a.out.removesuffix(".tsv") + "_timing.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(timing, indent=1))
