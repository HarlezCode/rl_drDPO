"""Monte-Carlo estimate of KL(pi_theta || pi_ref) on held-out SHP prompts.

For each prompt x we sample y ~ pi_theta(. | x) and compute
    log pi_theta(y | x) - log pi_ref(y | x)   (summed over response tokens).
Its average over samples is an unbiased estimate of the sequence-level KL.

Example (run on the machine that has the checkpoints):
    python compute_kl.py \
        --sft  output/shp_sft_pythia14/LATEST/policy.pt \
        --policy "DPO,0.0,/home/renku/work/dpo_backups/dpo_0.0_yP1I4y/LATEST/policy.pt" \
        --policy "DPO,0.3,/home/renku/work/dpo_backups/dpo_0.3_BPehaM/LATEST/policy.pt" \
        --policy "Dr. DPO,0.0,/path/to/drdpo_0.0/LATEST/policy.pt" \
        --policy "Dr. DPO,0.3,/path/to/drdpo_0.3/LATEST/policy.pt" \
        --out checkpoints/kl_results.json
"""
import argparse
import json
import math
import random

import torch
import torch.nn.functional as F
import transformers

from preference_datasets import get_dataset


def load_model(base, archive, dtype, device):
    model = transformers.AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, low_cpu_mem_usage=True)
    state = torch.load(archive, map_location="cpu")
    model.load_state_dict(state["state"])
    return model.to(device).eval()


@torch.no_grad()
def response_logps(model, input_ids, attention_mask, response_mask):
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)  # left padding, as in generate()
    logits = model(input_ids=input_ids, attention_mask=attention_mask,
                   position_ids=position_ids).logits[:, :-1].float()
    labels = input_ids[:, 1:]
    lp = torch.gather(F.log_softmax(logits, -1), 2, labels.unsqueeze(-1)).squeeze(-1)
    return (lp * response_mask[:, 1:]).sum(-1)


@torch.no_grad()
def sample_batch(model, tok, prompts, args, device):
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
              max_length=args.max_prompt_length).to(device)
    out = model.generate(**enc, do_sample=True, top_k=0, top_p=1.0, temperature=1.0,
                         max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)
    plen = enc["input_ids"].shape[1]
    resp = out[:, plen:]
    # Keep tokens up to and including the first EOS.
    is_eos = resp == tok.eos_token_id
    after_eos = (is_eos.cumsum(-1) - is_eos.long()) > 0
    resp_mask = (~after_eos).long()
    attention = torch.cat([enc["attention_mask"], resp_mask], dim=1)
    response_mask = torch.cat([torch.zeros_like(enc["attention_mask"]), resp_mask], dim=1)
    return out, attention, response_mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="EleutherAI/pythia-1.4b")
    ap.add_argument("--sft", required=True, help="SFT policy.pt (= DPO reference model)")
    ap.add_argument("--policy", action="append", required=True, help='"method,noise_rate,path"')
    ap.add_argument("--n_prompts", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_prompt_length", type=int, default=256)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/kl_results.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    tok = transformers.AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    tok.truncation_side = "left"  # keep the end of long prompts, like training

    prompts = sorted(get_dataset("shp-local", split="test", silent=True).keys())
    random.Random(args.seed).shuffle(prompts)
    prompts = prompts[: args.n_prompts]
    print(f"{len(prompts)} held-out prompts")

    ref = load_model(args.base, args.sft, dtype, device)
    results = []
    for spec in args.policy:
        method, noise, path = [s.strip() for s in spec.split(",", 2)]
        policy = load_model(args.base, path, dtype, device)
        torch.manual_seed(args.seed)
        kls, lens = [], []
        for i in range(0, len(prompts), args.batch_size):
            ids, attn, rmask = sample_batch(policy, tok, prompts[i:i + args.batch_size], args, device)
            kl = response_logps(policy, ids, attn, rmask) - response_logps(ref, ids, attn, rmask)
            kls += kl.tolist()
            lens += rmask.sum(-1).tolist()
        n = len(kls)
        mean = sum(kls) / n
        se = math.sqrt(sum((k - mean) ** 2 for k in kls) / (n - 1) / n)
        res = {"method": method, "noise_rate": float(noise), "path": path, "n": n,
               "kl_seq_mean": mean, "kl_seq_se": se,
               "kl_per_token": sum(kls) / max(sum(lens), 1), "mean_response_len": sum(lens) / n}
        print(json.dumps(res))
        results.append(res)
        del policy
        torch.cuda.empty_cache()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
