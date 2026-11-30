"""Record a masked text diffusion model writing, step by step, with LLaDA-8B-Instruct.

The sampler follows the reference low-confidence remasking procedure from
https://github.com/ML-GSAI/LLaDA (generate.py): at every step the model predicts a token for
every blank, the most confident predictions are committed, and the rest stay blank. Each step
also records the model's current guesses for the positions still blank.

Writes OUT/<run>.json with the prompt, the settings, and per-step token states.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

OUT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/mpathak/diffusion-primer/out/text"
MODEL = "GSAI-ML/LLaDA-8B-Instruct"
MASK_ID = 126336

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()


def transfer_schedule(n_masked, steps):
    base, rem = divmod(n_masked, steps)
    return [base + (1 if i < rem else 0) for i in range(steps)]


@torch.no_grad()
def generate(prompt_ids, gen_length, steps, block_length):
    P = prompt_ids.shape[1]
    x = torch.full((1, P + gen_length), MASK_ID, dtype=torch.long, device="cuda")
    x[:, :P] = prompt_ids
    n_blocks = gen_length // block_length
    steps_per_block = steps // n_blocks
    trace = []
    for b in range(n_blocks):
        lo, hi = P + b * block_length, P + (b + 1) * block_length
        sched = transfer_schedule(int((x[:, lo:hi] == MASK_ID).sum()), steps_per_block)
        for k in sched:
            masked = x == MASK_ID
            logits = model(x).logits
            guess = logits.argmax(-1)
            conf = torch.gather(F.softmax(logits.double(), -1), -1, guess.unsqueeze(-1)).squeeze(-1)
            conf[:, hi:] = -np.inf
            conf = torch.where(masked, conf, torch.full_like(conf, -np.inf))
            pick = torch.topk(conf[0], k=k).indices
            before = x[0, P:].tolist()
            x[0, pick] = guess[0, pick]
            trace.append({
                "state": x[0, P:].tolist(),
                "guess": torch.where(masked, guess, x)[0, P:].tolist(),
                "committed": sorted(int(i) - P for i in pick.tolist()),
                "before": before,
            })
    return x[0, P:].tolist(), trace


def piece(i):
    return "[MASK]" if i == MASK_ID else tok.decode([i])


def run(name, question, gen_length, steps, block_length):
    msgs = [{"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = torch.tensor(tok(text)["input_ids"], device="cuda").unsqueeze(0)
    out, trace = generate(ids, gen_length, steps, block_length)
    rec = {
        "model": MODEL, "question": question, "gen_length": gen_length, "steps": steps,
        "block_length": block_length, "mask_id": MASK_ID,
        "final_text": tok.decode([i for i in out if i != MASK_ID], skip_special_tokens=True),
        "steps_trace": [{
            "committed": t["committed"],
            "tokens": [piece(i) for i in t["state"]],
            "guesses": [piece(i) for i in t["guess"]],
        } for t in trace],
    }
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(name, repr(rec["final_text"]))


os.makedirs(OUT, exist_ok=True)
Q = "Describe a lighthouse at sunset in two sentences."
run("one_block", Q, gen_length=48, steps=24, block_length=48)
run("blocks", Q, gen_length=48, steps=24, block_length=16)
for steps in [48, 12, 4, 2]:
    run(f"fewsteps_{steps}", Q, gen_length=48, steps=steps, block_length=48)
Q2 = "Name one large city in California and one fact about it, in one sentence."
for steps in [32, 4, 2]:
    run(f"city_{steps}", Q2, gen_length=32, steps=steps, block_length=32)
print("TEXT_DONE", OUT)
