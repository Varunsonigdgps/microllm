from __future__ import annotations

import argparse
from pathlib import Path

import torch

MODEL_ID = "DireDreadlord/LlamaStories-5M"
PROMPT = "Once upon a time"
MAX_NEW_TOKENS = 200
TEMPERATURE = 0.8
TOP_P = 0.9
TOP_K = 40


@torch.no_grad()
def generate_local(ckpt: Path, device: torch.device) -> str:
    """Generate from a checkpoint folder written by train.trainer."""
    from tokenizers import Tokenizer

    from model import load_model
    from train.dataset import EOS_TOKEN

    tok = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
    eos_id = tok.token_to_id(EOS_TOKEN)
    model = load_model(ckpt, device=device)
    ids = torch.tensor([tok.encode(PROMPT).ids], device=device)
    for _ in range(MAX_NEW_TOKENS):
        logits = model(ids)[0, -1].float()
        if TEMPERATURE > 0:
            top, idx = torch.topk(logits / TEMPERATURE, min(TOP_K, logits.numel()))
            probs = top.softmax(dim=-1)
            probs[probs.cumsum(dim=-1) - probs >= TOP_P] = 0.0
            next_id = idx[torch.multinomial(probs, 1)]
        else:
            next_id = logits.argmax().view(1)
        if int(next_id) == eos_id:
            break
        ids = torch.cat((ids, next_id.view(1, 1)), dim=1)
    return tok.decode(ids[0].tolist())


def generate_hub(device: torch.device) -> str:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    inputs = tok(PROMPT, return_tensors="pt").to(device)
    sample = TEMPERATURE > 0
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=sample,
            temperature=TEMPERATURE if sample else None,
            top_p=TOP_P if sample else None,
            top_k=TOP_K if sample else None,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0], skip_special_tokens=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=None, help="local checkpoint folder; omit to use " + MODEL_ID)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(generate_local(Path(args.ckpt), device) if args.ckpt else generate_hub(device))


if __name__ == "__main__":
    main()
