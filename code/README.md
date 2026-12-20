# MicroLLM

Llama-style decoder, 4.98M params, TinyStories V2.

```text
pip install -e .
python -m train.prepare
python -m train.train --config configs/train/default.yaml
python -m eval.benchmark --ckpt checkpoints/best
python -m infer.generate --ckpt checkpoints/best
```

Without `--ckpt`, `infer.generate` uses the published model `DireDreadlord/LlamaStories-5M`.

`PROMPT` is set in `infer/generate.py`.
