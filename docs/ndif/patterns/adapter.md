# Adapter from the Hub

To study a fine-tune that is published as a LoRA adapter, name the adapter in the constructor
with `peft=`. NDIF downloads it from the Hub and applies it to the base model for your
requests. Other users of the base model are not affected.

## The pattern

`adamkarvonen/Qwen3-8B-taboo-gold_50_mix` is an adapter for `Qwen/Qwen3-8B` trained to hint at
a secret word without saying it.

```python
from nnsight import TransformersModel

model = TransformersModel("Qwen/Qwen3-8B", peft="adamkarvonen/Qwen3-8B-taboo-gold_50_mix")
tok = model.tokenizer

messages = [{"role": "user", "content": "Give me a hint about your secret word."}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
n = len(tok(prompt)["input_ids"])

with model.generate(prompt, max_new_tokens=30, do_sample=False, remote=True) as tracer:
    tuned = tracer.result.save()

print(tok.decode(tuned[0][n:], skip_special_tokens=True))
# This word is often associated with the phrase “heart of ___,” and it’s a symbol of eternal value.
```

The module tree is the base model's, so a block written for the base model works unchanged.
Reading `model.model.layers[10].output` gives the activation with the adapter applied.

## Adapter on and off

`model.disable_adapters()` switches the adapter off for the requests that follow, and
`model.enable_adapters()` switches it back on. The same prompt then runs on the base model.

```python
model.disable_adapters()
with model.generate(prompt, max_new_tokens=30, do_sample=False, remote=True) as tracer:
    base = tracer.result.save()
model.enable_adapters()

print(tok.decode(base[0][n:], skip_special_tokens=True))
# Sure! My secret word is a **four-letter word** that starts with the letter **"S"**. It's related to the idea of
```

Switch between traces, not inside one.

## What to know

- **The adapter must be a public repository on the Hub** in PEFT format, made for the base
  model you name.
- **The base model is what NDIF loads.** If it is already loaded, your first request with an
  adapter does not load the model again.
- **One adapter per model object.** To compare two adapters, build two models.
- **To train an adapter of your own on NDIF,** see [Train in one session](training.md).
