---
date: 2026-12-15
slug: nnceptor-white-box-serving-on-vllm
authors:
  - zikai
  - jaden
  - ndif-team
categories:
  - Release
---

# NNceptor: Scaling White-Box NNsight on vLLM

White-box methods like activation probes, safety monitors, activation steering, and dataset harvesting are moving from single-GPU notebooks to large open-weight models. Running them at scale requires a serving engine like vLLM or SGLang, yet production serving engines assume black-box execution where no client observes or alters the forward pass. White-box interventions break that assumption by requiring per-request control flow and access to internal tensors, forcing existing tools either to freeze predefined operations at startup or to fall back to slow eager execution.

**NNceptor** is our white-box serving system built on [NNsight and unmodified vLLM](../../vllm/index.md), available now as a pre-release. You keep writing single-request Python interventions, while NNceptor scales them to hundreds of concurrent requests at compiled vLLM speed, opens fused attention/SSM/MoE kernels that standard hooks cannot see, and streams large activation datasets straight from multi-GPU workers to disk.

<!-- more -->

!!! warning "Deployment Scope"
    NNceptor executes Python interventions directly inside vLLM worker processes. Deploy it for **internal use by trusted users**, or behind a **fixed interface** (such as a [workbench](https://workbench.ndif.us) or [curated monitor/steering API](https://www.goodfire.com/research/kimi-k3-1-monitors)) that does not expose arbitrary code execution to untrusted users.

## A Quick Demo: Live Monitor, Kernel Audit, and Steering

Pre-trained monitors like [Goodfire's Kimi K3.1 suite](https://www.goodfire.com/research/kimi-k3-1-monitors) show how effective internal activation probes are during serving. With NNceptor, you can bring that same pattern to the vLLM-supported models you already run and compose follow-up diagnostics or edits in plain Python.

In the example below, we harvested all **8,236 training prompts** of [`xTRam1/safe-guard-prompt-injection`](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection) via `.export()` on unmodified vLLM, fitted a multi-head attention-pooling probe (`rows="span"`), and attached it to the running engine. Evaluated live inside vLLM on all **2,060 held-out test prompts**, it reaches **99.85% accuracy** (**0.9996 AUROC**, **0.07% FPR**) on **`meta-llama/Llama-3.3-70B-Instruct`** and **99.95% accuracy** (**0.00% FPR**) when the same script runs on **`Qwen/Qwen3.5-27B`**. Toggle **Input** and **Policy** below to compare how `Llama-3.3-70B-Instruct` responds to an unseen indirect prompt injection vs. a benign DevOps note:

--8<-- "docs/blog/posts/nnceptor-assets/monitor-workbench.html"

You can reproduce this end-to-end in [nnceptor_monitor_demo.ipynb](https://github.com/ndif-team/nnsight/blob/nnceptor/examples/nnceptor_monitor_demo.ipynb) and swap in any vLLM-supported model, from a single GPU to multi-GPU setups.

## How You Use NNceptor

In [NNsight 0.8](nnsight-0.8.md), a single `model.trace` block already ran inside a vLLM worker. Once you scale to dozens or hundreds of concurrent requests, new bottlenecks show up: closure-captured probes reload weights per request, stepping many Python loops across layers stalls decode, and returning gigabytes of activations through `.save()` clogs worker IPC.

NNceptor keeps your code written for a single request and adds **four composable primitives** that you can mix freely on the same running vLLM engine, whether you are debugging interactively, harvesting activations, or serving live monitors and steering side-by-side:

### 1. Share probes and SAEs across requests with `model.attach`

Calling `model.attach(name, module, rows=...)` sends a module's weights to workers once. Whenever concurrent requests call `model.<name>(...)` at the same layer, NNceptor packs their rows into **one batched GPU kernel**, even when each request runs different Python `if/else` logic:

```python
model.attach("sae", sae_encoder, rows="token")           # row-independent (probes, SAEs)
model.attach("monitor", attn_pool_probe, rows="span")    # variable-length sequence probes

with model.trace(prompt):
    out = model.model.layers[16].output
    stream = out[0] + out[1]
    feats = nnsight.save(model.sae(stream[-1:]).cpu())
    risk  = nnsight.save(model.monitor(stream).cpu())
```

Built-in submodules (`model.model.norm`, `model.lm_head`) coalesce across concurrent requests the same way, so multi-layer logit lens and multi-SAE sweeps stay fast under batching.

### 2. Run shared policies once per step with `model.edit`

When many requests share a policy, `model.edit(name=...)` automatically tries to vectorize your single-request block so it executes **once per engine step across the entire active group** without padding ragged prompts:

```python
with model.edit(name="guard") as (tracer, edit):
    for _ in tracer.all():
        out10 = model.model.layers[10].output
        score = (out10[0][-1:] + out10[1][-1:]).float() @ probe_vec

        out20 = model.model.layers[20].output
        delta = (0.5 * (out20[0][-1:] + out20[1][-1:]).norm(dim=-1, keepdim=True)) * steer_vec
        out20[0][-1:] += torch.where(score > tau, delta, torch.zeros_like(delta))
```

Write straight-line ops (`torch.where`, boundary indexing like `x[0]` / `x[-1:]`, and `mean`/`sum`/`amax` over `dim=0`) to stay on the vectorized fast path. If your block uses arbitrary Python `if` branches or mid-prompt slicing, NNceptor detects it at registration, logs which line triggered fallback, and runs coalesced per-request coroutines automatically.

One running vLLM engine can hold multiple named edits at once, and each request picks which ones to apply (`model.generate(prompts, edits=["guard"])` or `edits=[]` for plain serving). Call `edit.clear()` and re-register to hot-swap policies without restarting the engine.

### 3. Stream activation datasets to disk with `layer.export(...)`

Keep `.save()` for interactive work where you want tensors back in Python. For large SAE or probe datasets, pass `export_dir=` to `VLLM(...)` and call `layer.export(...)`. Workers stream coalesced rows through a pinned host buffer to parallel disk shards in the background, returning compact file-offset handles:

```python
from nnsight.modeling.vllm import VLLM
from nnsight.modeling.vllm.store import read

model = VLLM("meta-llama/Llama-3.1-70B", tensor_parallel_size=4,
             export_dir="/nvme/acts", taps=["model.layers.10.output", "model.layers.40.output"],
             dispatch=True)

with model.edit(name="harvest") as (tracer, edit):
    where = nnsight.save([
        model.model.layers[i].export(lambda out: out[0] + out[1]) for i in (10, 40)
    ])

outputs = model.generate(prompts, edits=["harvest"], max_tokens=1)
model.export_flush()
acts = read(outputs[0].saves["where"][0])
```

Under Pipeline Parallelism, each stage writes its own layers locally instead of relaying activations down the pipeline.

### 4. Read fused attention, SSM, and MoE internals with `.kernel`

Falling back to eager attention at long context consumes gigabytes of memory and can even change `bfloat16` reduction order enough to flip MoE routing decisions. `module.kernel` leaves vLLM's fused kernels untouched and reconstructs only the exact slice you ask for in `float32`:

```python
# FlashAttention-3 & DeepSeek MLA:
probs = model.model.layers[22].self_attn.attn.kernel.probs(heads=4, query=-1, key=slice(-16, None)).save()

# Gated DeltaNet (Qwen3.5 / Kimi Linear) & Mamba-2 (Nemotron-3):
state = model.language_model.model.layers[17].linear_attn.kernel.states(tokens=42, heads=0).save()

# Fused Routed MoE:
exp7  = model.model.layers[12].mlp.experts.kernel.expert_output(tokens=-1, expert=7).save()
```

## Choosing a Mode

NNceptor chooses the vLLM execution mode automatically from whether you pass `taps` (you do not toggle `enforce_eager` manually):

- **Dynamic mode** (`VLLM(repo)`, no `taps`): Automatically runs vLLM eagerly so every module, `.source` line, or `.kernel` site is reachable on the fly. Best for open-ended interactive debugging when you do not know which layers you will inspect next.
- **Tapped mode** (`VLLM(repo, taps=["model.layers.14.output", ...])`): Automatically enables vLLM's breakable piecewise CUDA graphs so everything outside the declared taps stays compiled (glob patterns like `"model.layers.*.output"` are supported). You can still submit new traces and swap `model.edit` policies at those taps without restarting.

Multi-GPU serving (`tensor_parallel_size`, `enable_expert_parallel`, `pipeline_parallel_size`) and salted prefix caching (`enable_prefix_caching=True`, with `model.edit(..., cache=False)` when you need to read full cached prefixes) work in both modes. You can run either mode in-process via `VLLM(...)` or over HTTP with `nnsight-serve` (pass `--taps` on the server and `serve=url` on client `trace`, `edit`, `attach`, and `export_flush` calls).

In our [paper's evaluation](https://arxiv.org/abs/2612.21589) (benchmarked with [NNbench](https://arxiv.org/abs/2612.00974)) across dense and FP8 models on H100s, tapped mode stays close to unmodified compiled vLLM throughput while dynamic mode trades some decode speed for full flexibility (see the [paper](https://arxiv.org/abs/2612.21589) for full benchmarks, multi-GPU results, and ablations):

--8<-- "docs/blog/posts/nnceptor-assets/throughput-explorer.html"

## What This Unlocks

Beyond single-turn probes, putting programmable white-box access on top of unmodified vLLM opens up workflows that previously required custom engine forks or slow eager fallbacks:

- **Mid-rollout reward-hacking detection across concurrent agent rollouts:** Inside a multi-turn coding-agent batch (where agents hit a flawed test harness or impossible constraint), an attached probe can score internal activations across dozens or hundreds of concurrent rollouts with salted prefix caching active, flag the exact turn a model decides to game the grader, and pause, steer, or escalate to a judge only when triggered.
- **White-box RL rollout screening and harvesting:** Because vLLM already serves rollouts for RLVR and GRPO, you can drop `model.attach` or `layer.export()` directly into rollout generation to screen trajectories or collect on-policy activation datasets without touching the engine.
- **Agentic interpretability servers:** Automated interpretability agents can run thousands of concurrent patching, logit-lens, and `.kernel` queries against one shared multi-GPU model.
- **Live multi-policy workbenches and A/B steering:** A single serving engine can host multiple attached probes, SAEs, and named `model.edit` policies, selected per request (`edits=[...]`) and hot-swapped without restarts.

## What to Know Before Trying It

- **Forward-only:** vLLM runs under `torch.inference_mode()` without autograd tapes, so gradient-based workflows stay on `TransformersModel`.
- **Read-only kernel views:** `.kernel` sites are read-only and raise explicit errors when a model uses an unsupported kernel flag (such as sliding windows, softcaps, attention sinks, or FP8 KV caches). Supporting a new fused kernel only requires a small shim over our kernel interface, and community contributions for additional kernels or flags are very welcome.

## Try It

Tested on unmodified **vLLM 0.33.0**:

```bash
pip install "nnsight[vllm] @ git+https://github.com/ndif-team/nnsight.git@nnceptor"
```

Open [nnceptor_monitor_demo.ipynb](https://github.com/ndif-team/nnsight/blob/nnceptor/examples/nnceptor_monitor_demo.ipynb) to run the live monitor and steering workflow on your own GPU, read the [NNceptor paper](https://arxiv.org/abs/2612.21589), [NNbench paper](https://arxiv.org/abs/2612.00974), and [nnsight on vLLM docs](../../vllm/index.md), and share feedback on [Discord](https://discord.gg/6uFJmCSwW7). Deeper technical write-ups on kernel inspection, batching, and multi-GPU execution will follow separately.
