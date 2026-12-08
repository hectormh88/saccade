# Hardware & Performance

Saccade is designed to run smoothly across heterogeneous hardware — from CPU-only laptops to consumer GPUs (8–16 GB VRAM) and datacenter GPUs (24–80 GB VRAM).

---

## Automatic Hardware Profiling

You can inspect what Saccade detects on your machine using `detect_hardware_profile()`:

```python
from saccade import detect_hardware_profile

profile = detect_hardware_profile()
print(profile)
```

`HardwareProfile` reports:
- `device`: `"cuda"` if a CUDA GPU is available, otherwise `"cpu"`.
- `vram_gb`: Total GPU VRAM in GiB (`0.0` on CPU).
- `fp8`: `True` if the detected CUDA GPU supports native FP8 (`torch._scaled_mm` on SM 8.9+ Ada Lovelace / Hopper+ GPUs).
- `batch_size`: Recommended inference batch size for LLM backbone forward passes (`4` on CPU / <12 GiB, `12` on 12–19 GiB, `16` on >=20 GiB).
- `max_tokens`: Suggested token budget per micro-batch during LoRA training (`1536` / `3072` / `4096`).
- `use_ckpt` and `ckpt_chunk_size`: Gradient checkpointing toggle and transformer layers per checkpoint chunk.
- `mlp_chunk_size`: Optional token chunking size for backbone MLP layers (`0` disables chunking on >=12 GiB GPUs).
- `default_mode`: `"tabular_only"` on CPU or `"auto"` on CUDA.

---

## Running on CPU

Pure tabular mode (`mode="tabular_only"`) runs entirely on CPU with zero GPU or language-model dependencies:

```python
from saccade import SaccadeClassifier

clf = SaccadeClassifier(
    mode="tabular_only",
    preset="fast",
    device="cpu",
)
```

**CPU tips:**
- Use `preset="fast"` (3 folds, compact portfolio) for quick iteration on CPU, or override `n_folds=3`, `tabm_k=8`, and `tabm_d_block=128`.
- Exact GP and kernel-PLE experts (`enable_gp`, `enable_kernel_ple`) are fast on CPU for `n_rows <= 1500` and automatically turn off above `gp_max_rows` (`4000` by default, capped at `2000` in `preset="fast"`).

---

## Running on GPU

On CUDA GPUs, `device="auto"` automatically runs TabM, TabR, RealMLP, exact ARD GP, Kernel-PLE eigendecomposition, and the optional LLM backbone on GPU. During `mode="lora_text"` fine-tuning, CUDA `bfloat16` autocast and length-bucketed batching are enabled automatically.

### VRAM Guidance for Multimodal (`mode="lora_text"` / `mode="frozen"`)

| GPU VRAM | Recommended settings |
| --- | --- |
| 8–12 GB | `mode="frozen"` (with `llm_fp8=True` on SM 8.9+), or `llm_max_tokens=192, llm_lora_r=8` |
| 16–24 GB | `mode="lora_text"`, `llm_max_tokens=256–384`, `llm_lora_r=16–32` |
| 40+ GB | `mode="lora_text"`, `llm_max_tokens=512`, `llm_lora_r=32` |

If you are VRAM-constrained on a multimodal dataset, `mode="frozen"` extracts LLM representations in a single inference pass with no backprop through the backbone, requiring a fraction of the memory and wall-clock time (note that Saccade emits a `SaccadeHintWarning` reminding you that `mode="lora_text"` typically yields higher accuracy/R² on text-rich datasets).
