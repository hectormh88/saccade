"""Self-contained multimodal LLM decision backbone and neural fusion heads.

Converts ``ByteDance/Ouro-2.6B`` into a 0-output-token recurrent decision encoder by
dropping ``lm_head`` and extracting pooled hidden states across Universal Transformer
loops. Internally, :class:`LLMDecisionBackbone` is decoupled from any external wrapper
package so future releases can evolve the underlying backbone cleanly.

Pure-PyTorch heads (:class:`GatedTabularLLMHead`, :class:`SequenceAttnPool`,
:class:`AttnPoolMultimodalHead`) work on CPU or GPU without requiring the optional
``[llm]`` dependencies (``transformers``, ``peft``). Those libraries are lazily imported
only when loading a Hugging Face backbone, so ``mode="tabular_only"`` has zero LLM
dependencies.

References
----------
- E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen,
  "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022.
"""

from __future__ import annotations

import copy
import gc
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from saccade.models.fp8 import is_fp8_supported, quantize_linear_fp8
from saccade.quantiles import QUANTILES_9, reconstruct_quantiles_9

DEFAULT_LLM_MODEL = "ByteDance/Ouro-2.6B"
DEFAULT_LORA_TARGETS: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def is_llm_available() -> bool:
    """Return True if the optional ``transformers`` and ``peft`` packages are importable."""
    try:
        import peft  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _require_llm() -> None:
    if not is_llm_available():
        raise ImportError(
            "Multimodal LLM modes ('frozen' / 'lora_text') require the optional "
            "`transformers` and `peft` packages. Install them with "
            '`pip install "saccade[llm]"` (or use `mode="tabular_only"`).'
        )


class GatedTabularLLMHead(nn.Module):
    """Gated fusion head combining compact tabular features with frozen LLM embeddings."""

    def __init__(
        self,
        tab_dim: int,
        llm_dim: int,
        out_dim: int,
        *,
        d_fus: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.tab_dim = int(tab_dim)
        self.llm_dim = int(llm_dim)
        self.out_dim = int(out_dim)
        self.d_fus = int(d_fus)

        self.tab_proj = nn.Sequential(
            nn.LayerNorm(tab_dim),
            nn.Linear(tab_dim, d_fus),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fus, d_fus),
            nn.SiLU(),
        )
        self.llm_proj = nn.Sequential(
            nn.LayerNorm(llm_dim),
            nn.Dropout(dropout),
            nn.Linear(llm_dim, d_fus),
            nn.SiLU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(d_fus * 2, d_fus),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.LayerNorm(d_fus),
            nn.Dropout(dropout),
            nn.Linear(d_fus, out_dim),
        )

    def forward(self, x_tab: torch.Tensor, h_llm: torch.Tensor) -> torch.Tensor:
        ht = self.tab_proj(x_tab.float())
        hl = self.llm_proj(h_llm.float())
        g = self.gate(torch.cat([ht, hl], dim=-1))
        fused = ht + g * hl
        return self.out(fused)


class SequenceAttnPool(nn.Module):
    """Learned single-head attention pooling over valid token positions ``[B, T, D] -> [B, D]``."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm(hidden.float())
        scores = self.score(h).squeeze(-1)
        mask = attention_mask.bool()
        scores = scores.masked_fill(~mask, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)
        return (weights * h).sum(dim=1)


class AttnPoolMultimodalHead(nn.Module):
    """Multimodal decision head fusing attention-pooled LLM states with PLE/categorical tabular features."""

    def __init__(
        self,
        llm_dim: int,
        ple_dim: int,
        cat_cardinalities: list[int],
        *,
        task: str = "classification",
        n_classes: int = 2,
        d_fus: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.task = task
        self.n_classes = int(n_classes)
        self.out_dim = int(n_classes) if task == "classification" else len(QUANTILES_9)

        self.cat_embs = nn.ModuleList()
        cat_out_dim = 0
        for card in cat_cardinalities:
            emb_dim = min(16, max(4, (card + 1) // 2))
            self.cat_embs.append(nn.Embedding(card + 1, emb_dim))
            cat_out_dim += emb_dim

        tab_in = ple_dim + cat_out_dim
        self.has_tab = tab_in > 0
        if self.has_tab:
            self.tab_proj = nn.Sequential(
                nn.LayerNorm(tab_in),
                nn.Linear(tab_in, d_fus),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.llm_proj = nn.Sequential(
                nn.LayerNorm(llm_dim),
                nn.Dropout(dropout),
                nn.Linear(llm_dim, d_fus),
                nn.SiLU(),
            )
            self.gate = nn.Sequential(nn.Linear(d_fus * 2, d_fus), nn.Sigmoid())
            self.head = nn.Sequential(
                nn.LayerNorm(d_fus),
                nn.Dropout(dropout),
                nn.Linear(d_fus, self.out_dim),
            )
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(llm_dim),
                nn.Dropout(dropout),
                nn.Linear(llm_dim, d_fus),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_fus, self.out_dim),
            )

    def forward(
        self,
        h_llm: torch.Tensor,
        x_ple: torch.Tensor | None = None,
        x_cat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.has_tab:
            parts: list[torch.Tensor] = []
            if x_ple is not None and x_ple.shape[1] > 0:
                parts.append(x_ple.float())
            if x_cat is not None and len(self.cat_embs) > 0:
                for idx, emb in enumerate(self.cat_embs):
                    parts.append(emb(x_cat[:, idx].long().clamp(min=0, max=emb.num_embeddings - 1)))
            tab_vec = torch.cat(parts, dim=-1)
            ht = self.tab_proj(tab_vec)
            hl = self.llm_proj(h_llm.float())
            g = self.gate(torch.cat([ht, hl], dim=-1))
            return self.head(hl + g * ht)
        return self.head(h_llm.float())


class RowTextCodec:
    """Serialize tabular + free-text DataFrame rows into token IDs for any LLM tokenizer."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        max_tokens: int = 512,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_tokens = int(max_tokens)
        if getattr(self.tokenizer, "pad_token_id", None) is None:
            eos = getattr(self.tokenizer, "eos_token_id", 0)
            self.tokenizer.pad_token_id = 0 if eos is None else int(eos)

    @staticmethod
    def format_row(
        row: pd.Series,
        num_cols: list[str],
        cat_cols: list[str],
        text_cols: list[str],
    ) -> str:
        """Render a single DataFrame row into a clean key-value prompt string."""
        parts: list[str] = []
        for col in text_cols:
            val = row.get(col, "")
            if pd.notna(val) and str(val).strip():
                parts.append(f"{col}: {str(val).strip()}")
        tab_bits: list[str] = []
        for col in cat_cols:
            val = row.get(col, "")
            if pd.notna(val) and str(val).strip():
                tab_bits.append(f"{col}={str(val).strip()}")
        for col in num_cols:
            val = row.get(col, np.nan)
            if pd.notna(val):
                try:
                    tab_bits.append(f"{col}={float(val):.4g}")
                except (TypeError, ValueError):
                    tab_bits.append(f"{col}={val}")
        if tab_bits:
            parts.append("Features: " + ", ".join(tab_bits))
        return "\n".join(parts) if parts else "empty"

    def encode_dataframe(
        self,
        df: pd.DataFrame,
        num_cols: list[str],
        cat_cols: list[str],
        text_cols: list[str],
    ) -> list[dict[str, Any]]:
        """Tokenize every row of ``df`` into a list of ``input_ids`` dicts."""
        items: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            text = self.format_row(row, num_cols, cat_cols, text_cols)
            ids = self.tokenizer.encode(
                text,
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_tokens,
            )
            if not ids:
                ids = [int(self.tokenizer.pad_token_id)]
            items.append({"input_ids": ids})
        return items

    def collate(self, items: list[dict[str, Any]], device: str | torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Right-pad a batch of tokenized items into ``(input_ids, attention_mask, last_pos)``."""
        pad_id = int(self.tokenizer.pad_token_id)
        max_len = max(len(it["input_ids"]) for it in items)
        bsz = len(items)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        last_pos = torch.zeros(bsz, dtype=torch.long)
        for i, it in enumerate(items):
            seq = it["input_ids"]
            L = len(seq)
            input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
            attn_mask[i, :L] = 1
            last_pos[i] = L - 1
        return input_ids.to(device), attn_mask.to(device), last_pos.to(device)


class _ChunkedMLP(nn.Module):
    """Exact position-wise MLP wrapper that bounds activation memory on long prompts."""

    def __init__(self, mlp: nn.Module, chunk_size: int = 4096) -> None:
        super().__init__()
        self.mlp = mlp
        self.chunk_size = max(1, int(chunk_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] <= self.chunk_size or torch.is_grad_enabled():
            return self.mlp(x)
        c = self.chunk_size
        return torch.cat([self.mlp(x[:, i : i + c, :]) for i in range(0, x.shape[1], c)], dim=1)


def load_causal_lm(
    model_name: str = DEFAULT_LLM_MODEL,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Load any Hugging Face ``AutoModelForCausalLM`` and return its base hidden-state model.

    Drops ``lm_head`` so the returned module acts as a pure hidden-state encoder.
    Includes a RoPE / tied-weights compatibility shim for ``ByteDance/Ouro-*`` on
    ``transformers`` 4.5x/5.x.
    """
    _require_llm()
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    if "default" not in ROPE_INIT_FUNCTIONS:
        def _default_rope_init(config: Any, device: Any = None, seq_len: Any = None, **kwargs: Any) -> tuple[torch.Tensor, float]:
            base = float(getattr(config, "rope_theta", 1000000.0))
            partial = float(getattr(config, "partial_rotary_factor", 1.0))
            head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
            dim = int(head_dim * partial)
            inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float32) / dim)
            )
            return inv_freq, 1.0

        ROPE_INIT_FUNCTIONS["default"] = _default_rope_init

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    cfg.use_cache = False
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "sdpa"
    if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
        cfg.pad_token_id = 0

    if "ouro" in model_name.lower():
        try:
            from transformers.dynamic_module_utils import get_class_from_dynamic_module

            cls = get_class_from_dynamic_module("modeling_ouro.OuroForCausalLM", model_name)
            if isinstance(getattr(cls, "_tied_weights_keys", None), list):
                cls._tied_weights_keys = {}
        except Exception:
            pass

    try:
        full_lm = AutoModelForCausalLM.from_pretrained(
            model_name, config=cfg, trust_remote_code=True, dtype=dtype
        )
    except TypeError:
        full_lm = AutoModelForCausalLM.from_pretrained(
            model_name, config=cfg, trust_remote_code=True, torch_dtype=dtype
        )

    base = getattr(full_lm, "model", getattr(full_lm, "transformer", full_lm))
    del full_lm
    return base


class LLMDecisionBackbone(nn.Module):
    """LLM-agnostic 0-output-token decision encoder.

    Wraps any Hugging Face causal LM base model (or a lightweight synthetic ``nn.Module``
    in tests) and extracts pooled sequence representations. Automatically supports:

    * **Recurrent Universal Transformer models** (e.g., ``ByteDance/Ouro-2.6B``) whose
      layers accept ``current_ut``, returning one pooled vector per recurrent loop.
    * **Standard single-pass causal LM fallback**, returning the final hidden-state
      pooled vector (used for lightweight test stubs and future backbone evolution).
    * **Optional PEFT LoRA adapters** (both loading a pre-existing adapter and attaching
      trainable LoRA weights for ``mode="lora_text"``).
    * **Optional FP8 linear quantization** on SM 8.9+ CUDA GPUs.
    """

    def __init__(
        self,
        base_model: nn.Module,
        *,
        hidden_size: int | None = None,
        use_lora: bool = False,
        adapter_path: str | Path | None = None,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.1,
        lora_targets: list[str] | None = None,
        fp8: bool = False,
        mlp_chunk_size: int | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.hidden_size = int(
            hidden_size
            if hidden_size is not None
            else getattr(getattr(base_model, "config", None), "hidden_size", 0)
        )
        if self.hidden_size <= 0:
            raise ValueError("Could not infer hidden_size from base_model.config; pass hidden_size explicitly.")

        model: nn.Module = base_model
        if adapter_path is not None:
            _require_llm()
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_path))
            model = model.merge_and_unload()

        if use_lora:
            _require_llm()
            from peft import LoraConfig, get_peft_model

            for p in model.parameters():
                p.requires_grad_(False)
            lcfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=lora_targets or DEFAULT_LORA_TARGETS,
            )
            model = get_peft_model(model, lcfg)
        else:
            for p in model.parameters():
                p.requires_grad_(False)

        self.backbone = model
        self.to(device)

        if mlp_chunk_size is not None:
            inner = self._inner_model()
            if hasattr(inner, "layers"):
                for layer in inner.layers:
                    if hasattr(layer, "mlp") and not isinstance(layer.mlp, _ChunkedMLP):
                        layer.mlp = _ChunkedMLP(layer.mlp, mlp_chunk_size)

        self.fp8_layers = 0
        if fp8 and not use_lora and is_fp8_supported(device):
            self.fp8_layers = quantize_linear_fp8(self.backbone)

    def _inner_model(self) -> Any:
        m = self.backbone
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            return m.base_model.model
        return m

    @property
    def supports_ut_loops(self) -> bool:
        """Return True if the wrapped backbone supports Universal Transformer ``current_ut`` loops."""
        inner = self._inner_model()
        if not hasattr(inner, "layers") or len(inner.layers) == 0:
            return False
        if hasattr(getattr(inner, "config", None), "total_ut_steps"):
            return True
        sig = inspect.signature(inner.layers[0].forward)
        return "current_ut" in sig.parameters

    def _make_causal_mask(
        self,
        inner: Any,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
    ) -> Any:
        try:
            from transformers.masking_utils import create_causal_mask

            try:
                return create_causal_mask(
                    config=inner.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache=None,
                    position_ids=position_ids,
                )
            except TypeError:
                return create_causal_mask(
                    config=inner.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    past_key_values=None,
                    position_ids=position_ids,
                )
        except Exception:
            return attention_mask

    def _run_ut_chunk(
        self,
        layers: Any,
        h: torch.Tensor,
        causal_mask: Any,
        position_ids: torch.Tensor,
        position_embeddings: Any,
        current_ut: int,
    ) -> torch.Tensor:
        for layer in layers:
            h = layer(
                h,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=None,
                use_cache=False,
                cache_position=position_ids[0],
                position_embeddings=position_embeddings,
                current_ut=current_ut,
            )
        return h

    def forward_pooled(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_pos: torch.Tensor,
        *,
        k_ut: int = 2,
        use_ckpt: bool = False,
        ckpt_chunk_size: int = 8,
        pool_fn: SequenceAttnPool | None = None,
    ) -> list[torch.Tensor]:
        """Run the backbone and return a list of pooled hidden states (one per loop, or length 1)."""
        def _pool(hidden: torch.Tensor) -> torch.Tensor:
            if pool_fn is not None:
                return pool_fn(hidden, attention_mask)
            bsz = hidden.shape[0]
            return hidden[torch.arange(bsz, device=hidden.device), last_pos].float()

        if self.supports_ut_loops:
            inner = self._inner_model()
            bsz, seq_len = input_ids.shape
            inputs_embeds = inner.embed_tokens(input_ids)
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
            position_embeddings = (
                inner.rotary_emb(inputs_embeds, position_ids)
                if hasattr(inner, "rotary_emb")
                else None
            )
            causal_mask = self._make_causal_mask(inner, inputs_embeds, attention_mask, position_ids)
            layers = list(inner.layers)

            h = inputs_embeds
            pooled_steps: list[torch.Tensor] = []
            for current_ut in range(max(1, int(k_ut))):
                if use_ckpt and torch.is_grad_enabled():
                    for start in range(0, len(layers), ckpt_chunk_size):
                        chunk = layers[start : start + ckpt_chunk_size]
                        h = grad_checkpoint(
                            lambda hs, _ch=chunk, _ut=current_ut: self._run_ut_chunk(
                                _ch, hs, causal_mask, position_ids, position_embeddings, _ut
                            ),
                            h,
                            use_reentrant=False,
                        )
                else:
                    h = self._run_ut_chunk(
                        layers, h, causal_mask, position_ids, position_embeddings, current_ut
                    )
                h_norm = inner.norm(h) if hasattr(inner, "norm") else h
                pooled_steps.append(_pool(h_norm))
            return pooled_steps

        # Standard single-pass causal LM (Qwen, Llama, Mistral, or synthetic test stub)
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            use_cache=False,
        )
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return [_pool(hidden)]

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = DEFAULT_LLM_MODEL,
        *,
        adapter_path: str | Path | None = None,
        use_lora: bool = False,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.1,
        fp8: bool = False,
        mlp_chunk_size: int | None = None,
        device: str | torch.device = "cuda",
    ) -> tuple[LLMDecisionBackbone, Any]:
        """Load a Hugging Face causal LM + tokenizer and wrap it as an :class:`LLMDecisionBackbone`."""
        _require_llm()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        base = load_causal_lm(model_name, dtype=dtype)
        backbone = cls(
            base,
            use_lora=use_lora,
            adapter_path=adapter_path,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            fp8=fp8,
            mlp_chunk_size=mlp_chunk_size,
            device=device,
        )
        return backbone, tokenizer


@torch.no_grad()
def extract_llm_features(
    backbone: LLMDecisionBackbone,
    codec: RowTextCodec,
    items: list[dict[str, Any]],
    *,
    k_ut: int = 2,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Extract frozen pooled LLM representations ``[N, D * n_steps]`` for a list of tokenized rows."""
    backbone.eval()
    chunks: list[np.ndarray] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        input_ids, attn_mask, last_pos = codec.collate(batch, device=device)
        steps = backbone.forward_pooled(input_ids, attn_mask, last_pos, k_ut=k_ut, use_ckpt=False)
        concat = torch.cat(steps, dim=-1).float().cpu().numpy()
        chunks.append(concat)
    return np.vstack(chunks).astype(np.float32)


def train_llm_decision_backbone(
    backbone: LLMDecisionBackbone,
    codec: RowTextCodec,
    train_items: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    x_ple_tr: np.ndarray,
    x_cat_tr: np.ndarray,
    x_ple_ev: np.ndarray,
    x_cat_ev: np.ndarray,
    y_train: np.ndarray,
    y_eval: np.ndarray,
    cat_cardinalities: list[int],
    *,
    task: str = "classification",
    n_classes: int = 2,
    k_ut: int = 2,
    epochs: int = 4,
    batch_size: int = 4,
    lr: float = 6e-5,
    lr_head: float = 5e-4,
    use_ckpt: bool = True,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> tuple[SequenceAttnPool, AttnPoolMultimodalHead, dict[str, np.ndarray]]:
    """Fine-tune an :class:`LLMDecisionBackbone` with ``SequenceAttnPool`` + ``AttnPoolMultimodalHead``."""
    torch.manual_seed(seed)
    n_steps = max(1, int(k_ut)) if backbone.supports_ut_loops else 1
    llm_dim = backbone.hidden_size * n_steps

    pool = SequenceAttnPool(backbone.hidden_size).to(device)
    head = AttnPoolMultimodalHead(
        llm_dim=llm_dim,
        ple_dim=int(x_ple_tr.shape[1]),
        cat_cardinalities=cat_cardinalities,
        task=task,
        n_classes=n_classes,
    ).to(device)

    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    head_params = list(pool.parameters()) + list(head.parameters())
    param_groups: list[dict[str, Any]] = [{"params": head_params, "lr": lr_head, "weight_decay": 1e-2}]
    if lora_params:
        param_groups.insert(0, {"params": lora_params, "lr": lr, "weight_decay": 1e-2})

    optimizer = torch.optim.AdamW(param_groups)
    rng = np.random.default_rng(seed)
    n_tr = len(train_items)
    q_tensor = torch.tensor(QUANTILES_9, dtype=torch.float32, device=device)
    use_cuda_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    lengths = np.array([len(it["input_ids"]) for it in train_items], dtype=np.float64)

    best_loss = float("inf")
    best_pool_state = copy.deepcopy(pool.state_dict())
    best_head_state = copy.deepcopy(head.state_dict())

    for _ in range(max(1, int(epochs))):
        backbone.train()
        pool.train()
        head.train()
        # Length-bucketed batching: minimizes wasted padding tokens while preserving epoch randomness
        noisy_len = lengths + rng.uniform(-8.0, 8.0, size=n_tr)
        sorted_idx = np.argsort(noisy_len)
        batches = [sorted_idx[s : s + batch_size] for s in range(0, n_tr, batch_size)]
        rng.shuffle(batches)

        for idx in batches:
            batch_items = [train_items[int(i)] for i in idx]
            input_ids, attn_mask, last_pos = codec.collate(batch_items, device=device)
            xp = torch.from_numpy(x_ple_tr[idx]).to(device)
            xc = torch.from_numpy(x_cat_tr[idx]).to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_cuda_amp):
                steps = backbone.forward_pooled(
                    input_ids, attn_mask, last_pos, k_ut=k_ut, use_ckpt=use_ckpt, pool_fn=pool
                )
                h_llm = torch.cat(steps, dim=-1)
                out = head(h_llm, xp, xc)

            out_f = out.float()
            if task == "classification":
                yt = torch.from_numpy(y_train[idx].astype(np.int64)).to(device)
                loss = F.cross_entropy(out_f, yt, label_smoothing=0.05)
            else:
                yt = torch.from_numpy(y_train[idx].astype(np.float32)).to(device)
                q9 = reconstruct_quantiles_9(out_f)
                diff = yt.unsqueeze(-1) - q9
                pinball = torch.maximum(q_tensor.unsqueeze(0) * diff, (q_tensor.unsqueeze(0) - 1.0) * diff).mean()
                loss_pt = F.huber_loss(q9[:, 4], yt, delta=1.0)
                loss = 0.55 * pinball + 0.45 * loss_pt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            optimizer.step()

        ev_pred = predict_llm_decision_backbone(
            backbone,
            codec,
            pool,
            head,
            eval_items,
            x_ple_ev,
            x_cat_ev,
            k_ut=k_ut,
            batch_size=max(batch_size, 8),
            task=task,
            device=device,
        )
        if task == "classification":
            va_loss = float(
                F.cross_entropy(
                    torch.from_numpy(ev_pred["logits"]),
                    torch.from_numpy(y_eval.astype(np.int64)),
                ).item()
            )
        else:
            va_loss = float(np.mean((ev_pred["y_mean"] - y_eval) ** 2))
        if va_loss < best_loss:
            best_loss = va_loss
            best_pool_state = copy.deepcopy(pool.state_dict())
            best_head_state = copy.deepcopy(head.state_dict())

    pool.load_state_dict(best_pool_state)
    head.load_state_dict(best_head_state)
    final_eval = predict_llm_decision_backbone(
        backbone,
        codec,
        pool,
        head,
        eval_items,
        x_ple_ev,
        x_cat_ev,
        k_ut=k_ut,
        batch_size=max(batch_size, 8),
        task=task,
        device=device,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return pool, head, final_eval


@torch.no_grad()
def predict_llm_decision_backbone(
    backbone: LLMDecisionBackbone,
    codec: RowTextCodec,
    pool: SequenceAttnPool,
    head: AttnPoolMultimodalHead,
    items: list[dict[str, Any]],
    x_ple: np.ndarray,
    x_cat: np.ndarray,
    *,
    k_ut: int = 2,
    batch_size: int = 8,
    task: str = "classification",
    device: str | torch.device = "cpu",
) -> dict[str, np.ndarray]:
    """Run inference with a trained :class:`LLMDecisionBackbone` + attention pool + multimodal head."""
    backbone.eval()
    pool.eval()
    head.eval()
    outs: list[torch.Tensor] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        input_ids, attn_mask, last_pos = codec.collate(batch, device=device)
        xp = torch.from_numpy(x_ple[start : start + batch_size]).to(device)
        xc = torch.from_numpy(x_cat[start : start + batch_size]).to(device)
        steps = backbone.forward_pooled(
            input_ids, attn_mask, last_pos, k_ut=k_ut, use_ckpt=False, pool_fn=pool
        )
        h_llm = torch.cat(steps, dim=-1)
        outs.append(head(h_llm, xp, xc).float().cpu())

    cat_out = torch.cat(outs, dim=0)
    if task == "classification":
        return {"logits": cat_out.numpy().astype(np.float64)}
    q9 = reconstruct_quantiles_9(cat_out).numpy().astype(np.float64)
    return {"y_mean": q9[:, 4], "quantiles": q9}
