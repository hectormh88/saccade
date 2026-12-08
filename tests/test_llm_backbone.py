"""CPU unit tests for the LLM-agnostic decision backbone, multimodal heads, and FP8 helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from saccade.models.backbone import (
    AttnPoolMultimodalHead,
    GatedTabularLLMHead,
    LLMDecisionBackbone,
    RowTextCodec,
    SequenceAttnPool,
    extract_llm_features,
    predict_llm_decision_backbone,
    train_llm_decision_backbone,
)
from saccade.models.fp8 import dequantize_kv_fp8, is_fp8_supported, quantize_kv_fp8


class _DummyTokenizer:
    """Minimal duck-typed tokenizer for offline CPU tests."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        truncation: bool = True,
        max_length: int = 64,
    ) -> list[int]:
        ids = [((ord(ch) % 60) + 2) for ch in text[:max_length]]
        return ids or [1]


class _DummyStandardLM(nn.Module):
    """Minimal single-pass causal LM stub (like Qwen/Llama/Mistral)."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        h = torch.tanh(self.proj(self.emb(input_ids)))
        return SimpleNamespace(last_hidden_state=h)


class _DummyUTLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.lin = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        h: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_value: object = None,
        use_cache: bool = False,
        cache_position: torch.Tensor | None = None,
        position_embeddings: object = None,
        current_ut: int = 0,
    ) -> torch.Tensor:
        return h + 0.1 * (current_ut + 1) * torch.tanh(self.lin(h))


class _DummyUTLM(nn.Module):
    """Minimal recurrent Universal Transformer LM stub (like Ouro)."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_DummyUTLayer(hidden_size)])
        self.norm = nn.LayerNorm(hidden_size)


def test_fp8_kv_roundtrip_cpu() -> None:
    assert is_fp8_supported("cpu") is False
    t = torch.randn(2, 4, 16)
    q, scale = quantize_kv_fp8(t)
    t_rec = dequantize_kv_fp8(q, scale, dtype=torch.float32)
    assert t_rec.shape == t.shape
    assert torch.isfinite(t_rec).all()


def test_row_text_codec_and_heads() -> None:
    df = pd.DataFrame(
        {
            "price": [10.5, 25.0],
            "cat": ["book", "music"],
            "review": ["Great product, very happy!", "Could be better."],
        }
    )
    codec = RowTextCodec(_DummyTokenizer(), max_tokens=32)
    items = codec.encode_dataframe(df, ["price"], ["cat"], ["review"])
    input_ids, attn_mask, last_pos = codec.collate(items, device="cpu")
    assert input_ids.shape[0] == 2
    assert attn_mask.shape == input_ids.shape
    assert last_pos.shape == (2,)

    gated = GatedTabularLLMHead(tab_dim=6, llm_dim=16, out_dim=3)
    out = gated(torch.randn(2, 6), torch.randn(2, 16))
    assert out.shape == (2, 3)

    pool = SequenceAttnPool(16)
    pooled = pool(torch.randn(2, input_ids.shape[1], 16), attn_mask)
    assert pooled.shape == (2, 16)

    mm_head = AttnPoolMultimodalHead(llm_dim=16, ple_dim=4, cat_cardinalities=[3], task="regression")
    mm_out = mm_head(pooled, torch.randn(2, 4), torch.tensor([[0], [1]]))
    assert mm_out.shape == (2, 9)


def test_llm_decision_backbone_standard_and_ut_loops() -> None:
    df = pd.DataFrame({"review": [f"Sample review text number {i}" for i in range(12)]})
    codec = RowTextCodec(_DummyTokenizer(), max_tokens=24)
    items = codec.encode_dataframe(df, [], [], ["review"])

    # Single-pass standard LLM
    std_backbone = LLMDecisionBackbone(_DummyStandardLM(hidden_size=16), device="cpu")
    assert std_backbone.supports_ut_loops is False
    h_std = extract_llm_features(std_backbone, codec, items, k_ut=3, batch_size=4, device="cpu")
    assert h_std.shape == (12, 16)

    # Recurrent Universal Transformer LLM (k_ut=2 -> 2 * 16 = 32 dims)
    ut_backbone = LLMDecisionBackbone(_DummyUTLM(hidden_size=16), device="cpu")
    assert ut_backbone.supports_ut_loops is True
    h_ut = extract_llm_features(ut_backbone, codec, items, k_ut=2, batch_size=4, device="cpu")
    assert h_ut.shape == (12, 32)

    # Train + predict decision head end-to-end on CPU
    x_ple = np.zeros((12, 0), dtype=np.float32)
    x_cat = np.zeros((12, 0), dtype=np.int64)
    y = np.array([i % 2 for i in range(12)], dtype=np.int64)
    pool, head, ev = train_llm_decision_backbone(
        ut_backbone,
        codec,
        items[:8],
        items[8:],
        x_ple[:8],
        x_cat[:8],
        x_ple[8:],
        x_cat[8:],
        y[:8],
        y[8:],
        [],
        task="classification",
        n_classes=2,
        k_ut=2,
        epochs=2,
        batch_size=4,
        use_ckpt=False,
        device="cpu",
    )
    assert ev["logits"].shape == (4, 2)
    pred = predict_llm_decision_backbone(
        ut_backbone, codec, pool, head, items[8:], x_ple[8:], x_cat[8:], k_ut=2, device="cpu"
    )
    np.testing.assert_allclose(pred["logits"], ev["logits"], atol=1e-5)
