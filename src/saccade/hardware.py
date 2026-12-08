"""Hardware detection and execution profile selection for CPU and GPU tiers."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class HardwareProfile:
    """Recommended execution parameters for the detected compute device.

    Attributes:
        device: Resolved PyTorch device string (``"cpu"`` or ``"cuda"``).
        vram_gb: Available GPU memory in GiB (``0.0`` on CPU).
        fp8: Whether FP8 inference quantization is supported and enabled.
        batch_size: Default inference batch size for backbone forward passes.
        max_tokens: Maximum token budget per micro-batch during LoRA training.
        use_ckpt: Whether gradient checkpointing is enabled during LoRA training.
        ckpt_chunk_size: Number of transformer layers per checkpoint chunk.
        mlp_chunk_size: Token chunking size for backbone MLP layers (``0`` disables chunking).
        default_mode: Default Saccade execution mode for this hardware tier.
    """

    device: str
    vram_gb: float
    fp8: bool
    batch_size: int
    max_tokens: int
    use_ckpt: bool
    ckpt_chunk_size: int
    mlp_chunk_size: int
    default_mode: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation of the hardware profile."""
        return asdict(self)


def _check_fp8_support() -> bool:
    """Return True if CUDA FP8 quantization is supported on the current GPU."""
    from saccade.models.fp8 import is_fp8_supported

    return bool(is_fp8_supported())


def detect_hardware_profile(device: str = "auto") -> HardwareProfile:
    """Detect available compute hardware and return an optimized :class:`HardwareProfile`.

    Args:
        device: Target device selector (``"auto"``, ``"cpu"``, or ``"cuda"``).

    Returns:
        A frozen :class:`HardwareProfile` tuned for CPU-only, low-VRAM GPU (<12 GiB),
        mid-VRAM GPU (12–19 GiB), or high-VRAM GPU (>=20 GiB).
    """
    use_cuda = (device != "cpu") and torch.cuda.is_available()
    if not use_cuda:
        return HardwareProfile(
            device="cpu",
            vram_gb=0.0,
            fp8=False,
            batch_size=4,
            max_tokens=1536,
            use_ckpt=True,
            ckpt_chunk_size=4,
            mlp_chunk_size=256,
            default_mode="tabular_only",
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = round(float(props.total_memory) / (1024.0**3), 1)
    fp8_ok = _check_fp8_support()

    if vram_gb >= 20.0:
        return HardwareProfile(
            device="cuda",
            vram_gb=vram_gb,
            fp8=fp8_ok,
            batch_size=16,
            max_tokens=4096,
            use_ckpt=True,
            ckpt_chunk_size=16,
            mlp_chunk_size=0,
            default_mode="auto",
        )
    if vram_gb >= 12.0:
        return HardwareProfile(
            device="cuda",
            vram_gb=vram_gb,
            fp8=fp8_ok,
            batch_size=12,
            max_tokens=3072,
            use_ckpt=True,
            ckpt_chunk_size=12,
            mlp_chunk_size=0,
            default_mode="auto",
        )
    return HardwareProfile(
        device="cuda",
        vram_gb=vram_gb,
        fp8=fp8_ok,
        batch_size=4,
        max_tokens=1536,
        use_ckpt=True,
        ckpt_chunk_size=4,
        mlp_chunk_size=256,
        default_mode="auto",
    )
