"""LLMLingua-2 context compression (``compression_method: llmlingua2``).

Pan, Wu, Jiang, Xia, Luo, Zhang, Lin, Rühle, Yang, Lin, Zhao, Qiu, Zhang.
"LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic
Prompt Compression". Findings of ACL 2024. arXiv:2403.12968.

A token classifier (``llmlingua_model``, by default
``microsoft/llmlingua-2-xlm-roberta-large-meetingbank``) scores every token of
a passage for keeping, and the passage keeps about ``compression_ratio`` of
its tokens (0.5 keeps half), in their original order. It runs through the
authors' ``llmlingua`` package (``pip install llmlingua``), imported on first
use:

    PromptCompressor(model_name=..., use_llmlingua2=True, device_map=...)
    .compress_prompt(context, rate=...) -> {"compressed_prompt": ..., ...}

Each passage is compressed on its own, so the list keeps its passages and
their order, and a passage's compression does not depend on its neighbors or
on the query (LLMLingua-2 is task-agnostic). The method is distinct from the
query-overlap sentence filter, which keeps the name ``extractive``.

Licenses (check the upstream cards before relying on them): the ``llmlingua``
package and the default checkpoint are both MIT.
"""

from __future__ import annotations

import importlib
import threading
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

#: The ``compression_method`` value that selects this module.
LLMLINGUA2_METHOD = "llmlingua2"

DEFAULT_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
DEFAULT_RATE = 0.5


class LLMLinguaUnavailable(RuntimeError):
    """The ``llmlingua`` package, or its model, cannot be loaded."""


def _device() -> str:
    """CUDA when there is one and GPUs are allowed, else the CPU.

    Not MPS: the package's default is ``cuda``, and its MPS path is untested by
    its authors.
    """
    try:
        from lasagna.core.config import rag_config

        if not rag_config.use_gpu:
            return "cpu"
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 - no torch or no config: the CPU always works
        return "cpu"


class LLMLingua2Compressor:
    """One LLMLingua-2 model, loaded on first use, compressing passages one by one."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self._compressor: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        if self._compressor is not None:
            return self._compressor
        with self._lock:
            if self._compressor is not None:
                return self._compressor
            try:
                module = importlib.import_module("llmlingua")
            except ImportError as exc:
                raise LLMLinguaUnavailable(
                    "compression_method 'llmlingua2' needs the llmlingua package "
                    "(pip install llmlingua), which is not installed"
                ) from exc
            from lasagna.core import model_downloads
            from lasagna.core.model_licenses import warn_if_restricted

            model_downloads.check(self.model_name, kind="LLMLingua-2 model")
            warn_if_restricted(self.model_name, component="LLMLingua-2 compressor")
            try:
                self._compressor = module.PromptCompressor(
                    model_name=self.model_name,
                    use_llmlingua2=True,
                    device_map=self.device or _device(),
                )
            except Exception as exc:
                raise LLMLinguaUnavailable(
                    f"Cannot load LLMLingua-2 model {self.model_name!r}: {exc}"
                ) from exc
            logger.info(f"LLMLingua-2 compressor loaded: {self.model_name}")
            return self._compressor

    def compress_one(self, text: str, rate: float) -> Tuple[str, Dict[str, Any]]:
        """``text`` compressed to about ``rate`` of its tokens, with the package's counts."""
        if not 0.0 < rate <= 1.0:
            raise ValueError(f"compression_ratio must be in (0, 1], not {rate!r}")
        if not text or not text.strip():
            return text, {"origin_tokens": 0, "compressed_tokens": 0}
        out = self._load().compress_prompt(text, rate=rate)
        compressed = out.get("compressed_prompt") if isinstance(out, dict) else None
        if not isinstance(compressed, str):
            raise LLMLinguaUnavailable(
                f"llmlingua returned {type(out).__name__} without a compressed_prompt"
            )
        return compressed, {
            "origin_tokens": out.get("origin_tokens"),
            "compressed_tokens": out.get("compressed_tokens"),
        }

    def compress(self, texts: List[str], rate: float = DEFAULT_RATE) -> List[Tuple[str, Dict]]:
        """Every passage compressed on its own, in the order given."""
        return [self.compress_one(t, rate) for t in texts]


_compressors: Dict[str, LLMLingua2Compressor] = {}
_compressors_lock = threading.Lock()


def get_llmlingua2_compressor(model_name: Optional[str] = None) -> LLMLingua2Compressor:
    """The process's compressor for ``model_name`` (one load per model)."""
    name = model_name or DEFAULT_MODEL
    with _compressors_lock:
        compressor = _compressors.get(name)
        if compressor is None:
            compressor = _compressors[name] = LLMLingua2Compressor(name)
        return compressor
