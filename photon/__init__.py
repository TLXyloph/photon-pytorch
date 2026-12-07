"""Fujitsu PHOTON (arXiv:2512.20687v2) hierarchical autoregressive language model package."""

from photon.baselines import BlockTransformerModel, VanillaLLaMAModel, VanillaOutput, build_matched_models
from photon.blocks import (
    CausalAttention,
    LayerKVCache,
    RMSNorm,
    RotaryEmbedding,
    StackKVCache,
    SwiGLUMLP,
    TransformerBlock,
    TransformerStack,
)
from photon.config import BlockTransformerConfig, PHOTONConfig, VanillaTransformerConfig
from photon.generation import (
    GenerationMetrics,
    block_generate,
    hier_generate,
    rec_generate,
    vanilla_generate,
)
from photon.model import ContextChunker, ContextConverter, PHOTONModel, PHOTONOutput

__all__ = [
    "BlockTransformerConfig",
    "BlockTransformerModel",
    "CausalAttention",
    "ContextChunker",
    "ContextConverter",
    "GenerationMetrics",
    "LayerKVCache",
    "PHOTONConfig",
    "PHOTONModel",
    "PHOTONOutput",
    "RMSNorm",
    "RotaryEmbedding",
    "StackKVCache",
    "SwiGLUMLP",
    "TransformerBlock",
    "TransformerStack",
    "VanillaLLaMAModel",
    "VanillaOutput",
    "VanillaTransformerConfig",
    "block_generate",
    "build_matched_models",
    "hier_generate",
    "rec_generate",
    "vanilla_generate",
]
