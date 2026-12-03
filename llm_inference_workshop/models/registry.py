"""Central registry of supported decoder model families and engine capabilities."""

from dataclasses import dataclass, field
from importlib import import_module
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ModelSpec:
    """Declare loader path and runtime capabilities for a checkpoint ``model_type``."""

    model_type: str
    family: str
    loader: str
    supports_qk_norm: bool = False
    supports_expert_parallel: bool = False
    requires_separate_mlp: bool = False
    supports_mlx: bool = False
    supports_packed_qkv: bool = True
    supports_fused_residual_norm: bool = True
    supports_flash_graph: bool = True
    chat_template_kwargs: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen3": ModelSpec(
        model_type="qwen3",
        family="Qwen3",
        loader="llm_inference_workshop.models.qwen3:Qwen3ForCausalLM",
        supports_qk_norm=True,
        supports_mlx=True,
        chat_template_kwargs=MappingProxyType({"enable_thinking": False}),
    ),
    "qwen3_moe": ModelSpec(
        model_type="qwen3_moe",
        family="Qwen3-MoE",
        loader="llm_inference_workshop.models.qwen3_moe:Qwen3MoEForCausalLM",
        supports_qk_norm=True,
        supports_expert_parallel=True,
        requires_separate_mlp=True,
        supports_flash_graph=False,
        chat_template_kwargs=MappingProxyType({"enable_thinking": False}),
    ),
    "llama": ModelSpec(
        model_type="llama",
        family="Llama 3",
        loader="llm_inference_workshop.models.llama3:LlamaForCausalLM",
        supports_mlx=True,
    ),
    "qwen2": ModelSpec(
        model_type="qwen2",
        family="Qwen2 / Qwen2.5",
        loader="llm_inference_workshop.models.qwen2:Qwen2ForCausalLM",
        supports_mlx=True,
    ),
    "mistral": ModelSpec(
        model_type="mistral",
        family="Mistral",
        loader="llm_inference_workshop.models.mistral:MistralForCausalLM",
        supports_mlx=True,
    ),
    "gemma2": ModelSpec(
        model_type="gemma2",
        family="Gemma 2",
        loader="llm_inference_workshop.models.gemma:Gemma2ForCausalLM",
        supports_fused_residual_norm=False,
        supports_flash_graph=False,
    ),
    "gemma3_text": ModelSpec(
        model_type="gemma3_text",
        family="Gemma 3",
        loader="llm_inference_workshop.models.gemma:Gemma3ForCausalLM",
        supports_qk_norm=True,
        supports_fused_residual_norm=False,
        supports_flash_graph=False,
    ),
    "inkling2_loop_text": ModelSpec(
        model_type="inkling2_loop_text",
        family="Inkling-2-Loop",
        loader="llm_inference_workshop.models.inkling2:Inkling2LoopForCausalLM",
        requires_separate_mlp=True,
        supports_packed_qkv=False,
        supports_fused_residual_norm=False,
        supports_flash_graph=False,
    ),
    "inkling2_loop": ModelSpec(
        model_type="inkling2_loop",
        family="Inkling-2-Loop",
        loader="llm_inference_workshop.models.inkling2:Inkling2LoopForCausalLM",
        requires_separate_mlp=True,
        supports_packed_qkv=False,
        supports_fused_residual_norm=False,
        supports_flash_graph=False,
    ),
}

SUPPORTED_MODEL_TYPES: tuple[str, ...] = tuple(MODEL_REGISTRY.keys())
SUPPORTED_MLX_MODEL_TYPES: tuple[str, ...] = tuple(
    spec.model_type for spec in MODEL_REGISTRY.values() if spec.supports_mlx
)


def get_model_spec(model_type: str) -> ModelSpec:
    """Look up a registered ``ModelSpec`` or raise a clear ``ValueError``."""
    spec = MODEL_REGISTRY.get(model_type)
    if spec is None:
        raise ValueError(f"unsupported model type: {model_type}")
    return spec


def resolve_model_class(model_type: str):
    """Lazily import and return the causal LM class registered for ``model_type``."""
    spec = get_model_spec(model_type)
    module_name, _, class_name = spec.loader.partition(":")
    module = import_module(module_name)
    return getattr(module, class_name)
