"""Offline tests for new model families (Qwen2, Mistral, Gemma 2/3, Inkling-2-Loop), registry, and logical KV length."""

import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from tests import create_tiny_decoder_checkpoint, create_tiny_tokenizer, mlx_available, mps_available
from llm_inference_workshop.cli import read_config
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend, QKVProjection
from llm_inference_workshop.engine.attention.flash import flash_attention
from llm_inference_workshop.engine.attention.online import paged_attention
from llm_inference_workshop.engine.attention.sdpa import sdpa_attention
from llm_inference_workshop.engine.attention.standard import standard_attention
from llm_inference_workshop.engine.compression.formats import pack_modelopt_mxfp8, pack_modelopt_nvfp4
from llm_inference_workshop.engine.compression.kv import QuantizedKVCache
from llm_inference_workshop.engine.kv_cache import KVCacheAllocation
from llm_inference_workshop.engine.kv_cache.contiguous import ContiguousKVCache
from llm_inference_workshop.engine.kv_cache.paged import PagePool, PagedKVCache
from llm_inference_workshop.engine.prefix import PrefixStrategy
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.models.config import ModelConfig
from llm_inference_workshop.models.gemma import Gemma2ForCausalLM, Gemma3ForCausalLM
from llm_inference_workshop.models.inkling2 import Inkling2LoopForCausalLM
from llm_inference_workshop.models.mistral import MistralForCausalLM
from llm_inference_workshop.models.qwen2 import Qwen2ForCausalLM
from llm_inference_workshop.models.registry import MODEL_REGISTRY, get_model_spec, resolve_model_class

REPO_ROOT = Path(__file__).resolve().parent.parent


def _create_qwen2_checkpoint(directory: Path, *, sliding_window=None, seed=11) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    vocab_tbl = {"<unk>": 0, "<pad>": 1, "<eos>": 2}
    for i, ch in enumerate("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ", start=3):
        vocab_tbl[ch] = i
    (directory / "vocab.json").write_text(json.dumps(vocab_tbl), encoding="utf-8")
    (directory / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer", "unk_token": "<unk>", "pad_token": "<pad>", "eos_token": "<eos>"}),
        encoding="utf-8",
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden, inter, heads, kv_heads, head_dim, layers, vocab = 48, 96, 4, 2, 12, 2, 96
    config = {
        "model_type": "qwen2",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "use_sliding_window": sliding_window is not None,
        "sliding_window": sliding_window,
        "max_window_layers": 1 if sliding_window is not None else None,
        "tie_word_embeddings": True,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "torch_dtype": "float32",
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def rw(shape, s=0.14):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * s

    def nw(w):
        return 1.0 + torch.randn((w,), generator=gen, dtype=torch.float32) * 0.05

    q_w, kv_w = heads * head_dim, kv_heads * head_dim
    tensors = {"model.embed_tokens.weight": rw((vocab, hidden), 0.2), "model.norm.weight": nw(hidden)}
    for i in range(layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = nw(hidden)
        tensors[f"{p}.self_attn.q_proj.weight"] = rw((q_w, hidden))
        tensors[f"{p}.self_attn.q_proj.bias"] = rw((q_w,), 0.05)
        tensors[f"{p}.self_attn.k_proj.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.self_attn.k_proj.bias"] = rw((kv_w,), 0.05)
        tensors[f"{p}.self_attn.v_proj.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.self_attn.v_proj.bias"] = rw((kv_w,), 0.05)
        tensors[f"{p}.self_attn.o_proj.weight"] = rw((hidden, q_w))
        tensors[f"{p}.post_attention_layernorm.weight"] = nw(hidden)
        tensors[f"{p}.mlp.gate_proj.weight"] = rw((inter, hidden))
        tensors[f"{p}.mlp.up_proj.weight"] = rw((inter, hidden))
        tensors[f"{p}.mlp.down_proj.weight"] = rw((hidden, inter))
    save_file(tensors, str(directory / "model.safetensors"))
    return directory


def _create_mistral_checkpoint(directory: Path, *, sliding_window=3, seed=21) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    create_tiny_tokenizer(directory, vocab_size=96)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden, inter, heads, kv_heads, head_dim, layers, vocab = 48, 96, 4, 2, 12, 2, 96
    config = {
        "model_type": "mistral",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_window": sliding_window,
        "tie_word_embeddings": False,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "torch_dtype": "float32",
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def rw(shape, s=0.14):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * s

    def nw(w):
        return 1.0 + torch.randn((w,), generator=gen, dtype=torch.float32) * 0.05

    q_w, kv_w = heads * head_dim, kv_heads * head_dim
    tensors = {
        "model.embed_tokens.weight": rw((vocab, hidden), 0.2),
        "model.norm.weight": nw(hidden),
        "lm_head.weight": rw((vocab, hidden), 0.2),
    }
    for i in range(layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = nw(hidden)
        tensors[f"{p}.self_attn.q_proj.weight"] = rw((q_w, hidden))
        tensors[f"{p}.self_attn.k_proj.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.self_attn.v_proj.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.self_attn.o_proj.weight"] = rw((hidden, q_w))
        tensors[f"{p}.post_attention_layernorm.weight"] = nw(hidden)
        tensors[f"{p}.mlp.gate_proj.weight"] = rw((inter, hidden))
        tensors[f"{p}.mlp.up_proj.weight"] = rw((inter, hidden))
        tensors[f"{p}.mlp.down_proj.weight"] = rw((hidden, inter))
    save_file(tensors, str(directory / "model.safetensors"))
    return directory


def _create_gemma_checkpoint(directory: Path, *, model_type: str, seed: int = 31) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    create_tiny_tokenizer(directory, vocab_size=96)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hidden, inter, heads, kv_heads, head_dim, layers, vocab = 48, 96, 4, 2, 16, 3, 96
    config = {
        "model_type": model_type,
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "rope_theta": 100000.0 if model_type == "gemma3_text" else 10000.0,
        "rope_scaling": {"rope_type": "linear", "factor": 2.0} if model_type == "gemma3_text" else None,
        "rope_local_base_freq": 10000.0 if model_type == "gemma3_text" else None,
        "sliding_window": 3,
        "sliding_window_pattern": 3 if model_type == "gemma3_text" else None,
        "query_pre_attn_scalar": 16,
        "attn_logit_softcapping": 8.0 if model_type == "gemma2" else None,
        "final_logit_softcapping": 12.0 if model_type == "gemma2" else None,
        "tie_word_embeddings": True,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "torch_dtype": "float32",
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def rw(shape, s=0.12):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * s

    def unit_nw(w):
        return torch.randn((w,), generator=gen, dtype=torch.float32) * 0.05

    q_w, kv_w = heads * head_dim, kv_heads * head_dim
    tensors = {"model.embed_tokens.weight": rw((vocab, hidden), 0.15), "model.norm.weight": unit_nw(hidden)}
    for i in range(layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = unit_nw(hidden)
        tensors[f"{p}.post_attention_layernorm.weight"] = unit_nw(hidden)
        tensors[f"{p}.pre_feedforward_layernorm.weight"] = unit_nw(hidden)
        tensors[f"{p}.post_feedforward_layernorm.weight"] = unit_nw(hidden)
        tensors[f"{p}.self_attn.q_proj.weight"] = rw((q_w, hidden))
        tensors[f"{p}.self_attn.k_proj.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.self_attn.v_proj.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.self_attn.o_proj.weight"] = rw((hidden, q_w))
        if model_type == "gemma3_text":
            tensors[f"{p}.self_attn.q_norm.weight"] = unit_nw(head_dim)
            tensors[f"{p}.self_attn.k_norm.weight"] = unit_nw(head_dim)
        tensors[f"{p}.mlp.gate_proj.weight"] = rw((inter, hidden))
        tensors[f"{p}.mlp.up_proj.weight"] = rw((inter, hidden))
        tensors[f"{p}.mlp.down_proj.weight"] = rw((hidden, inter))
    save_file(tensors, str(directory / "model.safetensors"))
    return directory


def _create_inkling2_checkpoint(directory: Path, *, seed: int = 51) -> Path:
    """Create an offline synthetic Inkling-2-Mini checkpoint using raw HF multimodal/NVFP4+MXFP8 layout."""
    directory.mkdir(parents=True, exist_ok=True)
    create_tiny_tokenizer(directory, vocab_size=80)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    hidden, num_layers = 32, 6
    heads, kv_heads, head_dim = 4, 2, 8
    block_size, loop_start, loop_end, loop_passes = 2, 2, 4, 2
    num_experts, top_k, moe_inter = 4, 2, 32
    vocab_size, unpadded_vocab_size = 88, 80
    rel_extent, sliding_window, conv_kernel = 16, 4, 3

    config = {
        "model_type": "inkling2_loop",
        "torch_dtype": "float32",
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "vocab_size": vocab_size,
            "unpadded_vocab_size": unpadded_vocab_size,
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "swa_num_attention_heads": heads,
            "swa_num_key_value_heads": kv_heads,
            "swa_head_dim": head_dim,
            "sliding_window_size": sliding_window,
            "d_rel": 8,
            "rel_extent": rel_extent,
            "log_scaling_n_floor": 4,
            "log_scaling_alpha": 0.1,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-6,
            "sconv_kernel_size": conv_kernel,
            "moe_intermediate_size": moe_inter,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": top_k,
            "route_scale": 2.0,
            "n_layers_per_attn_res_block": block_size,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 10.0,
            "final_logit_softcapping": 9.0,
            "layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
            "loop_config": {
                "core_start": loop_start,
                "core_end": loop_end,
                "num_passes": loop_passes,
                "gate_rank": 8,
                "is_varloop": False,
            },
            "pad_token_id": 1,
            "eos_token_id": 2,
        },
        "vision_config": {"model_type": "inkling2_vision", "text_hidden_size": hidden},
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    def rw(shape, s=0.12):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * s

    def nw(w):
        return 1.0 + torch.randn((w,), generator=gen, dtype=torch.float32) * 0.05

    q_w, kv_w = heads * head_dim, kv_heads * head_dim
    num_loop_layers = loop_end - loop_start

    tensors = {
        "model.llm.embed.weight": rw((vocab_size, hidden), 0.15),
        "model.llm.embed_norm.weight": nw(hidden),
        "model.llm.norm.weight": nw(hidden),
        "model.llm.unembed.weight": rw((vocab_size, hidden), 0.15),
        "model.llm.attn_res.output_query": rw((hidden,), 0.05),
        "model.llm.middle_cycle_cross_pass_queries": rw((2 * num_loop_layers, hidden), 0.05),
        "model.llm.middle_cycle_cross_pass_kv_queries": rw((2 * num_loop_layers, hidden), 0.05),
        # Vision tower tensor that must be ignored cleanly on load.
        "model.visual.backbone.dummy": torch.ones((4, 4), dtype=torch.float32),
    }
    for i in range(1, num_layers):
        tensors[f"model.llm.attn_res.attn_queries.{i - 1}"] = (
            rw((3, hidden), 0.05) if config["text_config"]["layer_types"][i] == "hybrid" else rw((hidden,), 0.05)
        )
    for i in range(num_layers):
        tensors[f"model.llm.attn_res.mlp_queries.{i}"] = rw((hidden,), 0.05)
        p = f"model.llm.layers.{i}"
        is_full = config["text_config"]["layer_types"][i] == "hybrid"
        extent = rel_extent if is_full else sliding_window
        if is_full:
            tensors[f"{p}.q_input_norm.weight"] = nw(hidden)
            tensors[f"{p}.k_input_norm.weight"] = nw(hidden)
            tensors[f"{p}.v_input_norm.weight"] = nw(hidden)
        else:
            tensors[f"{p}.attn_norm.weight"] = nw(hidden)
        tensors[f"{p}.mlp_norm.weight"] = nw(hidden)
        tensors[f"{p}.attn.wq_du.weight"] = rw((q_w, hidden))
        tensors[f"{p}.attn.wk_dv.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.attn.wv_dv.weight"] = rw((kv_w, hidden))
        tensors[f"{p}.attn.wo_ud.weight"] = rw((hidden, q_w))
        tensors[f"{p}.attn.gate_attn.weight"] = rw((q_w, hidden))
        tensors[f"{p}.attn.attn_sink_proj.weight"] = rw((heads, hidden), 0.05)
        tensors[f"{p}.attn.q_l2_clip.scale"] = nw(heads * head_dim).view(heads, head_dim)
        tensors[f"{p}.attn.rel_l2_clip.scale"] = nw(heads * 8).view(heads, 8)
        tensors[f"{p}.attn.wr_du.weight"] = rw((heads * 8, hidden))
        tensors[f"{p}.attn.rel_logits_proj.proj"] = rw((8, extent), 0.05)
        if is_full:
            for ks in ("k_sconv", "v_sconv"):
                tensors[f"{p}.attn.{ks}.static_w"] = rw((conv_kernel, kv_w), 0.05)
                tensors[f"{p}.attn.{ks}.weight_proj"] = rw((kv_heads * conv_kernel, hidden), 0.05)
        else:
            tensors[f"{p}.attn.k_sconv.weight"] = rw((kv_w, 1, conv_kernel), 0.05)
            tensors[f"{p}.attn.v_sconv.weight"] = rw((kv_w, 1, conv_kernel), 0.05)
        tensors[f"{p}.attn_sconv.weight"] = rw((hidden, 1, conv_kernel), 0.05)
        tensors[f"{p}.mlp_sconv.weight"] = rw((hidden, 1, conv_kernel), 0.05)

        if loop_start <= i < loop_end:
            for cname in ("attn", "k", "v", "mlp"):
                tensors[f"{p}.controllers.{cname}.down_weight"] = rw((8, 2 * hidden), 0.05)
                tensors[f"{p}.controllers.{cname}.forget_weight"] = rw((hidden, 8), 0.05)
                tensors[f"{p}.controllers.{cname}.gain_weight"] = rw((hidden, 8), 0.05)

        tensors[f"{p}.mlp.gate.weight"] = rw((num_experts, hidden), 0.1)
        tensors[f"{p}.mlp.gate.bias"] = rw((num_experts,), 0.02)
        w13_packed = rw((num_experts, 2 * moe_inter, hidden), 0.08)
        w2_dense = rw((num_experts, hidden, moe_inter), 0.08)
        q13, s13, a13, d13 = pack_modelopt_nvfp4(w13_packed)
        tensors[f"{p}.mlp.experts.w13_weight"] = q13
        tensors[f"{p}.mlp.experts.w13_weight_scale"] = s13
        tensors[f"{p}.mlp.experts.w13_weight_amax"] = a13
        tensors[f"{p}.mlp.experts.w13_weight_outer_scale_denominator"] = d13
        q2, s2 = pack_modelopt_mxfp8(w2_dense)
        tensors[f"{p}.mlp.experts.w2_weight"] = q2
        tensors[f"{p}.mlp.experts.w2_weight_scale"] = s2

    save_file(tensors, str(directory / "model.safetensors"))
    return directory


class ModelRegistryAndLogicalLengthTest(unittest.TestCase):
    def test_registry_and_logical_length_eviction_tracking(self):
        self.assertGreaterEqual(len(MODEL_REGISTRY), 8)
        self.assertEqual(resolve_model_class("qwen2"), Qwen2ForCausalLM)
        self.assertEqual(resolve_model_class("mistral"), MistralForCausalLM)
        self.assertEqual(resolve_model_class("gemma2"), Gemma2ForCausalLM)
        self.assertEqual(resolve_model_class("gemma3_text"), Gemma3ForCausalLM)
        self.assertEqual(resolve_model_class("inkling2_loop"), Inkling2LoopForCausalLM)
        self.assertFalse(get_model_spec("inkling2_loop_text").supports_packed_qkv)
        with self.assertRaises(ValueError):
            get_model_spec("unknown-model")

        for cache in (
            ContiguousKVCache(),
            QuantizedKVCache(),
            PagedKVCache(PagePool(page_size=4, capacity=16)),
        ):
            k = torch.randn(1, 2, 5, 8)
            v = torch.randn(1, 2, 5, 8)
            cache.update(k, v, 0)
            self.assertEqual(cache.get_seq_length(0), 5)
            self.assertEqual(cache.get_logical_length(0), 5)
            cache.record_eviction(0, 3)
            self.assertEqual(cache.get_seq_length(0), 5)
            self.assertEqual(cache.get_logical_length(0), 8)
            forked = cache.fork(5)
            self.assertEqual(forked.get_logical_length(0), 8)
            cache.close()
            forked.close()
            self.assertEqual(cache.get_logical_length(0), 0)

    def test_new_xml_presets_parse_cleanly(self):
        for name in ("qwen2.5-0.5b.xml", "mistral-7b.xml", "gemma3-1b.xml", "inkling2-mini.xml"):
            req = read_config(REPO_ROOT / "configs" / name)
            self.assertGreater(req.max_new_tokens, 0)


class NewModelFamiliesTest(unittest.TestCase):
    def test_qwen2_qkv_biases_engines_and_mlx_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _create_qwen2_checkpoint(Path(tmp) / "qwen2", sliding_window=4)
            prompt = "abc def ghi"
            configs = [
                EngineConfig(model_id=str(ckpt), device="cpu", qkv_projection="separate", attention=AttentionBackend.STANDARD),
                EngineConfig(model_id=str(ckpt), device="cpu", qkv_projection="packed", attention=AttentionBackend.SDPA),
                EngineConfig(model_id=str(ckpt), device="cpu", kv_cache=KVCacheAllocation.PAGED, attention=AttentionBackend.PAGED),
            ]
            baseline = None
            for cfg in configs:
                with InferenceEngine.from_pretrained(cfg, device="cpu") as runner:
                    out = runner.generate([prompt, "xy zw"], 6)
                    if baseline is None:
                        baseline = out
                    else:
                        self.assertEqual(out, baseline, msg=str(cfg))

            if mlx_available():
                mlx_cfg = EngineConfig(
                    model_id=str(ckpt), device="mlx", qkv_projection="packed", attention=AttentionBackend.SDPA,
                )
                with InferenceEngine.from_pretrained(mlx_cfg, device="mlx") as mlx_runner:
                    self.assertEqual(mlx_runner.generate([prompt, "xy zw"], 6), baseline)

    def test_mistral_sliding_window_isolation_flash_rejection_and_mlx_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _create_mistral_checkpoint(Path(tmp) / "mistral", sliding_window=3)
            model = MistralForCausalLM.from_pretrained(ckpt, qkv_projection=QKVProjection.SEPARATE)
            ids_a = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]])
            ids_b = torch.tensor([[77, 20, 30, 40, 50, 60, 70, 80]])
            # With 2 layers and sliding_window=3, token 0 cannot influence positions >= 1 + 2 * (3 - 1) = 5.
            pos = torch.arange(ids_a.size(1)).unsqueeze(0)
            h_a = model.model.layers[0].input_layernorm(model.model.embed_tokens(ids_a))
            h_b = model.model.layers[0].input_layernorm(model.model.embed_tokens(ids_b))
            rope = model.model.rotary_emb(h_a, pos)
            for kernel in (standard_attention, sdpa_attention):
                attn_a = model.model.layers[0].self_attn(
                    h_a, rope, attention_kernel=kernel,
                    cache=None, cache_position=pos[0], attention_mask=None, metadata=None,
                )
                attn_b = model.model.layers[0].self_attn(
                    h_b, rope, attention_kernel=kernel,
                    cache=None, cache_position=pos[0], attention_mask=None, metadata=None,
                )
                self.assertTrue(torch.allclose(attn_a[:, 3:], attn_b[:, 3:], atol=1e-5, rtol=1e-5))
                out_a = model(ids_a, use_cache=False, attention_kernel=kernel).logits
                out_b = model(ids_b, use_cache=False, attention_kernel=kernel).logits
                self.assertTrue(torch.allclose(out_a[:, 5:], out_b[:, 5:], atol=1e-5, rtol=1e-5))

            with self.assertRaisesRegex(ValueError, "sliding_window"):
                flash_attention(
                    torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8),
                    layer_idx=0, cache=None, cache_position=torch.arange(4),
                    attention_mask=None, scale=0.25, metadata=None, sliding_window=3,
                )

            prompt = "tok5 tok10 tok15 tok20 tok25"
            with InferenceEngine.from_pretrained(
                EngineConfig(model_id=str(ckpt), device="cpu", attention=AttentionBackend.STANDARD),
                device="cpu",
            ) as std_runner:
                expected = std_runner.generate([prompt], 6)
            for cfg in (
                EngineConfig(model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA),
                EngineConfig(model_id=str(ckpt), device="cpu", kv_cache=KVCacheAllocation.PAGED, attention=AttentionBackend.PAGED),
            ):
                with InferenceEngine.from_pretrained(cfg, device="cpu") as runner:
                    self.assertEqual(runner.generate([prompt], 6), expected)
            if mlx_available():
                with InferenceEngine.from_pretrained(
                    EngineConfig(model_id=str(ckpt), device="mlx", attention=AttentionBackend.SDPA),
                    device="mlx",
                ) as mlx_runner:
                    self.assertEqual(mlx_runner.generate([prompt], 6), expected)

    def test_gemma2_and_gemma3_features_softcap_and_engines(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model_type, cls in (("gemma2", Gemma2ForCausalLM), ("gemma3_text", Gemma3ForCausalLM)):
                ckpt = _create_gemma_checkpoint(Path(tmp) / model_type, model_type=model_type)
                model = cls.from_pretrained(ckpt, qkv_projection=QKVProjection.PACKED)
                ids = torch.tensor([[8, 12, 16, 20, 24, 28]])
                full_logits = model(ids, use_cache=False, attention_kernel=sdpa_attention).logits
                if model.config.final_logit_softcapping is not None:
                    self.assertLessEqual(
                        full_logits.abs().max().item(),
                        model.config.final_logit_softcapping + 1e-5,
                    )
                cache = ContiguousKVCache()
                model(ids[:, :4], past_key_values=cache, use_cache=True, attention_kernel=standard_attention)
                step_logits = model(
                    ids[:, 4:], past_key_values=cache, use_cache=True, attention_kernel=standard_attention
                ).logits
                self.assertTrue(torch.allclose(full_logits[:, 4:], step_logits, atol=1e-4, rtol=1e-4))

                prompt = "tok5 tok9 tok14 tok19"
                with InferenceEngine.from_pretrained(
                    EngineConfig(model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA, mlp="packed"),
                    device="cpu",
                ) as runner:
                    texts = runner.generate([prompt, "tok3 tok7"], 5)
                    self.assertEqual(len(texts), 2)

                with self.assertRaisesRegex(ValueError, "separate residual"):
                    InferenceEngine.from_pretrained(
                        EngineConfig(model_id=str(ckpt), device="cpu", residual_norm="fused"),
                        device="cpu",
                    )

    def test_inkling2_loop_raw_nvfp4_mxfp8_and_looped_cache_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _create_inkling2_checkpoint(Path(tmp) / "inkling2_mini")
            cfg = ModelConfig.from_directory(ckpt)
            self.assertEqual(cfg.model_type, "inkling2_loop_text")
            self.assertEqual(cfg.total_num_hidden_layers, 8)

            model = Inkling2LoopForCausalLM.from_pretrained(ckpt)
            ids = torch.tensor([[6, 11, 17, 23, 29, 35, 41]])
            uncached_logits = model(ids, use_cache=False).logits
            self.assertEqual(uncached_logits.shape, (1, 7, 80))
            self.assertLessEqual(uncached_logits.abs().max().item(), cfg.final_logit_softcapping + 1e-5)

            for cache_cls in (ContiguousKVCache, lambda: PagedKVCache(PagePool(4, 128))):
                cache = cache_cls()
                prefill_logits = model(ids[:, :4], past_key_values=cache, use_cache=True).logits
                self.assertTrue(torch.allclose(uncached_logits[:, :4], prefill_logits, atol=1e-4, rtol=1e-4))
                self.assertEqual(cache.get_seq_length(0), 4)
                self.assertEqual(cache.get_seq_length(7), 4)
                tail_logits = []
                for pos in range(4, 7):
                    tail_logits.append(model(ids[:, pos:pos + 1], past_key_values=cache, use_cache=True).logits)
                stacked_tail = torch.cat(tail_logits, dim=1)
                self.assertTrue(torch.allclose(uncached_logits[:, 4:], stacked_tail, atol=1e-4, rtol=1e-4))
                cache.close()

            with self.assertRaisesRegex(ValueError, "FlashAttention"):
                model(ids[:, :2], attention_kernel=flash_attention)

            prompts = ["tok6 tok11 tok17 tok23", "tok6 tok11 tok19 tok31"]
            with InferenceEngine.from_pretrained(
                EngineConfig(
                    model_id=str(ckpt), device="cpu", qkv_projection="separate", mlp="separate",
                    attention=AttentionBackend.STANDARD,
                ),
                device="cpu",
            ) as base_runner:
                expected = base_runner.generate(prompts, 4)
            with InferenceEngine.from_pretrained(
                EngineConfig(
                    model_id=str(ckpt), device="cpu", qkv_projection="separate", mlp="separate",
                    kv_cache=KVCacheAllocation.PAGED, attention=AttentionBackend.PAGED,
                    prefix=PrefixStrategy.APC, page_size=4, input_layout="packed",
                ),
                device="cpu",
            ) as paged_runner:
                self.assertEqual(paged_runner.generate(prompts, 4), expected)


if __name__ == "__main__":
    unittest.main()
