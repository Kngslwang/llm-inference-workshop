"""Tests for Wave 2 lossless speculative decoding, tree attention, KV compaction, and Web telemetry."""

import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener

from safetensors.torch import save_file
import torch

from tests import (
    REPO_ROOT,
    create_tiny_decoder_checkpoint,
    create_tiny_qwen3_checkpoint,
    create_tiny_tokenizer,
    mlx_available,
)
from tests.test_model_families import _create_gemma_checkpoint, _create_inkling2_checkpoint
from llm_inference_workshop.cli import read_config
from llm_inference_workshop.config import CompressionConfig, EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend
from llm_inference_workshop.engine.attention.flash import flash_attention
from llm_inference_workshop.engine.attention.online import paged_attention
from llm_inference_workshop.engine.attention.sdpa import sdpa_attention
from llm_inference_workshop.engine.attention.standard import standard_attention
from llm_inference_workshop.engine.compression.kv import QuantizedKVCache
from llm_inference_workshop.engine.decoding.speculative import (
    DraftTree,
    EagleHeadAdapter,
    MedusaHeadAdapter,
    TreeAttentionMetadata,
)
from llm_inference_workshop.engine.kv_cache import KVCacheAllocation
from llm_inference_workshop.engine.kv_cache.contiguous import ContiguousKVCache
from llm_inference_workshop.engine.kv_cache.paged import PagePool, PagedKVCache
from llm_inference_workshop.engine.parallelism import ParallelismStrategy
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.models.config import ModelConfig
from llm_inference_workshop.models.qwen3 import Qwen3ForCausalLM
from llm_inference_workshop.utils.tokenizer import load_tokenizer
from llm_inference_workshop.web.__main__ import WebServer
from llm_inference_workshop.web.inference import InferenceService


def _run_tokens(engine: InferenceEngine, prompt_ids: list[int], max_new_tokens: int) -> dict:
    tokens = torch.tensor([prompt_ids], dtype=torch.long)
    req_id = engine.submit_tokens(tokens, max_new_tokens, ignore_eos=True)
    out_ids: list[int] = []
    draft_tokens = 0
    accepted_tokens = 0
    decode_steps = 0
    decode_emitted = 0
    prefill_seen = False
    while engine.has_work:
        for ev in engine.step():
            if ev.request_id != req_id:
                continue
            if ev.token_id is not None:
                out_ids.append(ev.token_id)
                if prefill_seen:
                    decode_emitted += 1
            if not prefill_seen:
                prefill_seen = True
            draft_tokens += ev.draft_tokens
            accepted_tokens += ev.accepted_tokens
            decode_steps += ev.decode_steps
    return {
        "output": out_ids,
        "draft_tokens": draft_tokens,
        "accepted_tokens": accepted_tokens,
        "decode_steps": decode_steps,
        "decode_emitted": decode_emitted,
        "acceptance_rate": (accepted_tokens / draft_tokens) if draft_tokens > 0 else 0.0,
        "tokens_per_step": (decode_emitted / decode_steps) if decode_steps > 0 else 0.0,
    }


def _create_cyclic_qwen3_checkpoint(
    directory: Path,
    cycle: tuple[int, ...] = (10, 11, 12, 13, 14),
    *,
    vocab_size: int = 64,
    hidden_size: int = 64,
) -> Path:
    """Build a tiny Qwen3 checkpoint whose layers act as a clean residual pass for exact cyclic tokens."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    create_tiny_tokenizer(directory, vocab_size=vocab_size)
    config = {
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden_size // 4,
        "max_position_embeddings": 256,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": None,
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "torch_dtype": "float32",
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    model = Qwen3ForCausalLM(ModelConfig.from_directory(directory))
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.model.norm.weight.fill_(1.0)
        for layer in model.model.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.self_attn.q_norm.weight.fill_(1.0)
            layer.self_attn.k_norm.weight.fill_(1.0)
        for tok in range(vocab_size):
            model.model.embed_tokens.weight[tok, tok % hidden_size] = 1.0
        for idx, cur_tok in enumerate(cycle):
            nxt_tok = cycle[(idx + 1) % len(cycle)]
            model.lm_head.weight[nxt_tok, cur_tok % hidden_size] = 10.0
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(directory / "model.safetensors"))
    return directory


def _create_medusa_head_checkpoint(
    directory: Path,
    target_cfg: ModelConfig,
    *,
    num_heads: int = 3,
    num_layers: int = 0,
    share_lm_head: bool = False,
    cycle: tuple[int, ...] | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": target_cfg.model_type,
        "hidden_size": target_cfg.hidden_size,
        "vocab_size": target_cfg.vocab_size,
        "medusa_num_heads": num_heads,
        "medusa_num_layers": num_layers,
        "share_lm_head": share_lm_head,
    }
    (directory / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    gen = torch.Generator(device="cpu").manual_seed(77)
    tensors = {}
    for h in range(num_heads):
        for blk in range(num_layers):
            tensors[f"medusa_head.{h}.{blk}.linear.weight"] = (
                torch.randn((target_cfg.hidden_size, target_cfg.hidden_size), generator=gen) * 0.05
            )
            tensors[f"medusa_head.{h}.{blk}.linear.bias"] = torch.zeros(target_cfg.hidden_size)
        if not share_lm_head:
            proj = torch.zeros((target_cfg.vocab_size, target_cfg.hidden_size))
            if cycle is not None:
                for idx, src_tok in enumerate(cycle):
                    # Head h predicts (h + 2) cycle steps ahead of prompt[-1] (h+1 ahead of last_token).
                    dst_tok = cycle[(idx + h + 2) % len(cycle)]
                    proj[dst_tok, src_tok % target_cfg.hidden_size] = 10.0
            else:
                proj.copy_(torch.randn_like(proj, generator=gen) * 0.1)
            tensors[f"{h}.{num_layers}.weight"] = proj
    save_file(tensors, str(directory / "medusa_lm_head.safetensors"))
    return directory


def _create_eagle_head_checkpoint(
    directory: Path,
    target_cfg: ModelConfig,
    *,
    identity_token_bridge: bool = False,
    with_bias: bool = True,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": target_cfg.model_type,
        "vocab_size": target_cfg.vocab_size,
        "hidden_size": target_cfg.hidden_size,
        "intermediate_size": target_cfg.intermediate_size,
        "num_attention_heads": target_cfg.num_attention_heads,
        "num_key_value_heads": target_cfg.num_key_value_heads,
        "head_dim": target_cfg.head_dim,
        "max_position_embeddings": target_cfg.max_position_embeddings,
        "hidden_act": target_cfg.hidden_act,
        "rms_norm_eps": target_cfg.rms_norm_eps,
        "rope_theta": target_cfg.rope_theta,
    }
    (directory / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Build a temporary Eagle module structure via a dummy reference checkpoint or direct tensors.
    head_dim = target_cfg.head_dim or (target_cfg.hidden_size // target_cfg.num_attention_heads)
    q_dim = target_cfg.num_attention_heads * head_dim
    kv_dim = target_cfg.num_key_value_heads * head_dim
    h = target_cfg.hidden_size
    inter = target_cfg.intermediate_size
    tensors: dict[str, torch.Tensor] = {}
    if identity_token_bridge:
        fc_w = torch.zeros((h, 2 * h))
        fc_w[:, :h] = torch.eye(h)
        tensors["fc.weight"] = fc_w
        if with_bias:
            tensors["fc.bias"] = torch.zeros(h)
        tensors["norm.weight"] = torch.ones(h)
        tensors["layer.input_layernorm.weight"] = torch.ones(h)
        tensors["layer.post_attention_layernorm.weight"] = torch.ones(h)
        tensors["layer.self_attn.q_proj.weight"] = torch.zeros((q_dim, h))
        tensors["layer.self_attn.k_proj.weight"] = torch.zeros((kv_dim, h))
        tensors["layer.self_attn.v_proj.weight"] = torch.zeros((kv_dim, h))
        tensors["layer.self_attn.o_proj.weight"] = torch.zeros((h, q_dim))
        tensors["layer.self_attn.q_norm.weight"] = torch.ones(head_dim)
        tensors["layer.self_attn.k_norm.weight"] = torch.ones(head_dim)
        tensors["layer.mlp.gate_proj.weight"] = torch.zeros((inter, h))
        tensors["layer.mlp.up_proj.weight"] = torch.zeros((inter, h))
        tensors["layer.mlp.down_proj.weight"] = torch.zeros((h, inter))
    else:
        gen = torch.Generator(device="cpu").manual_seed(99)
        tensors["fc.weight"] = torch.randn((h, 2 * h), generator=gen) * 0.05
        if with_bias:
            tensors["fc.bias"] = torch.zeros(h)
        tensors["norm.weight"] = torch.ones(h)
        tensors["layer.input_layernorm.weight"] = torch.ones(h)
        tensors["layer.post_attention_layernorm.weight"] = torch.ones(h)
        tensors["layer.self_attn.q_proj.weight"] = torch.randn((q_dim, h), generator=gen) * 0.05
        tensors["layer.self_attn.k_proj.weight"] = torch.randn((kv_dim, h), generator=gen) * 0.05
        tensors["layer.self_attn.v_proj.weight"] = torch.randn((kv_dim, h), generator=gen) * 0.05
        tensors["layer.self_attn.o_proj.weight"] = torch.randn((h, q_dim), generator=gen) * 0.05
        tensors["layer.self_attn.q_norm.weight"] = torch.ones(head_dim)
        tensors["layer.self_attn.k_norm.weight"] = torch.ones(head_dim)
        tensors["layer.mlp.gate_proj.weight"] = torch.randn((inter, h), generator=gen) * 0.05
        tensors["layer.mlp.up_proj.weight"] = torch.randn((inter, h), generator=gen) * 0.05
        tensors["layer.mlp.down_proj.weight"] = torch.randn((h, inter), generator=gen) * 0.05
    save_file(tensors, str(directory / "eagle_head.safetensors"))
    return directory


class SpeculativePrimitivesTest(unittest.TestCase):
    def test_compact_suffix_across_contiguous_quantized_and_paged_caches(self):
        torch.manual_seed(11)
        prefix_k = torch.randn(1, 2, 16, 8)
        prefix_v = torch.randn(1, 2, 16, 8)
        tree_k = torch.randn(1, 2, 6, 8)
        tree_v = torch.randn(1, 2, 6, 8)
        keep_offsets = [0, 2, 5]
        expected_k = torch.cat([prefix_k, tree_k[:, :, keep_offsets, :]], dim=-2)
        expected_v = torch.cat([prefix_v, tree_v[:, :, keep_offsets, :]], dim=-2)

        # Contiguous + CoW fork isolation
        contig = ContiguousKVCache()
        contig.update(prefix_k.clone(), prefix_v.clone(), 0)
        forked = contig.fork(16)
        forked.update(tree_k.clone(), tree_v.clone(), 0)
        forked.compact_suffix(16, keep_offsets)
        out_k, out_v = forked._layers[0]
        self.assertEqual(forked.get_seq_length(0), 19)
        self.assertTrue(torch.equal(out_k, expected_k))
        self.assertTrue(torch.equal(out_v, expected_v))
        self.assertEqual(contig.get_seq_length(0), 16)
        forked.close()
        contig.close()

        # Quantized INT8 KV + CoW fork isolation
        qcache = QuantizedKVCache()
        qcache.update(prefix_k.clone(), prefix_v.clone(), 0)
        qfork = qcache.fork(16)
        qfork.update(tree_k.clone(), tree_v.clone(), 0)
        qfork.compact_suffix(16, keep_offsets)
        self.assertEqual(qfork.get_seq_length(0), 19)
        self.assertEqual(qcache.get_seq_length(0), 16)
        qk, qv = qfork.update(prefix_k[:, :, :0, :], prefix_v[:, :, :0, :], 0)
        self.assertGreater(qk.size(-2), 18)
        # Ensure compacted slice equals quantized values gathered directly at keep_offsets.
        full_q = QuantizedKVCache()
        full_q.update(prefix_k.clone(), prefix_v.clone(), 0)
        full_q.update(tree_k[:, :, keep_offsets, :].clone(), tree_v[:, :, keep_offsets, :].clone(), 0)
        ek, ev = full_q.update(prefix_k[:, :, :0, :], prefix_v[:, :, :0, :], 0)
        self.assertTrue(torch.allclose(qk, ek, atol=1e-5))
        self.assertTrue(torch.allclose(qv, ev, atol=1e-5))
        qfork.close()
        qcache.close()
        full_q.close()

        # Paged KV across page boundaries + prefix page CoW safety + pool reclaim
        pool = PagePool(page_size=4, capacity=16, int8=False)
        paged = PagedKVCache(pool)
        paged.update(prefix_k.clone(), prefix_v.clone(), 0)
        paged_fork = paged.fork(16)
        paged_fork.update(tree_k.clone(), tree_v.clone(), 0)
        paged_fork.compact_suffix(16, keep_offsets)
        self.assertEqual(paged_fork.get_seq_length(0), 19)
        pk, pv = paged_fork.update(prefix_k[:, :, :0, :], prefix_v[:, :, :0, :], 0)
        self.assertTrue(torch.equal(pk, expected_k))
        self.assertTrue(torch.equal(pv, expected_v))
        self.assertEqual(paged.get_seq_length(0), 16)
        paged_fork.close()
        paged.close()
        self.assertEqual(pool.live[0], 0)

    def test_2d_tree_attention_isolates_siblings_and_flash_rejects(self):
        torch.manual_seed(21)
        # Tree: node 0 (root), node 1 (child of 0), node 2 (child of 0), node 3 (child of 1)
        tree = DraftTree(tokens=[1, 2, 3, 4], parents=[-1, 0, 0, 1], depths=[0, 1, 1, 2])
        tree_mask = tree.build_mask(torch.device("cpu"))
        metadata = TreeAttentionMetadata(tree_mask=tree_mask)
        scale = 8 ** -0.5

        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        # Inject massive signal on sibling node 2 to verify node 1 and node 3 never see node 2.
        v_poison = v.clone()
        v_poison[:, :, 2, :] = 1000.0

        # Branch A alone: [0, 1, 3]
        q_branch_a = q[:, :, [0, 1, 3], :]
        k_branch_a = k[:, :, [0, 1, 3], :]
        v_branch_a = v[:, :, [0, 1, 3], :]
        pos_a = torch.arange(3)
        pos_tree = torch.tensor(tree.depths, dtype=torch.long)
        ref_out = standard_attention(
            q_branch_a, k_branch_a, v_branch_a, layer_idx=0, cache=ContiguousKVCache(),
            cache_position=pos_a, scale=scale, attention_mask=None, metadata=None,
        )

        # Standard
        std_out = standard_attention(
            q, k, v_poison, layer_idx=0, cache=ContiguousKVCache(),
            cache_position=pos_tree, scale=scale, attention_mask=None, metadata=metadata,
        )
        self.assertTrue(torch.allclose(std_out[:, :, [0, 1, 3], :], ref_out, atol=1e-5))

        # SDPA
        sdpa_out = sdpa_attention(
            q, k, v_poison, layer_idx=0, cache=ContiguousKVCache(),
            cache_position=pos_tree, scale=scale, attention_mask=None, metadata=metadata,
        )
        self.assertTrue(torch.allclose(sdpa_out[:, :, [0, 1, 3], :], ref_out, atol=1e-5))

        # Paged
        pool = PagePool(page_size=2, capacity=8, int8=False)
        paged_out = paged_attention(
            q, k, v_poison, layer_idx=0, cache=PagedKVCache(pool),
            cache_position=pos_tree, scale=scale, attention_mask=None, metadata=metadata,
        )
        self.assertTrue(torch.allclose(paged_out[:, :, [0, 1, 3], :], ref_out, atol=1e-5))

        # Flash rejects 2-D tree masks explicitly
        with self.assertRaisesRegex(ValueError, "tree"):
            flash_attention(
                q, k, v, layer_idx=0, cache=ContiguousKVCache(),
                cache_position=pos_tree, scale=scale, attention_mask=None, metadata=metadata,
            )


class SpeculativeDecodingEngineTest(unittest.TestCase):
    def test_lossless_parity_across_all_strategies_on_non_trivial_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = create_tiny_qwen3_checkpoint(root / "target", seed=17)
            draft_dir = create_tiny_decoder_checkpoint(root / "draft", num_hidden_layers=1, seed=31)
            medusa_dir = _create_medusa_head_checkpoint(
                root / "medusa", ModelConfig.from_directory(target_dir),
                num_heads=3, num_layers=1, share_lm_head=True,
            )
            eagle_dir = _create_eagle_head_checkpoint(root / "eagle", ModelConfig.from_directory(target_dir))

            prompt = [4, 5, 6, 7, 4, 5, 6, 7, 4, 5]
            max_new = 14

            with InferenceEngine.from_pretrained(
                EngineConfig(model_id=str(target_dir), device="cpu", attention=AttentionBackend.SDPA),
            ) as base_eng:
                baseline = _run_tokens(base_eng, prompt, max_new)
                self.assertEqual(len(baseline["output"]), max_new)
                self.assertEqual(baseline["tokens_per_step"], 1.0)

            configs = [
                ("ngram-contig", EngineConfig(model_id=str(target_dir), device="cpu", decoding="ngram", speculative_tokens=4)),
                ("ngram-paged", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="ngram", speculative_tokens=4,
                    kv_cache=KVCacheAllocation.PAGED, attention=AttentionBackend.PAGED,
                )),
                ("ngram-int8kv", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="ngram", speculative_tokens=4,
                    compression=CompressionConfig(kv_cache_quantization="int8"),
                )),
                ("draft", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="draft",
                    draft_model_id=str(draft_dir), speculative_tokens=3,
                )),
                ("tree-ngram-sdpa", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="tree-speculation",
                    attention=AttentionBackend.SDPA, speculative_tokens=3, tree_width=2,
                )),
                ("tree-draft-paged", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="tree-speculation",
                    draft_model_id=str(draft_dir), kv_cache=KVCacheAllocation.PAGED,
                    attention=AttentionBackend.PAGED, speculative_tokens=3, tree_width=2,
                )),
                ("medusa", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="medusa",
                    draft_model_id=str(medusa_dir), speculative_tokens=3,
                )),
                ("eagle-contig", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="eagle",
                    draft_model_id=str(eagle_dir), attention=AttentionBackend.SDPA, speculative_tokens=3,
                )),
                ("eagle-paged", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="eagle",
                    draft_model_id=str(eagle_dir), kv_cache=KVCacheAllocation.PAGED,
                    attention=AttentionBackend.PAGED, speculative_tokens=3,
                )),
            ]
            for label, cfg in configs:
                with self.subTest(strategy=label):
                    with InferenceEngine.from_pretrained(cfg) as eng:
                        res = _run_tokens(eng, prompt, max_new)
                        self.assertEqual(res["output"], baseline["output"], msg=f"{label} broke greedy parity")

    def test_cyclic_target_verifies_high_acceptance_for_every_proposer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cycle = (10, 11, 12, 13, 14)
            target_dir = _create_cyclic_qwen3_checkpoint(root / "cyclic", cycle=cycle)
            t_cfg = ModelConfig.from_directory(target_dir)
            medusa_dir = _create_medusa_head_checkpoint(
                root / "medusa_cyc", t_cfg, num_heads=3, num_layers=0, share_lm_head=False, cycle=cycle,
            )
            eagle_dir = _create_eagle_head_checkpoint(
                root / "eagle_cyc", t_cfg, identity_token_bridge=True, with_bias=False,
            )

            prompt = [10, 11, 12, 13, 14, 10, 11]
            expected_out = [cycle[(i + 2) % len(cycle)] for i in range(12)]

            for label, cfg in [
                ("ngram", EngineConfig(model_id=str(target_dir), device="cpu", decoding="ngram", speculative_tokens=4)),
                ("self-draft", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="draft",
                    draft_model_id=str(target_dir), speculative_tokens=4,
                )),
                ("tree-ngram", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="tree-speculation",
                    attention=AttentionBackend.SDPA, speculative_tokens=4, tree_width=2,
                )),
                ("tree-self-draft", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="tree-speculation",
                    draft_model_id=str(target_dir), kv_cache=KVCacheAllocation.PAGED,
                    attention=AttentionBackend.PAGED, speculative_tokens=4, tree_width=2,
                )),
                ("medusa", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="medusa",
                    draft_model_id=str(medusa_dir), speculative_tokens=3,
                )),
                ("eagle", EngineConfig(
                    model_id=str(target_dir), device="cpu", decoding="eagle",
                    draft_model_id=str(eagle_dir), attention=AttentionBackend.PAGED,
                    kv_cache=KVCacheAllocation.PAGED, speculative_tokens=3,
                )),
            ]:
                with self.subTest(strategy=label):
                    with InferenceEngine.from_pretrained(cfg) as eng:
                        res = _run_tokens(eng, prompt, 12)
                        self.assertEqual(res["output"], expected_out, msg=label)
                        self.assertGreater(res["acceptance_rate"], 0.8, msg=label)
                        self.assertGreater(res["tokens_per_step"], 2.0, msg=label)

    def test_in_memory_injected_draft_and_gemma3_ngram_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = create_tiny_qwen3_checkpoint(root / "q3", seed=5)
            model = Qwen3ForCausalLM.from_pretrained(target_dir)
            tok = load_tokenizer(target_dir)
            with InferenceEngine(
                model, tok, EngineConfig(model_id=str(target_dir), device="cpu", decoding="draft", speculative_tokens=3),
                "cpu", draft_model=model,
            ) as eng:
                res = _run_tokens(eng, [3, 4, 5, 6], 10)
                self.assertEqual(len(res["output"]), 10)
                self.assertEqual(res["acceptance_rate"], 1.0)
                self.assertGreater(res["tokens_per_step"], 2.0)

            gemma_dir = _create_gemma_checkpoint(root / "gemma3", model_type="gemma3_text", seed=12)
            with InferenceEngine.from_pretrained(EngineConfig(model_id=str(gemma_dir), device="cpu")) as g_base:
                expected = _run_tokens(g_base, [4, 5, 6, 4, 5, 6], 10)["output"]
            with InferenceEngine.from_pretrained(
                EngineConfig(model_id=str(gemma_dir), device="cpu", decoding="ngram", speculative_tokens=3)
            ) as g_spec:
                actual = _run_tokens(g_spec, [4, 5, 6, 4, 5, 6], 10)["output"]
            self.assertEqual(actual, expected)

    def test_negative_validations_fail_fast(self):
        with self.assertRaisesRegex(ValueError, "dflash"):
            EngineConfig(decoding="dflash")

        for mode in ("draft", "medusa", "eagle"):
            with self.assertRaisesRegex(ValueError, "draft_model_id"):
                InferenceEngine.validate(EngineConfig(decoding=mode, device="cpu"), "cpu")

        with self.assertRaisesRegex(ValueError, "flash-graph"):
            EngineConfig(decoding="ngram", attention="flash-graph")

        with self.assertRaisesRegex(ValueError, "standard, sdpa, or paged"):
            InferenceEngine.validate(EngineConfig(decoding="tree-speculation", attention="flash"), "cuda")

        with self.assertRaises(ValueError):
            InferenceEngine.validate(EngineConfig(decoding="ngram", parallelism=ParallelismStrategy.PIPELINE), "cpu")

        with patch("torch.distributed.is_initialized", return_value=True), patch(
            "torch.distributed.get_world_size", return_value=2,
        ):
            with self.assertRaisesRegex(ValueError, "single-device"):
                InferenceEngine.validate(EngineConfig(decoding="ngram", parallelism=ParallelismStrategy.TENSOR), "cpu")

        with self.assertRaisesRegex(ValueError, "normal"):
            InferenceEngine.validate(EngineConfig(decoding="ngram", device="mlx"), "mlx")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = create_tiny_qwen3_checkpoint(root / "target", seed=1)
            bad_vocab_draft = create_tiny_qwen3_checkpoint(root / "bad_vocab", vocab_size=96, seed=2)
            with self.assertRaisesRegex(ValueError, "vocab_size"):
                InferenceEngine.from_pretrained(EngineConfig(
                    model_id=str(target_dir), draft_model_id=str(bad_vocab_draft),
                    device="cpu", decoding="draft",
                ))

            bad_medusa = root / "bad_medusa"
            bad_medusa.mkdir()
            (bad_medusa / "config.json").write_text(json.dumps({
                "medusa_num_heads": 2, "medusa_num_layers": 1, "hidden_size": 32, "vocab_size": 128,
            }), encoding="utf-8")
            save_file({"0.0.linear.weight": torch.zeros((32, 32))}, str(bad_medusa / "medusa_lm_head.safetensors"))
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                InferenceEngine.from_pretrained(EngineConfig(
                    model_id=str(target_dir), draft_model_id=str(bad_medusa),
                    device="cpu", decoding="medusa",
                ))

            bad_eagle = root / "bad_eagle"
            bad_eagle.mkdir()
            (bad_eagle / "config.json").write_text(json.dumps({"hidden_size": 64}), encoding="utf-8")
            save_file({"fc.weight": torch.zeros((64, 128))}, str(bad_eagle / "eagle_head.safetensors"))
            with self.assertRaisesRegex(ValueError, "EAGLE"):
                InferenceEngine.from_pretrained(EngineConfig(
                    model_id=str(target_dir), draft_model_id=str(bad_eagle),
                    device="cpu", decoding="eagle",
                ))

            inkling_dir = _create_inkling2_checkpoint(root / "inkling", seed=4)
            with self.assertRaisesRegex(ValueError, "Inkling-2-Loop"):
                InferenceEngine.from_pretrained(EngineConfig(
                    model_id=str(inkling_dir), device="cpu", decoding="ngram",
                ))


class SpeculativeWebAndPresetTest(unittest.TestCase):
    def test_xml_preset_and_live_web_api_and_tutorials(self):
        preset = read_config(REPO_ROOT / "configs/qwen3-speculative-ngram.xml")
        self.assertEqual(preset.engine.decoding, "ngram")
        self.assertEqual(preset.engine.speculative_tokens, 4)
        self.assertEqual(preset.engine.ngram_size, 3)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _create_cyclic_qwen3_checkpoint(Path(tmp) / "web_cyclic")
            # Server without draft model: draft_compatible=False, ngram & tree-speculation work.
            eng_cfg = EngineConfig(model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA, speculative_tokens=4)
            service = InferenceService(eng_cfg, torch.device("cpu"), default_max_new_tokens=10)
            server = WebServer(0, service)
            http_thread = Thread(target=server.serve_forever, daemon=True)
            http_thread.start()
            opener = build_opener(ProxyHandler({}))
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with opener.open(f"{base}/api/config", timeout=5) as resp:
                    cfg_data = json.load(resp)
                self.assertFalse(cfg_data["draft_compatible"])
                self.assertIn("ngram", cfg_data["options"]["decoding"])

                for slug in (
                    "normal-decoding.md", "ngram-speculation.md", "draft-model-speculation.md",
                    "tree-speculation.md", "medusa-heads.md", "eagle-draft-head.md",
                ):
                    with opener.open(f"{base}/tutorials/decoding/{slug}", timeout=5) as resp:
                        self.assertEqual(resp.status, 200, msg=slug)

                for mode in ("ngram", "tree-speculation"):
                    selections = dict(cfg_data["defaults"], decoding=mode)
                    payload = json.dumps({
                        "prompt_token_ids": [[10, 11, 12, 13, 14, 10, 11]],
                        "max_new_tokens": 10,
                        "selections": selections,
                        "ignore_eos": True,
                    }).encode()
                    req = Request(f"{base}/api/infer", data=payload, headers={"Content-Type": "application/json"})
                    box = {}

                    def client():
                        with opener.open(req, timeout=15) as r:
                            box["events"] = [json.loads(line) for line in r.read().decode().splitlines() if line.strip()]

                    t = Thread(target=client, daemon=True)
                    t.start()
                    result, job, options, emit = server.jobs.get(timeout=10)
                    try:
                        service.dispatch(job, options, emit)
                    except Exception as exc:
                        result.set_exception(exc)
                    else:
                        result.set_result(None)
                    t.join(timeout=10)
                    done = [ev for ev in box["events"] if ev["type"] == "done"]
                    self.assertEqual(len(done), 1, msg=mode)
                    metrics = done[0]["metrics"]
                    self.assertGreater(metrics["acceptance_rate"], 0.8, msg=mode)
                    self.assertGreater(metrics["tokens_per_step"], 2.0, msg=mode)
            finally:
                server.shutdown()
                server.server_close()
                http_thread.join(timeout=5)
                service.close()

            # Verify draft_compatible=True when draft_model_id is configured
            svc_draft = InferenceService(
                EngineConfig(model_id=str(ckpt), draft_model_id=str(ckpt), device="cpu"),
                torch.device("cpu"),
            )
            try:
                self.assertTrue(svc_draft.describe()["draft_compatible"])
            finally:
                svc_draft.close()


if __name__ == "__main__":
    unittest.main()
