"""Tests for Wave 3 prefill KV/token compression (Sink-Window, SnapKV, FastV)."""

import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener

import torch

from tests import REPO_ROOT, create_tiny_decoder_checkpoint, create_tiny_qwen3_checkpoint
from tests.test_model_families import _create_gemma_checkpoint, _create_inkling2_checkpoint, _create_qwen2_checkpoint
from tests.test_speculative_decoding import _create_eagle_head_checkpoint, _create_medusa_head_checkpoint
from llm_inference_workshop.cli import read_config
from llm_inference_workshop.config import CompressionConfig, EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend
from llm_inference_workshop.engine.attention.online import paged_attention
from llm_inference_workshop.engine.attention.sdpa import sdpa_attention
from llm_inference_workshop.engine.attention.standard import build_attention_mask, standard_attention
from llm_inference_workshop.engine.compression import PrefillCompressionStrategy
from llm_inference_workshop.engine.compression.kv import QuantizedKVCache
from llm_inference_workshop.engine.compression.prefill import PrefillCompressionContext, SnapKVCompressor
from llm_inference_workshop.engine.kv_cache import KVCacheAllocation
from llm_inference_workshop.engine.kv_cache.contiguous import ContiguousKVCache
from llm_inference_workshop.engine.kv_cache.paged import PagePool, PagedKVCache
from llm_inference_workshop.engine.parallelism import ParallelismStrategy
from llm_inference_workshop.engine.prefix import PrefixStrategy
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.models._decoder import _logical_seq_length
from llm_inference_workshop.models.config import ModelConfig
from llm_inference_workshop.models.qwen2 import Qwen2ForCausalLM
from llm_inference_workshop.models.qwen3 import Qwen3ForCausalLM
from llm_inference_workshop.web.__main__ import WebServer
from llm_inference_workshop.web.inference import InferenceService


def _run_prefill_compressed(engine: InferenceEngine, prompt_ids: list[int], max_new_tokens: int) -> dict:
    tokens = torch.tensor([prompt_ids], dtype=torch.long)
    req_id = engine.submit_tokens(tokens, max_new_tokens, ignore_eos=True)
    req = engine.scheduler.waiting[req_id][1]
    out_ids: list[int] = []
    kv_ratio = None
    layer_seq_lens = None
    layer_logical_lens = None
    while engine.has_work:
        for ev in engine.step():
            if ev.request_id != req_id:
                continue
            if ev.kv_retained_ratio is not None:
                kv_ratio = ev.kv_retained_ratio
                num_layers = engine.model.config.num_hidden_layers
                active_cache = req.cache
                layer_seq_lens = [active_cache.get_seq_length(i) for i in range(num_layers)]
                layer_logical_lens = [_logical_seq_length(active_cache, i) for i in range(num_layers)]
            if ev.token_id is not None:
                out_ids.append(ev.token_id)
    return {
        "output": out_ids,
        "kv_retained_ratio": kv_ratio,
        "layer_seq_lens": layer_seq_lens,
        "layer_logical_lens": layer_logical_lens,
    }


class PrefillKVCacheEvictionTest(unittest.TestCase):
    def test_keep_indices_and_get_keys_cow_across_all_three_caches(self):
        torch.manual_seed(33)
        k = torch.randn(1, 2, 18, 8)
        v = torch.randn(1, 2, 18, 8)
        kept = [0, 1, 5, 9, 14, 16, 17]
        expected_k = k[:, :, kept, :]
        expected_v = v[:, :, kept, :]

        # Contiguous KV + CoW fork safety
        contig = ContiguousKVCache()
        contig.update(k.clone(), v.clone(), 0)
        forked = contig.fork(18)
        dropped = forked.keep_indices(0, kept)
        self.assertEqual(dropped, 18 - len(kept))
        self.assertEqual(forked.get_seq_length(0), len(kept))
        self.assertEqual(forked.get_logical_length(0), 18)
        self.assertEqual(contig.get_seq_length(0), 18)
        self.assertEqual(contig.get_logical_length(0), 18)
        self.assertTrue(torch.equal(forked.get_keys(0), expected_k))
        self.assertTrue(torch.equal(forked._layers[0][1], expected_v))
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            forked.keep_indices(0, [2, 1])
        forked.close()
        contig.close()

        # Quantized INT8 KV + CoW fork safety
        qcache = QuantizedKVCache()
        qcache.update(k.clone(), v.clone(), 0)
        qfork = qcache.fork(18)
        self.assertEqual(qfork.keep_indices(0, kept), 18 - len(kept))
        self.assertEqual(qfork.get_seq_length(0), len(kept))
        self.assertEqual(qfork.get_logical_length(0), 18)
        self.assertEqual(qcache.get_seq_length(0), 18)
        qk_gathered = qfork.get_keys(0, dtype=torch.float32)
        ref_q = QuantizedKVCache()
        ref_q.update(expected_k.clone(), expected_v.clone(), 0)
        self.assertTrue(torch.allclose(qk_gathered, ref_q.get_keys(0, dtype=torch.float32), atol=1e-5))
        ref_q.close()
        qfork.close()
        qcache.close()

        # Paged KV across multiple pages + CoW fork + page reclamation
        pool = PagePool(page_size=4, capacity=16, int8=False)
        paged = PagedKVCache(pool)
        paged.update(k.clone(), v.clone(), 0)
        pfork = paged.fork(18)
        self.assertEqual(pfork.keep_indices(0, kept), 18 - len(kept))
        self.assertEqual(pfork.get_seq_length(0), len(kept))
        self.assertEqual(pfork.get_logical_length(0), 18)
        self.assertEqual(paged.get_seq_length(0), 18)
        self.assertTrue(torch.equal(pfork.get_keys(0, dtype=torch.float32), expected_k))
        pfork.close()
        paged.close()
        self.assertEqual(pool.live[0], 0)


class PrefillCompressionEngineTest(unittest.TestCase):
    def test_sink_window_snapkv_and_fastv_across_kv_backends_and_chunking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = create_tiny_decoder_checkpoint(root / "qwen3_3l", num_hidden_layers=3, seed=29)
            prompt = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

            cases = [
                ("sink-contig", EngineConfig(
                    model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                    compression=CompressionConfig(prefill_compression="sink-window"),
                    prefill_sink_tokens=2, prefill_window_tokens=6,
                )),
                ("sink-paged-chunked", EngineConfig(
                    model_id=str(ckpt), device="cpu", kv_cache=KVCacheAllocation.PAGED,
                    attention=AttentionBackend.PAGED, prefill_chunk_size=10,
                    compression=CompressionConfig(prefill_compression="sink-window"),
                    prefill_sink_tokens=2, prefill_window_tokens=6,
                )),
                ("snapkv-contig", EngineConfig(
                    model_id=str(ckpt), device="cpu", attention=AttentionBackend.STANDARD,
                    compression=CompressionConfig(prefill_compression="snapkv"),
                    prefill_sink_tokens=2, prefill_window_tokens=4, prefill_keep_ratio=0.5,
                )),
                ("snapkv-int8kv-chunked", EngineConfig(
                    model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                    prefill_chunk_size=12,
                    compression=CompressionConfig(kv_cache_quantization="int8", prefill_compression="snapkv"),
                    prefill_sink_tokens=2, prefill_window_tokens=4, prefill_keep_ratio=0.5,
                )),
                ("snapkv-paged", EngineConfig(
                    model_id=str(ckpt), device="cpu", kv_cache=KVCacheAllocation.PAGED,
                    attention=AttentionBackend.PAGED,
                    compression=CompressionConfig(prefill_compression="snapkv"),
                    prefill_sink_tokens=2, prefill_window_tokens=4, prefill_keep_ratio=0.5,
                )),
                ("fastv-contig-fused", EngineConfig(
                    model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                    residual_norm="fused",
                    compression=CompressionConfig(prefill_compression="fastv"),
                    prefill_sink_tokens=2, prefill_keep_ratio=0.5, fastv_layer=2,
                )),
                ("fastv-paged-chunked", EngineConfig(
                    model_id=str(ckpt), device="cpu", kv_cache=KVCacheAllocation.PAGED,
                    attention=AttentionBackend.PAGED, prefill_chunk_size=10,
                    compression=CompressionConfig(prefill_compression="fastv"),
                    prefill_sink_tokens=2, prefill_keep_ratio=0.5, fastv_layer=2,
                )),
            ]

            for label, cfg in cases:
                with self.subTest(case=label):
                    with InferenceEngine.from_pretrained(cfg) as eng:
                        res = _run_prefill_compressed(eng, prompt, 6)
                        self.assertEqual(len(res["output"]), 6, msg=label)
                        self.assertIsNotNone(res["kv_retained_ratio"], msg=label)
                        self.assertGreater(res["kv_retained_ratio"], 0.0, msg=label)
                        self.assertLess(res["kv_retained_ratio"], 1.0, msg=label)
                        self.assertEqual(set(res["layer_logical_lens"]), {len(prompt)}, msg=label)
                        if "fastv" in label:
                            # Layer 0..prune_after_layer keep full prompt; deeper layers prune.
                            self.assertEqual(res["layer_seq_lens"][0], len(prompt), msg=label)
                            self.assertLess(res["layer_seq_lens"][-1], len(prompt), msg=label)

    def test_fastv_shrinks_deeper_hidden_sequence_and_works_on_gemma3_dual_rope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = create_tiny_decoder_checkpoint(root / "q3_fastv", num_hidden_layers=3, seed=7)
            model = Qwen3ForCausalLM.from_pretrained(ckpt)
            cache = ContiguousKVCache()
            input_ids = torch.arange(3, 19, dtype=torch.long).unsqueeze(0)  # length 16
            ctx = PrefillCompressionContext(
                strategy=PrefillCompressionStrategy.FASTV,
                sink_tokens=2,
                window_tokens=8,
                keep_ratio=0.5,
                prune_after_layer=1,
                is_first_chunk=True,
            )
            out = model.model(input_ids, past_key_values=cache, use_cache=True, attention_metadata=ctx)
            self.assertEqual(out.last_hidden_state.size(1), 8)
            self.assertEqual(cache.get_seq_length(0), 16)
            self.assertEqual(cache.get_seq_length(1), 16)
            self.assertEqual(cache.get_seq_length(2), 8)
            self.assertEqual(
                [cache.get_logical_length(i) for i in range(3)],
                [16, 16, 16],
            )
            cache.close()

            gemma_dir = _create_gemma_checkpoint(root / "gemma3", model_type="gemma3_text", seed=41)
            for comp in ("snapkv", "fastv"):
                with self.subTest(gemma3=comp):
                    with InferenceEngine.from_pretrained(EngineConfig(
                        model_id=str(gemma_dir), device="cpu", attention=AttentionBackend.SDPA,
                        compression=CompressionConfig(prefill_compression=comp),
                        prefill_sink_tokens=2, prefill_window_tokens=4, prefill_keep_ratio=0.5, fastv_layer=2,
                    )) as eng:
                        res = _run_prefill_compressed(eng, list(range(3, 19)), 5)
                        self.assertEqual(len(res["output"]), 5)
                        self.assertLess(res["kv_retained_ratio"], 1.0)

    def test_composition_with_ngram_speculative_decoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_qwen3_checkpoint(Path(tmp) / "comp_spec", seed=13)
            prompt = [4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7]
            base_cfg = EngineConfig(
                model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                compression=CompressionConfig(prefill_compression="snapkv"),
                prefill_sink_tokens=2, prefill_window_tokens=4, prefill_keep_ratio=0.5,
            )
            spec_cfg = EngineConfig(
                model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                decoding="ngram", speculative_tokens=3,
                compression=CompressionConfig(prefill_compression="snapkv"),
                prefill_sink_tokens=2, prefill_window_tokens=4, prefill_keep_ratio=0.5,
            )
            with InferenceEngine.from_pretrained(base_cfg) as eng_base:
                base_res = _run_prefill_compressed(eng_base, prompt, 8)
            with InferenceEngine.from_pretrained(spec_cfg) as eng_spec:
                spec_res = _run_prefill_compressed(eng_spec, prompt, 8)
            self.assertEqual(spec_res["output"], base_res["output"])
            self.assertLess(spec_res["kv_retained_ratio"], 1.0)

    def test_negative_validations_fail_fast(self):
        with self.assertRaises(ValueError):
            EngineConfig(compression=CompressionConfig(prefill_compression="invalid"))
        with self.assertRaisesRegex(ValueError, "prefill_keep_ratio"):
            EngineConfig(prefill_keep_ratio=0.0)
        with self.assertRaisesRegex(ValueError, "prefill_keep_ratio"):
            EngineConfig(prefill_keep_ratio=1.2)
        with self.assertRaisesRegex(ValueError, "positive"):
            EngineConfig(prefill_sink_tokens=0)
        with self.assertRaisesRegex(ValueError, "positive"):
            EngineConfig(prefill_window_tokens=0)
        with self.assertRaisesRegex(ValueError, "positive"):
            EngineConfig(fastv_layer=0)

        snapkv = CompressionConfig(prefill_compression="snapkv")
        with self.assertRaisesRegex(ValueError, "prefix=none"):
            InferenceEngine.validate(EngineConfig(prefix=PrefixStrategy.RADIX, compression=snapkv), "cpu")
        with self.assertRaisesRegex(ValueError, "flash-graph"):
            InferenceEngine.validate(
                EngineConfig(attention=AttentionBackend.FLASH_GRAPH, compression=snapkv), "cuda",
            )
        with self.assertRaisesRegex(ValueError, "prefill compression"):
            InferenceEngine.validate(EngineConfig(device="mlx", compression=snapkv), "mlx")
        with patch("torch.distributed.is_initialized", return_value=True), patch(
            "torch.distributed.get_world_size", return_value=2,
        ):
            with self.assertRaisesRegex(ValueError, "single-device"):
                InferenceEngine.validate(
                    EngineConfig(parallelism=ParallelismStrategy.TENSOR, compression=snapkv), "cpu",
                )

        with tempfile.TemporaryDirectory() as tmp:
            inkling_dir = _create_inkling2_checkpoint(Path(tmp) / "inkling", seed=5)
            with self.assertRaisesRegex(ValueError, "Inkling-2-Loop"):
                InferenceEngine.from_pretrained(EngineConfig(model_id=str(inkling_dir), device="cpu", compression=snapkv))

    def test_snapkv_chunked_prefill_preserves_budget_and_matches_single_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_decoder_checkpoint(Path(tmp) / "q3_snapkv_chunk", num_hidden_layers=3, seed=31)
            prompt = [((i * 7) % 60) + 4 for i in range(48)]
            single_cfg = EngineConfig(
                model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                prefill_chunk_size=64,
                compression=CompressionConfig(prefill_compression="snapkv"),
                prefill_sink_tokens=4, prefill_window_tokens=12, prefill_keep_ratio=0.5,
            )
            with InferenceEngine.from_pretrained(single_cfg) as eng_ref:
                ref_res = _run_prefill_compressed(eng_ref, prompt, 8)
            self.assertAlmostEqual(ref_res["kv_retained_ratio"], 0.5, places=4)

            for chunk_size in (16, 8, 47):
                with self.subTest(chunk_size=chunk_size):
                    chunk_cfg = EngineConfig(
                        model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                        prefill_chunk_size=chunk_size,
                        compression=CompressionConfig(prefill_compression="snapkv"),
                        prefill_sink_tokens=4, prefill_window_tokens=12, prefill_keep_ratio=0.5,
                    )
                    with InferenceEngine.from_pretrained(chunk_cfg) as eng_chunk:
                        tokens = torch.tensor([prompt], dtype=torch.long)
                        req_id = eng_chunk.submit_tokens(tokens, 8, ignore_eos=True)
                        req = eng_chunk.scheduler.waiting[req_id][1]
                        out_ids = []
                        kv_ratio = None
                        while eng_chunk.has_work:
                            for ev in eng_chunk.step():
                                if ev.request_id != req_id:
                                    continue
                                if ev.kv_retained_ratio is not None:
                                    kv_ratio = ev.kv_retained_ratio
                                    self.assertIsNone(req.prefill_obs_queries)
                                if ev.token_id is not None:
                                    out_ids.append(ev.token_id)
                        self.assertAlmostEqual(kv_ratio, ref_res["kv_retained_ratio"], places=4)
                        self.assertEqual(out_ids, ref_res["output"])

            # Canceling mid-prefill clears buffered observation queries cleanly.
            with InferenceEngine.from_pretrained(EngineConfig(
                model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                prefill_chunk_size=8,
                compression=CompressionConfig(prefill_compression="snapkv"),
                prefill_sink_tokens=4, prefill_window_tokens=12, prefill_keep_ratio=0.5,
            )) as eng_cancel:
                rid = eng_cancel.submit_tokens(torch.tensor([prompt], dtype=torch.long), 4, ignore_eos=True)
                req = eng_cancel.scheduler.waiting[rid][1]
                for _ in range(5):
                    eng_cancel.step()
                self.assertIsNotNone(req.prefill_obs_queries)
                self.assertTrue(eng_cancel.cancel(rid))
                self.assertIsNone(req.prefill_obs_queries)

    def test_snapkv_mid_budget_zero_skips_get_keys_and_scoring(self):
        torch.manual_seed(19)
        q = torch.randn((1, 4, 12, 8))
        k = torch.randn((1, 2, 32, 8))
        v = torch.randn((1, 2, 32, 8))
        pool = PagePool(page_size=4, capacity=16, int8=True)
        for cache in (ContiguousKVCache(), QuantizedKVCache(), PagedKVCache(pool)):
            cache.update(k.clone(), v.clone(), 0)
            with patch.object(cache, "get_keys", side_effect=AssertionError("get_keys must not be called")) as spy:
                dropped = SnapKVCompressor.score_and_compress_layer(
                    q, cache, 0, scale=8 ** -0.5, sink_tokens=4, window_tokens=12, keep_ratio=0.5,
                )
            spy.assert_not_called()
            self.assertEqual(dropped, 16)
            self.assertEqual(cache.get_seq_length(0), 16)
            self.assertEqual(cache.get_logical_length(0), 32)
            cache.close()
        self.assertEqual(pool.live.get(0, 0), 0)

    def test_fastv_layer_bounds_validation(self):
        fastv = CompressionConfig(prefill_compression="fastv")
        with self.assertRaisesRegex(ValueError, "fastv_layer"):
            InferenceEngine.validate(
                EngineConfig(compression=fastv, fastv_layer=3), "cpu", num_hidden_layers=3,
            )
        with self.assertRaisesRegex(ValueError, "fastv_layer"):
            InferenceEngine.validate(
                EngineConfig(compression=fastv, fastv_layer=99), "cpu", num_hidden_layers=28,
            )
        # Valid fastv_layer passes
        InferenceEngine.validate(
            EngineConfig(compression=fastv, fastv_layer=2), "cpu", num_hidden_layers=3,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_decoder_checkpoint(Path(tmp) / "q3_fastv_bounds", num_hidden_layers=3, seed=23)
            for bad_layer in (3, 99):
                with self.assertRaisesRegex(ValueError, "fastv_layer"):
                    InferenceEngine.from_pretrained(EngineConfig(
                        model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                        compression=fastv, fastv_layer=bad_layer,
                    ))
            # Non-fastv engines with 2 layers keep default fastv_layer=2 without error.
            ckpt2 = create_tiny_decoder_checkpoint(Path(tmp) / "q3_2l", num_hidden_layers=2, seed=24)
            with InferenceEngine.from_pretrained(EngineConfig(model_id=str(ckpt2), device="cpu")) as eng2:
                self.assertEqual(eng2.model.config.num_hidden_layers, 2)

    def test_fastv_speculative_decoding_parity_all_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = create_tiny_decoder_checkpoint(root / "q3_fastv_spec", num_hidden_layers=3, seed=43)
            cfg_obj = ModelConfig.from_directory(ckpt)
            medusa_dir = _create_medusa_head_checkpoint(root / "medusa", cfg_obj, num_heads=3, num_layers=1, share_lm_head=True)
            eagle_dir = _create_eagle_head_checkpoint(root / "eagle", cfg_obj, identity_token_bridge=False)
            prompt = [4, 5, 6, 7] * 8  # 32 tokens with repeating n-grams

            for kv_alloc, attn, kvq in (
                (KVCacheAllocation.CONTIGUOUS, AttentionBackend.SDPA, None),
                (KVCacheAllocation.CONTIGUOUS, AttentionBackend.SDPA, "int8"),
                (KVCacheAllocation.PAGED, AttentionBackend.PAGED, None),
                (KVCacheAllocation.PAGED, AttentionBackend.PAGED, "int8"),
            ):
                base_cfg = EngineConfig(
                    model_id=str(ckpt), device="cpu", kv_cache=kv_alloc, attention=attn,
                    page_size=4, max_cache_pages=128,
                    compression=CompressionConfig(kv_cache_quantization=kvq, prefill_compression="fastv"),
                    prefill_sink_tokens=2, prefill_keep_ratio=0.5, fastv_layer=2,
                )
                with InferenceEngine.from_pretrained(base_cfg) as eng_ref:
                    ref = _run_prefill_compressed(eng_ref, prompt, 8)
                self.assertEqual(ref["layer_seq_lens"], [32, 32, 16])

                spec_modes = [
                    ("ngram", None),
                    ("tree-speculation", None),
                    ("draft", str(ckpt)),
                    ("medusa", str(medusa_dir)),
                    ("eagle", str(eagle_dir)),
                ]
                for dec, draft_id in spec_modes:
                    with self.subTest(kv=kv_alloc.value, attn=attn.value, kvq=kvq, dec=dec):
                        spec_cfg = EngineConfig(
                            model_id=str(ckpt), device="cpu", kv_cache=kv_alloc, attention=attn,
                            page_size=4, max_cache_pages=128,
                            decoding=dec, draft_model_id=draft_id, speculative_tokens=3,
                            compression=CompressionConfig(kv_cache_quantization=kvq, prefill_compression="fastv"),
                            prefill_sink_tokens=2, prefill_keep_ratio=0.5, fastv_layer=2,
                        )
                        with InferenceEngine.from_pretrained(spec_cfg) as eng_spec:
                            res = _run_prefill_compressed(eng_spec, prompt, 8)
                            self.assertEqual(res["output"], ref["output"])
                            self.assertAlmostEqual(res["kv_retained_ratio"], ref["kv_retained_ratio"], places=4)
                            if eng_spec.pool is not None:
                                for layer_idx in range(3):
                                    self.assertEqual(eng_spec.pool.live.get(layer_idx, 0), 0)

    def test_fastv_sliding_window_records_true_kept_positions_single_and_chunked(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _create_qwen2_checkpoint(
                Path(tmp) / "qwen2_fastv_sw",
                sliding_window=6,
                seed=61,
            )
            model = Qwen2ForCausalLM.from_pretrained(ckpt)
            input_ids = torch.arange(4, 20, dtype=torch.long).unsqueeze(0)  # T=16

            # 1. Single-chunk FastV across standard, sdpa, and paged (fp + int8) caches
            pool_fp = PagePool(page_size=4, capacity=64, int8=False)
            pool_i8 = PagePool(page_size=4, capacity=64, int8=True)
            caches_and_kernels = [
                ("standard", ContiguousKVCache(), standard_attention),
                ("sdpa", ContiguousKVCache(), sdpa_attention),
                ("paged-fp", PagedKVCache(pool_fp), paged_attention),
                ("paged-int8", PagedKVCache(pool_i8), paged_attention),
            ]
            logits_ref = None
            for label, cache, kernel in caches_and_kernels:
                with self.subTest(mode="single", backend=label):
                    ctx = PrefillCompressionContext(
                        strategy=PrefillCompressionStrategy.FASTV,
                        sink_tokens=2,
                        window_tokens=2,
                        keep_ratio=0.4,
                        prune_after_layer=0,
                        total_prompt_tokens=16,
                    )
                    with torch.no_grad():
                        out = model(
                            input_ids,
                            past_key_values=cache,
                            use_cache=True,
                            attention_kernel=kernel,
                            attention_metadata=ctx,
                        )
                    self.assertEqual(cache.get_seq_length(0), 16)
                    self.assertIsNone(cache.get_prefix_positions(0))
                    l1_len = cache.get_seq_length(1)
                    l1_log = cache.get_logical_length(1)
                    l1_pos = cache.get_prefix_positions(1)
                    self.assertLess(l1_len, 16)
                    self.assertEqual(l1_log, 16)
                    self.assertEqual(len(l1_pos), l1_len)
                    self.assertEqual(l1_pos[:2], [0, 1])
                    self.assertEqual(l1_pos[-1], 15)

                    # Decode mask at pos=16 with sliding_window=6 must keep recent tokens (dist < 6) visible
                    allowed = build_attention_mask(
                        past_length=l1_len,
                        key_length=l1_len + 1,
                        device=torch.device("cpu"),
                        cache_position=torch.tensor([16]),
                        sliding_window=6,
                        logical_past_length=l1_log,
                        prefix_positions=torch.tensor(l1_pos, dtype=torch.long),
                    )
                    visible_prefix = [p for p, ok in zip(l1_pos, allowed[0, :-1].tolist()) if ok]
                    self.assertIn(15, visible_prefix)
                    self.assertEqual(visible_prefix, [p for p in l1_pos if (16 - p) < 6])

                    # Execute an actual decode step and check parity across unquantized backends
                    next_tok = torch.tensor([[7]], dtype=torch.long)
                    with torch.no_grad():
                        dec = model(next_tok, past_key_values=cache, use_cache=True, attention_kernel=kernel)
                    self.assertEqual(cache.get_prefix_positions(1), [*l1_pos, 16])
                    self.assertEqual(cache.get_logical_length(1), 17)
                    if label == "standard":
                        logits_ref = (out.logits[:, -1], dec.logits[:, -1])
                    elif label != "paged-int8":
                        self.assertTrue(torch.allclose(out.logits[:, -1], logits_ref[0], atol=1e-5))
                        self.assertTrue(torch.allclose(dec.logits[:, -1], logits_ref[1], atol=1e-5))
                    cache.close()

            # 2. Multi-chunk FastV (two chunks of 8 tokens) records global logical positions
            chunked_cache = ContiguousKVCache()
            with torch.no_grad():
                for start in (0, 8):
                    ctx_c = PrefillCompressionContext(
                        strategy=PrefillCompressionStrategy.FASTV,
                        sink_tokens=2,
                        window_tokens=2,
                        keep_ratio=0.5,
                        prune_after_layer=0,
                        is_first_chunk=(start == 0),
                        total_prompt_tokens=16,
                        chunk_start=start,
                        chunk_end=start + 8,
                    )
                    model(
                        input_ids[:, start:start + 8],
                        past_key_values=chunked_cache,
                        use_cache=True,
                        attention_kernel=sdpa_attention,
                        attention_metadata=ctx_c,
                    )
            c_pos = chunked_cache.get_prefix_positions(1)
            self.assertEqual(chunked_cache.get_logical_length(1), 16)
            self.assertEqual(len(c_pos), chunked_cache.get_seq_length(1))
            self.assertEqual(c_pos[:2], [0, 1])
            self.assertIn(7, c_pos)
            self.assertEqual(c_pos[-1], 15)
            self.assertTrue(all(a < b for a, b in zip(c_pos, c_pos[1:])))
            chunked_cache.close()
            self.assertEqual(pool_fp.live.get(0, 0), 0)
            self.assertEqual(pool_i8.live.get(0, 0), 0)


class PrefillWebAndPresetTest(unittest.TestCase):
    def test_xml_preset_and_live_web_api_and_tutorials(self):
        preset = read_config(REPO_ROOT / "configs/qwen3-prefill-snapkv.xml")
        self.assertEqual(preset.engine.compression.prefill_compression, "snapkv")
        self.assertEqual(preset.engine.prefill_sink_tokens, 4)
        self.assertEqual(preset.engine.prefill_window_tokens, 32)
        self.assertAlmostEqual(preset.engine.prefill_keep_ratio, 0.5)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_decoder_checkpoint(Path(tmp) / "web_prefill", num_hidden_layers=3, seed=19)
            cfg = EngineConfig(
                model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA,
                prefill_sink_tokens=2, prefill_window_tokens=4, prefill_keep_ratio=0.5, fastv_layer=2,
            )
            service = InferenceService(cfg, torch.device("cpu"), default_max_new_tokens=5)
            server = WebServer(0, service)
            http_thread = Thread(target=server.serve_forever, daemon=True)
            http_thread.start()
            opener = build_opener(ProxyHandler({}))
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with opener.open(f"{base}/api/config", timeout=5) as resp:
                    cfg_data = json.load(resp)
                self.assertIn("prefill_compression", cfg_data["options"])
                for key in ("prefill_sink_tokens", "prefill_window_tokens", "prefill_keep_ratio", "fastv_layer"):
                    self.assertIn(key, cfg_data["engine_limits"])

                for slug in ("original-prefill.md", "sink-window.md", "snapkv.md", "fastv.md"):
                    with opener.open(f"{base}/tutorials/prefill-compression/{slug}", timeout=5) as resp:
                        self.assertEqual(resp.status, 200, msg=slug)

                for strategy in ("sink-window", "snapkv", "fastv"):
                    selections = dict(cfg_data["defaults"], prefill_compression=strategy, prefix="none")
                    payload = json.dumps({
                        "prompt_token_ids": [list(range(4, 24))],
                        "max_new_tokens": 5,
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
                    self.assertEqual(len(done), 1, msg=strategy)
                    metrics = done[0]["metrics"]
                    self.assertIsNotNone(metrics["kv_retained_ratio"], msg=strategy)
                    self.assertGreater(metrics["kv_retained_ratio"], 0.0, msg=strategy)
                    self.assertLess(metrics["kv_retained_ratio"], 1.0, msg=strategy)
            finally:
                server.shutdown()
                server.server_close()
                http_thread.join(timeout=5)
                service.close()


if __name__ == "__main__":
    unittest.main()
