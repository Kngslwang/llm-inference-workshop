"""Adversarial boundary, CoW isolation, and numerical parity regression tests."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tests import (
    create_tiny_decoder_checkpoint,
    create_tiny_llama_checkpoint,
    create_tiny_qwen3_checkpoint,
    mlx_available,
    mps_available,
)
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend, QKVProjection
from llm_inference_workshop.engine.attention.sdpa import sdpa_attention
from llm_inference_workshop.engine.attention.standard import standard_attention
from llm_inference_workshop.engine.compression.kv import QuantizedKVCache, dequantize, quantize
from llm_inference_workshop.engine.kv_cache.contiguous import ContiguousKVCache
from llm_inference_workshop.engine.kv_cache.paged import PagePool, PagedKVCache
from llm_inference_workshop.engine.parallelism.context import ContextKVCache
from llm_inference_workshop.engine.prefix import PrefixStrategy
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.engine.scheduler import SchedulerStrategy
from llm_inference_workshop.layers.transformer import (
    _add_rms_norm,
    _add_rms_norm_math,
    _compiled_add_rms_norm,
    _compiled_rms_norm,
    _rms_norm,
    _rms_norm_math,
)
from llm_inference_workshop.models.qwen3 import Qwen3ForCausalLM
from llm_inference_workshop.web.inference import InferenceService


class KVCacheCoWAndCapacityRegressionTest(unittest.TestCase):
    def test_contiguous_kv_repeated_fork_update_does_not_double_exponentially(self):
        cache = ContiguousKVCache()
        cache.update(torch.ones((1, 2, 10, 4)), torch.ones((1, 2, 10, 4)), layer_idx=0)
        for _ in range(15):
            snapshot = cache.fork(cache.get_seq_length(0))
            cache.update(torch.ones((1, 2, 1, 4)), torch.ones((1, 2, 1, 4)), layer_idx=0)
            snapshot.close()
        seq_len = cache.get_seq_length(0)
        buf_cap = cache._buffers[0][0].size(-2)
        self.assertEqual(seq_len, 25)
        self.assertLessEqual(
            buf_cap,
            128,
            f"ContiguousKVCache buffer capacity blew up to {buf_cap} for seq_len={seq_len} after repeated fork+update",
        )
        cache.close()

    def test_contiguous_kv_consecutive_forks_and_fork_zero(self):
        parent = ContiguousKVCache()
        k0 = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
        v0 = k0 + 10.0
        parent.update(k0, v0, 0)

        zero_child = parent.fork(0)
        self.assertEqual(zero_child.get_seq_length(0), 0)
        ck = torch.full((1, 2, 2, 4), 5.0)
        cv = torch.full((1, 2, 2, 4), -5.0)
        zero_child.update(ck, cv, 0)
        self.assertTrue(torch.equal(parent._layers[0][0], k0))
        self.assertTrue(torch.equal(zero_child._layers[0][0], ck))

        c1 = parent.fork(2)
        c2 = parent.fork(1)
        grandchild = c1.fork(1)
        parent.truncate(1)
        parent.update(torch.full((1, 2, 2, 4), 88.0), torch.full((1, 2, 2, 4), -88.0), 0)
        c1.update(torch.full((1, 2, 1, 4), 77.0), torch.full((1, 2, 1, 4), -77.0), 0)
        c2.update(torch.full((1, 2, 1, 4), 66.0), torch.full((1, 2, 1, 4), -66.0), 0)
        grandchild.update(torch.full((1, 2, 1, 4), 55.0), torch.full((1, 2, 1, 4), -55.0), 0)

        self.assertTrue(torch.equal(parent._layers[0][0][..., :1, :], k0[..., :1, :]))
        self.assertTrue(torch.equal(c1._layers[0][0][..., :2, :], k0[..., :2, :]))
        self.assertTrue(torch.equal(c2._layers[0][0][..., :1, :], k0[..., :1, :]))
        self.assertTrue(torch.equal(grandchild._layers[0][0][..., :1, :], k0[..., :1, :]))
        self.assertTrue(torch.equal(parent._layers[0][0][..., 1:, :], torch.full((1, 2, 2, 4), 88.0)))
        self.assertTrue(torch.equal(c1._layers[0][0][..., 2:, :], torch.full((1, 2, 1, 4), 77.0)))
        self.assertTrue(torch.equal(c2._layers[0][0][..., 1:, :], torch.full((1, 2, 1, 4), 66.0)))
        self.assertTrue(torch.equal(grandchild._layers[0][0][..., 1:, :], torch.full((1, 2, 1, 4), 55.0)))

    def test_context_kv_cache_fork_cow_isolation(self):
        with patch("torch.distributed.is_initialized", return_value=True), \
             patch("torch.distributed.get_world_size", return_value=2), \
             patch("torch.distributed.get_rank", return_value=0):
            parent = ContextKVCache()
            k_ctx = torch.arange(1 * 2 * 6 * 4, dtype=torch.float32).reshape(1, 2, 6, 4)
            v_ctx = k_ctx + 100.0
            parent.update(k_ctx, v_ctx, 0)

            child = parent.fork(4)
            expected_child_k = child._layers[0][0].clone()
            expected_child_v = child._layers[0][1].clone()

            parent.truncate(2)
            parent.update(torch.full((1, 2, 4, 4), 999.0), torch.full((1, 2, 4, 4), -999.0), 0)

            self.assertTrue(
                torch.equal(child._layers[0][0], expected_child_k),
                "ContextKVCache parent truncate+update overwrote forked child keys in-place",
            )
            self.assertTrue(
                torch.equal(child._layers[0][1], expected_child_v),
                "ContextKVCache parent truncate+update overwrote forked child values in-place",
            )

    @unittest.skipUnless(mlx_available(), "MLX is not available in this environment")
    def test_mlx_kv_repeated_fork_update_does_not_double_exponentially(self):
        import mlx.core as mx
        from llm_inference_workshop.engine.mlx_backend import MLXKVCache

        cache = MLXKVCache()
        cache.update(mx.ones((1, 2, 10, 4)), mx.ones((1, 2, 10, 4)), layer_idx=0)
        for _ in range(15):
            snapshot = cache.fork(cache.get_seq_length(0))
            cache.update(mx.ones((1, 2, 1, 4)), mx.ones((1, 2, 1, 4)), layer_idx=0)
            snapshot.close()
        seq_len = cache.get_seq_length(0)
        buf_cap = int(cache._buffers[0][0].shape[-2])
        self.assertEqual(seq_len, 25)
        self.assertLessEqual(
            buf_cap,
            128,
            f"MLXKVCache buffer capacity blew up to {buf_cap} for seq_len={seq_len} after repeated fork+update",
        )
        cache.close()


class SDPABoundaryEdgeCaseTest(unittest.TestCase):
    def _check_device(self, device, dtype, atol):
        gen = torch.Generator(device="cpu").manual_seed(321)
        for qh, kvh in ((8, 2), (4, 2), (4, 4)):
            q = torch.randn((3, 5, qh, 32), generator=gen).to(device=device, dtype=dtype).transpose(1, 2)
            k = torch.randn((3, 5, kvh, 32), generator=gen).to(device=device, dtype=dtype).transpose(1, 2)
            v = torch.randn((3, 5, kvh, 32), generator=gen).to(device=device, dtype=dtype).transpose(1, 2)
            scale = 32 ** -0.5

            mask = torch.tensor(
                [[0, 0, 0, 0, 0], [1, 0, 1, 0, 1], [0, 0, 1, 1, 1]],
                device=device, dtype=torch.bool,
            )
            c_std, c_sdpa = ContiguousKVCache(), ContiguousKVCache()
            o_std = standard_attention(q, k, v, layer_idx=0, cache=c_std, cache_position=torch.arange(5, device=device), attention_mask=mask, scale=scale, metadata=None)
            o_sdpa = sdpa_attention(q, k, v, layer_idx=0, cache=c_sdpa, cache_position=torch.arange(5, device=device), attention_mask=mask, scale=scale, metadata=None)
            self.assertFalse(torch.isnan(o_sdpa).any())
            self.assertTrue(torch.allclose(o_std.float(), o_sdpa.float(), atol=atol, rtol=atol))

            # 1 < query_len < key_len with attention_mask
            q2 = torch.randn((3, qh, 3, 32), generator=gen).to(device=device, dtype=dtype)
            k2 = torch.randn((3, kvh, 3, 32), generator=gen).to(device=device, dtype=dtype)
            v2 = torch.randn((3, kvh, 3, 32), generator=gen).to(device=device, dtype=dtype)
            mask2 = torch.cat([mask, torch.tensor([[0, 0, 0], [1, 1, 0], [1, 1, 1]], device=device, dtype=torch.bool)], dim=1)
            o_std2 = standard_attention(q2, k2, v2, layer_idx=0, cache=c_std, cache_position=torch.arange(5, 8, device=device), attention_mask=mask2, scale=scale, metadata=None)
            o_sdpa2 = sdpa_attention(q2, k2, v2, layer_idx=0, cache=c_sdpa, cache_position=torch.arange(5, 8, device=device), attention_mask=mask2, scale=scale, metadata=None)
            self.assertFalse(torch.isnan(o_sdpa2).any())
            self.assertTrue(torch.allclose(o_std2.float(), o_sdpa2.float(), atol=atol, rtol=atol))

            # query_len == 1 with attention_mask (row 0 still all-masked)
            q3 = torch.randn((3, qh, 1, 32), generator=gen).to(device=device, dtype=dtype)
            k3 = torch.randn((3, kvh, 1, 32), generator=gen).to(device=device, dtype=dtype)
            v3 = torch.randn((3, kvh, 1, 32), generator=gen).to(device=device, dtype=dtype)
            mask3 = torch.cat([mask2, torch.tensor([[0], [1], [1]], device=device, dtype=torch.bool)], dim=1)
            o_std3 = standard_attention(q3, k3, v3, layer_idx=0, cache=c_std, cache_position=torch.tensor([8], device=device), attention_mask=mask3, scale=scale, metadata=None)
            o_sdpa3 = sdpa_attention(q3, k3, v3, layer_idx=0, cache=c_sdpa, cache_position=torch.tensor([8], device=device), attention_mask=mask3, scale=scale, metadata=None)
            self.assertFalse(torch.isnan(o_sdpa3).any())
            self.assertTrue(torch.allclose(o_std3.float(), o_sdpa3.float(), atol=atol, rtol=atol))

    def test_sdpa_noncontiguous_and_masked_chunked_cpu(self):
        self._check_device(torch.device("cpu"), torch.float32, atol=1e-4)

    @unittest.skipUnless(mps_available(), "MPS is not available in this environment")
    def test_sdpa_noncontiguous_and_masked_chunked_mps(self):
        self._check_device(torch.device("mps"), torch.float32, atol=1e-4)
        self._check_device(torch.device("mps"), torch.float16, atol=2e-2)


class MLXAndWebBoundaryTest(unittest.TestCase):
    @unittest.skipUnless(mlx_available(), "MLX is not available in this environment")
    def test_mlx_chunked_prefill_untied_radix_and_wide_head_dim_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = create_tiny_decoder_checkpoint(
                root / "qwen3_untied_wide",
                model_type="qwen3",
                torch_dtype="float32",
                tie_word_embeddings=False,
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                seed=77,
            )
            cfg_p = ckpt / "config.json"
            cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
            cfg_d["rope_theta"] = 1000000.0
            cfg_p.write_text(json.dumps(cfg_d), encoding="utf-8")

            prompts = [[3, 4, 5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15]]
            cpu_cfg = EngineConfig(
                model_id=str(ckpt), device="cpu",
                scheduler=SchedulerStrategy.CONTINUOUS,
                prefill_chunk_size=2, max_step_tokens=6,
                prefix=PrefixStrategy.RADIX,
                qkv_projection=QKVProjection.PACKED, mlp="packed",
            )
            mlx_cfg = EngineConfig(
                model_id=str(ckpt), device="mlx",
                scheduler=SchedulerStrategy.CONTINUOUS,
                prefill_chunk_size=2, max_step_tokens=6,
                prefix=PrefixStrategy.RADIX,
                qkv_projection=QKVProjection.PACKED, mlp="packed",
            )
            with InferenceEngine.from_pretrained(cpu_cfg) as cr, InferenceEngine.from_pretrained(mlx_cfg) as mr:
                def run(r, rows, is_mlx):
                    outs = {}
                    for row in rows:
                        toks = row if is_mlx else torch.tensor([row], dtype=torch.long)
                        outs[r.submit_tokens(toks, 5, ignore_eos=True)] = []
                    while r.has_work:
                        for ev in r.step():
                            if ev.token_id is not None:
                                outs[ev.request_id].append(ev.token_id)
                    return list(outs.values())

                self.assertEqual(run(mr, prompts, True), run(cr, prompts, False))
                turn2 = [[3, 4, 5, 6, 7, 8, 9, 20, 21, 22, 23, 24], [10, 11, 12, 13, 14, 30, 31, 32]]
                self.assertEqual(run(mr, turn2, True), run(cr, turn2, False))

            # Llama3 legacy "type": "llama3" scaling + untied + cached RoPE
            llama_dir = create_tiny_llama_checkpoint(
                root / "llama_type",
                torch_dtype="float32",
                tie_word_embeddings=False,
                seed=13,
                rope_scaling={
                    "type": "llama3",
                    "factor": 4.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 64,
                },
            )
            with InferenceEngine.from_pretrained(
                EngineConfig(model_id=str(llama_dir), device="cpu", rope="cached", qkv_projection=QKVProjection.PACKED, mlp="packed")
            ) as cl, InferenceEngine.from_pretrained(
                EngineConfig(model_id=str(llama_dir), device="mlx", rope="cached", qkv_projection=QKVProjection.PACKED, mlp="packed")
            ) as ml:
                c_out, m_out = [], []
                cl.submit_tokens(torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.long), 5, ignore_eos=True)
                ml.submit_tokens([3, 4, 5, 6, 7], 5, ignore_eos=True)
                while cl.has_work:
                    c_out.extend(ev.token_id for ev in cl.step() if ev.token_id is not None)
                while ml.has_work:
                    m_out.extend(ev.token_id for ev in ml.step() if ev.token_id is not None)
                self.assertEqual(m_out, c_out)

    def test_inference_service_reload_and_validation_edges(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_qwen3_checkpoint(Path(tmp) / "ckpt", torch_dtype="float32", seed=5)
            svc = InferenceService(EngineConfig(model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA), torch.device("cpu"))
            try:
                base_sel = dict(svc.describe()["defaults"])
                for bad_job in (
                    "not-a-dict",
                    {"prompts": ["tok3"], "max_new_tokens": True, "selections": base_sel},
                    {"prompts": ["tok3"], "prompt_token_ids": [[3]], "max_new_tokens": 2, "selections": base_sel},
                    {"prompts": ["   "], "max_new_tokens": 2, "selections": base_sel},
                    {"prompts": ["tok3"], "max_new_tokens": 2, "selections": base_sel, "ignore_eos": True},
                    {"prompt_token_ids": [[-1]], "max_new_tokens": 2, "selections": base_sel},
                    {"prompt_token_ids": [[True]], "max_new_tokens": 2, "selections": base_sel},
                    {"prompts": ["tok3"], "max_new_tokens": 2, "selections": {**base_sel, "unknown": "x"}},
                ):
                    with self.assertRaises(ValueError):
                        svc.validate(bad_job)

                def run_sel(sel):
                    evs = []
                    job = {"prompt_token_ids": [[3, 4, 5]], "max_new_tokens": 3, "selections": sel, "ignore_eos": True}
                    svc.dispatch(job, svc.validate(job), evs.append)
                    return [e for e in evs if e["type"] == "done"][0]

                d1 = run_sel(base_sel)
                d2 = run_sel({**base_sel, "attention": "standard", "prefix": "radix"})
                d3 = run_sel({**base_sel, "qkv_projection": "separate", "attention": "sdpa", "prefix": "apc"})
                self.assertTrue(d1["model_reloaded"])
                self.assertFalse(d2["model_reloaded"])
                self.assertTrue(d3["model_reloaded"])
                self.assertEqual(d1["texts"], d2["texts"])
                self.assertEqual(d1["texts"], d3["texts"])
            finally:
                svc.close()


class BackportedOptimizationsRegressionTest(unittest.TestCase):
    def test_quantized_kv_cache_prealloc_cow_and_parity(self):
        cache = QuantizedKVCache()
        ref_parts = None
        gen = torch.Generator(device="cpu").manual_seed(99)

        # Zero-length guard before and after population
        ek = torch.empty((1, 2, 0, 8))
        ev = torch.empty((1, 2, 0, 8))
        ok, ov = cache.update(ek, ev, 0)
        self.assertEqual(ok.size(-2), 0)

        for step in range(72):
            k = torch.randn((1, 2, 1, 8), generator=gen)
            v = torch.randn((1, 2, 1, 8), generator=gen)
            got_k, got_v = cache.update(k, v, 0)
            kd, ks = quantize(k)
            vd, vs = quantize(v)
            new_p = (kd, ks, vd, vs)
            ref_parts = new_p if ref_parts is None else tuple(
                torch.cat((old, cur), dim=-2) for old, cur in zip(ref_parts, new_p)
            )
            self.assertTrue(torch.equal(got_k, dequantize(*ref_parts[:2], k.dtype)))
            self.assertTrue(torch.equal(got_v, dequantize(*ref_parts[2:], v.dtype)))

        ok2, ov2 = cache.update(ek, ev, 0)
        self.assertEqual(ok2.size(-2), 72)
        self.assertTrue(torch.equal(ok2, dequantize(*ref_parts[:2], torch.float32)))

        # Repeated fork + update must not blow up buffer capacity
        for _ in range(12):
            snap = cache.fork(cache.get_seq_length(0))
            cache.update(torch.ones((1, 2, 1, 8)), torch.ones((1, 2, 1, 8)), 0)
            snap.close()
        self.assertEqual(cache.get_seq_length(0), 84)
        self.assertLessEqual(cache._buffers[0][0].size(-2), 256)

        # CoW isolation after fork + truncate
        child = cache.fork(10)
        expected_ck = dequantize(*child._layers[0][:2], torch.float32).clone()
        cache.truncate(5)
        cache.update(torch.full((1, 2, 3, 8), 50.0), torch.full((1, 2, 3, 8), -50.0), 0)
        child_k, _ = child.update(torch.full((1, 2, 1, 8), 7.0), torch.full((1, 2, 1, 8), -7.0), 0)
        self.assertTrue(torch.equal(child_k[..., :10, :], expected_ck))
        cache.truncate(0)
        self.assertEqual(cache.get_seq_length(0), 0)
        child.close()

    def test_native_rms_norm_parity_and_math_paths(self):
        gen = torch.Generator(device="cpu").manual_seed(17)
        for dtype, atol in ((torch.float32, 1e-5),):
            x = torch.randn((2, 4, 64), generator=gen, dtype=dtype)
            r = torch.randn((2, 4, 64), generator=gen, dtype=dtype)
            w = torch.randn((64,), generator=gen, dtype=dtype)
            self.assertTrue(torch.allclose(_rms_norm(x, w, 1e-6), _rms_norm_math(x, w, 1e-6), atol=atol, rtol=atol))
            y_n, res_n = _add_rms_norm(x, r, w, 1e-6)
            y_m, res_m = _add_rms_norm_math(x, r, w, 1e-6)
            self.assertTrue(torch.allclose(y_n, y_m, atol=atol, rtol=atol))
            self.assertTrue(torch.equal(res_n, res_m))
            self.assertTrue(torch.allclose(_compiled_rms_norm(x, w, 1e-6), _rms_norm_math(x, w, 1e-6), atol=atol, rtol=atol))
            cy, cres = _compiled_add_rms_norm(x, r, w, 1e-6)
            self.assertTrue(torch.allclose(cy, y_m, atol=atol, rtol=atol))
            self.assertTrue(torch.equal(cres, res_m))

        if mps_available():
            dev = torch.device("mps")
            for dtype, atol in ((torch.float32, 1e-4), (torch.float16, 1e-2), (torch.bfloat16, 4e-2)):
                xm = torch.randn((2, 4, 64), generator=gen).to(device=dev, dtype=dtype)
                wm = torch.randn((64,), generator=gen).to(device=dev, dtype=dtype)
                self.assertTrue(
                    torch.allclose(_rms_norm(xm, wm, 1e-6).float(), _rms_norm_math(xm, wm, 1e-6).float(), atol=atol, rtol=atol)
                )

    def test_uniform_decode_fast_paths_padded_and_packed(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_qwen3_checkpoint(Path(tmp) / "ckpt", torch_dtype="float32", seed=21)
            devices = [torch.device("cpu")]
            if mps_available():
                devices.append(torch.device("mps"))
            for dev in devices:
                model = Qwen3ForCausalLM.from_pretrained(ckpt, torch_dtype=torch.float32).to(dev).eval()
                prompts = [
                    torch.tensor([3, 4, 5], device=dev, dtype=torch.long),
                    torch.tensor([6, 7, 8, 9], device=dev, dtype=torch.long),
                ]
                # Reference independent caches
                ref_caches = [ContiguousKVCache(), ContiguousKVCache()]
                ref_next = []
                for p, c in zip(prompts, ref_caches):
                    out = model(p[None], past_key_values=c, use_cache=True, logits_to_keep=1)
                    ref_next.append(out.logits[0, 0].argmax(-1))

                pad_caches = [ContiguousKVCache(), ContiguousKVCache()]
                model.forward_padded(prompts, past_key_values=pad_caches)
                pack_caches = [ContiguousKVCache(), ContiguousKVCache()]
                model.forward_packed(prompts, past_key_values=pack_caches)

                # Multi-step uniform decode (width == 1)
                cur = ref_next
                for _ in range(4):
                    step_ref = []
                    for i, (tok, c) in enumerate(zip(cur, ref_caches)):
                        o = model(tok.view(1, 1), past_key_values=c, use_cache=True, logits_to_keep=1)
                        step_ref.append(o.logits[:, 0])
                    step_pad = model.forward_padded([t.view(1) for t in cur], past_key_values=pad_caches).logits[:, 0]
                    step_pack = model.forward_packed([t.view(1) for t in cur], past_key_values=pack_caches).logits[:, 0]
                    expected = torch.cat(step_ref, dim=0)
                    self.assertTrue(torch.allclose(step_pad, expected, atol=1e-4, rtol=1e-4))
                    self.assertTrue(torch.allclose(step_pack, expected, atol=1e-4, rtol=1e-4))
                    cur = [row.argmax(-1) for row in expected]

    def test_decode_graph_reuses_preallocated_host_metadata(self):
        from types import SimpleNamespace
        from llm_inference_workshop.engine.decoding import GraphScope
        from llm_inference_workshop.engine.decoding.cuda_graph import DecodeGraph

        orig_empty = torch.empty

        def cpu_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            kwargs["device"] = torch.device("cpu")
            return orig_empty(*args, **kwargs)

        fake_decoder = SimpleNamespace(device=torch.device("cpu"), scope=GraphScope.DECODER)
        with patch("torch.empty", side_effect=cpu_empty):
            dg = DecodeGraph(fake_decoder, batch=2)

        host_ptr = dg.host_metadata.untyped_storage().data_ptr()

        class FakeGraph:
            def replay(self):
                pass

        dg.graph = FakeGraph()
        dg.output = torch.zeros((2, 4))
        fake_decoder.model = SimpleNamespace(compute_logits=lambda h: h)
        reqs = [
            SimpleNamespace(output=[11, 22], cache=SimpleNamespace(get_seq_length=lambda: 7, row=1)),
            SimpleNamespace(output=[33], cache=SimpleNamespace(get_seq_length=lambda: 5, row=0)),
        ]
        with patch.object(dg.metadata, "copy_", wraps=dg.metadata.copy_) as copy_spy:
            dg.run(reqs)
            copy_spy.assert_called_once()
        self.assertEqual(dg.host_metadata.untyped_storage().data_ptr(), host_ptr)
        self.assertEqual(dg.metadata.tolist(), [[22, 33], [7, 5], [1, 0]])

    @unittest.skipUnless(mlx_available(), "MLX is not available in this environment")
    def test_mlx_async_eval_pipelining_dynamic_submit_cancel_and_early_eos(self):
        import mlx.core as mx
        from llm_inference_workshop.engine.mlx_backend import MLXKVCache

        # 1. MLXKVCache CoW isolation without _layers alias
        parent = MLXKVCache()
        k0 = mx.arange(24, dtype=mx.float32).reshape(1, 2, 3, 4)
        v0 = k0 + 10.0
        parent.update(k0, v0, 0)
        child = parent.fork(2)
        expected_ck, expected_cv = k0[:, :, :2, :].tolist(), v0[:, :, :2, :].tolist()
        parent.truncate(1)
        parent.update(mx.full((1, 2, 2, 4), 99.0), mx.full((1, 2, 2, 4), -99.0), 0)
        ck, cv = child.update(mx.full((1, 2, 1, 4), 5.0), mx.full((1, 2, 1, 4), -5.0), 0)
        mx.eval(ck, cv)
        self.assertEqual(ck[:, :, :2, :].tolist(), expected_ck)
        self.assertEqual(cv[:, :, :2, :].tolist(), expected_cv)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_qwen3_checkpoint(Path(tmp) / "ckpt", torch_dtype="float32", seed=33)
            cpu_cfg = EngineConfig(
                model_id=str(ckpt), device="cpu",
                scheduler=SchedulerStrategy.CONTINUOUS,
                prefix=PrefixStrategy.RADIX,
                qkv_projection=QKVProjection.PACKED, mlp="packed",
            )
            mlx_cfg = EngineConfig(
                model_id=str(ckpt), device="mlx",
                scheduler=SchedulerStrategy.CONTINUOUS,
                prefix=PrefixStrategy.RADIX,
                qkv_projection=QKVProjection.PACKED, mlp="packed",
            )
            with InferenceEngine.from_pretrained(cpu_cfg) as cr, InferenceEngine.from_pretrained(mlx_cfg) as mr:
                # 2. Mid-run submit_tokens while a decode step is pending
                def drive_mid_submit(eng, is_mlx):
                    outs = {}
                    tok = (lambda x: x) if is_mlx else (lambda x: torch.tensor([x], dtype=torch.long))
                    r1 = eng.submit_tokens(tok([3, 4, 5]), 6, ignore_eos=True)
                    outs[r1] = []
                    for step_idx in range(2):
                        for ev in eng.step():
                            if ev.token_id is not None:
                                outs[ev.request_id].append(ev.token_id)
                        if step_idx == 1:
                            r2 = eng.submit_tokens(tok([3, 4, 5, 6, 7]), 4, ignore_eos=True)
                            outs[r2] = []
                    while eng.has_work:
                        for ev in eng.step():
                            if ev.token_id is not None:
                                outs[ev.request_id].append(ev.token_id)
                    return list(outs.values())

                self.assertEqual(drive_mid_submit(mr, True), drive_mid_submit(cr, False))

                # 3. Mid-run cancel of one request in an active 2-request batch while pending
                def drive_mid_cancel(eng, is_mlx):
                    tok = (lambda x: x) if is_mlx else (lambda x: torch.tensor([x], dtype=torch.long))
                    r1 = eng.submit_tokens(tok([3, 4, 5]), 6, ignore_eos=True)
                    r2 = eng.submit_tokens(tok([6, 7, 8, 9]), 6, ignore_eos=True)
                    out1 = []
                    for step_idx in range(2):
                        for ev in eng.step():
                            if ev.request_id == r1 and ev.token_id is not None:
                                out1.append(ev.token_id)
                        if step_idx == 1:
                            self.assertTrue(eng.cancel(r2))
                    while eng.has_work:
                        for ev in eng.step():
                            if ev.request_id == r1 and ev.token_id is not None:
                                out1.append(ev.token_id)
                    return out1

                self.assertEqual(drive_mid_cancel(mr, True), drive_mid_cancel(cr, False))

                # 4. Unequal limits / early finish in a 2-request batch + natural EOS check
                def drive_mixed_finish(eng, is_mlx):
                    tok = (lambda x: x) if is_mlx else (lambda x: torch.tensor([x], dtype=torch.long))
                    r1 = eng.submit_tokens(tok([3, 4, 5]), 3, ignore_eos=False)
                    r2 = eng.submit_tokens(tok([6, 7, 8, 9]), 6, ignore_eos=False)
                    outs = {r1: [], r2: []}
                    while eng.has_work:
                        for ev in eng.step():
                            if ev.token_id is not None:
                                outs[ev.request_id].append(ev.token_id)
                    return [outs[r1], outs[r2]]

                self.assertEqual(drive_mixed_finish(mr, True), drive_mixed_finish(cr, False))

    def test_paged_kv_cache_fork_preserves_dtype_and_compact_suffix_partial_pages(self):
        torch.manual_seed(77)
        for int8 in (True, False):
            pool = PagePool(page_size=4, capacity=32, int8=int8)
            parent = PagedKVCache(pool)
            pk = torch.randn(1, 2, 10, 8, dtype=torch.bfloat16)
            pv = torch.randn(1, 2, 10, 8, dtype=torch.bfloat16)
            sk = torch.randn(1, 2, 7, 8, dtype=torch.bfloat16)
            sv = torch.randn(1, 2, 7, 8, dtype=torch.bfloat16)
            parent.append(pk, pv, 0)
            parent.append(pk + 1.0, pv - 1.0, 1)

            forked = parent.fork(10)
            self.assertEqual(forked._dtype, torch.bfloat16)
            k0 = forked.get_keys(0)
            self.assertEqual(k0.dtype, torch.bfloat16)

            # No-op truncate preserves _dtype and does not churn page refs
            live_before = dict(pool.live)
            forked.truncate(10)
            self.assertEqual(forked._dtype, torch.bfloat16)
            self.assertEqual(dict(pool.live), live_before)

            # Multi-page suffix compaction: base_len=10 (page 2 offset 2), suffix len=7 (pages 2..4)
            forked.append(sk, sv, 0)
            forked.append(sk + 2.0, sv - 2.0, 1)
            keep_offsets = [0, 2, 5, 6]
            forked.compact_suffix(10, keep_offsets)
            self.assertEqual(forked._dtype, torch.bfloat16)
            self.assertEqual(forked.get_seq_length(0), 14)
            self.assertEqual(forked.get_seq_length(1), 14)
            self.assertEqual(parent.get_seq_length(0), 10)

            out_k0 = forked.get_keys(0)
            self.assertEqual(out_k0.dtype, torch.bfloat16)
            if not int8:
                expected = torch.cat([pk, sk[:, :, keep_offsets, :]], dim=-2)
                self.assertTrue(torch.equal(out_k0, expected))
            else:
                ref = PagedKVCache(pool)
                ref.append(pk, pv, 0)
                ref.append(sk[:, :, keep_offsets, :], sv[:, :, keep_offsets, :], 0)
                self.assertTrue(torch.allclose(out_k0.float(), ref.get_keys(0).float(), atol=5e-2))
                ref.close()

            forked.close()
            parent.close()
            self.assertEqual(pool.live[0], 0)
            self.assertEqual(pool.live[1], 0)

    def test_compact_suffix_multi_layer_hoists_gather_idx(self):
        torch.manual_seed(41)
        for cache_cls in (ContiguousKVCache, QuantizedKVCache):
            cache = cache_cls()
            refs = {}
            for layer_idx in range(4):
                k = torch.randn((1, 2, 12, 8), dtype=torch.bfloat16)
                v = torch.randn((1, 2, 12, 8), dtype=torch.bfloat16)
                cache.update(k, v, layer_idx)
                refs[layer_idx] = (k, v)
            forked = cache.fork(12)
            keep_offsets = [0, 2, 4]  # base_len=6 -> keep [6, 8, 10]
            orig_tensor = torch.tensor
            calls = []

            def spy_tensor(*args, **kwargs):
                calls.append((args, kwargs))
                return orig_tensor(*args, **kwargs)

            with patch("torch.tensor", side_effect=spy_tensor):
                forked.compact_suffix(6, keep_offsets)

            self.assertEqual(len(calls), 1, msg=f"{cache_cls.__name__} built gather_idx {len(calls)} times across 4 layers")
            for layer_idx in range(4):
                self.assertEqual(forked.get_seq_length(layer_idx), 9)
                self.assertEqual(cache.get_seq_length(layer_idx), 12)
                k_orig, _ = refs[layer_idx]
                expected = torch.cat((k_orig[..., :6, :], k_orig[..., [6, 8, 10], :]), dim=-2)
                if cache_cls is ContiguousKVCache:
                    self.assertTrue(torch.equal(forked.get_keys(layer_idx), expected))
                else:
                    self.assertTrue(torch.allclose(forked.get_keys(layer_idx, dtype=torch.float32), expected.float(), atol=0.1))
            forked.close()
            cache.close()

    def test_ragged_truncate_suffix_and_compact_suffix_tail_across_caches(self):
        torch.manual_seed(67)
        k0 = torch.randn((1, 2, 20, 8), dtype=torch.bfloat16)
        v0 = torch.randn((1, 2, 20, 8), dtype=torch.bfloat16)
        k1 = torch.randn((1, 2, 12, 8), dtype=torch.bfloat16)
        v1 = torch.randn((1, 2, 12, 8), dtype=torch.bfloat16)
        pool_f16 = PagePool(page_size=4, capacity=32, int8=False)
        pool_i8 = PagePool(page_size=4, capacity=32, int8=True)
        caches = [
            ContiguousKVCache(),
            QuantizedKVCache(),
            PagedKVCache(pool_f16),
            PagedKVCache(pool_i8),
        ]
        try:
            for cache in caches:
                cache.update(k0.clone(), v0.clone(), 0)
                cache.update(k1.clone(), v1.clone(), 1)
                with self.assertRaises(ValueError):
                    cache.truncate_suffix(-1)
                with self.assertRaises(ValueError):
                    cache.truncate_suffix(13)  # exceeds layer 1 length 12
                with self.assertRaises(ValueError):
                    cache.compact_suffix_tail(5, [0, 5])  # 5 >= suffix_len

                # Compact trailing 6 tokens keeping [0, 2, 5] -> layer 0: 14+3=17, layer 1: 6+3=9
                cache.compact_suffix_tail(6, [0, 2, 5])
                self.assertEqual(cache.get_seq_length(0), 17)
                self.assertEqual(cache.get_seq_length(1), 9)
                exp0 = torch.cat((k0[..., :14, :], k0[..., [14, 16, 19], :]), dim=-2)
                exp1 = torch.cat((k1[..., :6, :], k1[..., [6, 8, 11], :]), dim=-2)
                if isinstance(cache, ContiguousKVCache) and type(cache) is ContiguousKVCache:
                    self.assertTrue(torch.equal(cache.get_keys(0), exp0))
                    self.assertTrue(torch.equal(cache.get_keys(1), exp1))
                elif isinstance(cache, PagedKVCache) and not cache.pool.int8:
                    self.assertTrue(torch.equal(cache.get_keys(0), exp0))
                    self.assertTrue(torch.equal(cache.get_keys(1), exp1))
                else:
                    self.assertTrue(torch.allclose(cache.get_keys(0, dtype=torch.float32), exp0.float(), atol=0.1))
                    self.assertTrue(torch.allclose(cache.get_keys(1, dtype=torch.float32), exp1.float(), atol=0.1))

                # Truncate suffix by 2 tokens -> layer 0: 15, layer 1: 7
                cache.truncate_suffix(2)
                self.assertEqual(cache.get_seq_length(0), 15)
                self.assertEqual(cache.get_seq_length(1), 7)
                cache.close()
            for p in (pool_f16, pool_i8):
                self.assertEqual(p.live.get(0, 0), 0)
                self.assertEqual(p.live.get(1, 0), 0)
        finally:
            for c in caches:
                c.close()


if __name__ == "__main__":
    unittest.main()
