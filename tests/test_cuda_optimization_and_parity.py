"""Static, FakeTensor CUDA, interface parity, and CPU/MPS shared-logic tests for M5."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tests import mps_available
from tests.test_model_families import _create_mistral_checkpoint, _create_qwen2_checkpoint
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention.flash import flash_attention
from llm_inference_workshop.engine.attention.online import OnlineSoftmax, paged_attention
from llm_inference_workshop.engine.attention.standard import standard_attention
from llm_inference_workshop.engine.compression import weights as wmod
from llm_inference_workshop.engine.compression.formats import (
    dequantize_modelopt_nvfp4,
    e4m3fn_to_float,
    float_to_e4m3fn_u8,
)
from llm_inference_workshop.engine.compression.kv import (
    QuantizedKVCache,
    dequantize as kv_dequantize,
    quantize as kv_quantize,
)
from llm_inference_workshop.engine.compression.weights import (
    FP8Linear,
    FP8WeightRows,
    Int4Linear,
    Int8Linear,
    WeightRows,
    dequantize_int4,
)
from llm_inference_workshop.engine.decoding.cuda_graph import GraphDecoder
from llm_inference_workshop.engine.decoding.greedy import load_model
from llm_inference_workshop.engine.decoding.speculative import DraftTree, TreeAttentionMetadata
from llm_inference_workshop.engine.kv_cache.contiguous import ContiguousKVCache
from llm_inference_workshop.engine.kv_cache.paged import PagePool, PagedKVCache
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.layers.projection import PackedQKVLinear
from llm_inference_workshop.layers.transformer import RMSNorm, _rms_norm_math
from llm_inference_workshop.models.config import ModelConfig
from llm_inference_workshop.models.mistral import MistralForCausalLM


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCudaStaticAndSchemas(unittest.TestCase):
    def test_m5_modules_ast_valid(self):
        rel_paths = (
            "llm_inference_workshop/engine/attention/flash.py",
            "llm_inference_workshop/engine/attention/online.py",
            "llm_inference_workshop/engine/decoding/cuda_graph.py",
            "llm_inference_workshop/engine/compression/weights.py",
            "llm_inference_workshop/engine/compression/formats.py",
            "llm_inference_workshop/engine/compression/kv.py",
            "llm_inference_workshop/layers/transformer.py",
            "llm_inference_workshop/layers/variants.py",
            "llm_inference_workshop/engine/runner.py",
        )
        for rel in rel_paths:
            src = (REPO_ROOT / rel).read_text(encoding="utf-8")
            ast.parse(src, filename=rel)

    def test_flash_and_standard_signature_parity(self):
        self.assertEqual(
            list(inspect.signature(flash_attention).parameters),
            list(inspect.signature(standard_attention).parameters),
        )
        self.assertEqual(
            list(inspect.signature(paged_attention).parameters),
            list(inspect.signature(standard_attention).parameters),
        )

    def test_aten_int_mm_and_scaled_mm_schemas(self):
        int_mm_args = [arg.name for arg in torch.ops.aten._int_mm.default._schema.arguments]
        self.assertEqual(int_mm_args[:2], ["self", "mat2"])
        scaled_args = [arg.name for arg in torch.ops.aten._scaled_mm.default._schema.arguments]
        for expected in ("self", "mat2", "scale_a", "scale_b", "bias", "out_dtype", "use_fast_accum"):
            self.assertIn(expected, scaled_args)


class TestFlashAttentionGuardrails(unittest.TestCase):
    def test_flash_attention_validation_rejections_before_cache_mutation(self):
        def call(q, k, v, *, cache=None, attn_mask=None, sliding_window=None, softcap=None, metadata=None):
            return flash_attention(
                q, k, v,
                layer_idx=0, cache=cache, cache_position=torch.arange(q.size(-2) if q.ndim >= 2 else 1),
                attention_mask=attn_mask, scale=0.125, metadata=metadata,
                sliding_window=sliding_window, softcap=softcap,
            )

        with patch.object(torch.Tensor, "is_cuda", new=property(lambda self: True)):
            # FP32 rejected explicitly
            q32 = torch.randn((1, 8, 4, 64), dtype=torch.float32)
            k32 = torch.randn((1, 4, 4, 64), dtype=torch.float32)
            v32 = torch.randn((1, 4, 4, 64), dtype=torch.float32)
            cache = ContiguousKVCache()
            with self.assertRaisesRegex(ValueError, "float16|bfloat16"):
                call(q32, k32, v32, cache=cache)
            self.assertEqual(cache.get_seq_length(0), 0)

            # Mismatched K/V dtype rejected before cache.update
            qb = torch.randn((1, 8, 4, 64), dtype=torch.bfloat16)
            kb = torch.randn((1, 4, 4, 64), dtype=torch.bfloat16)
            vh = torch.randn((1, 4, 4, 64), dtype=torch.float16)
            with self.assertRaisesRegex(ValueError, "float16|bfloat16"):
                call(qb, kb, vh, cache=cache)
            self.assertEqual(cache.get_seq_length(0), 0)

            # Rank != 4 rejected
            with self.assertRaisesRegex(ValueError, "4-D"):
                call(qb.squeeze(0), kb.squeeze(0), kb.squeeze(0))

            # Head dim mismatch and > 256 rejected
            with self.assertRaisesRegex(ValueError, "head_dim"):
                call(qb, torch.randn((1, 4, 4, 32), dtype=torch.bfloat16), torch.randn((1, 4, 4, 32), dtype=torch.bfloat16))
            with self.assertRaisesRegex(ValueError, "256"):
                call(
                    torch.randn((1, 4, 4, 288), dtype=torch.bfloat16),
                    torch.randn((1, 4, 4, 288), dtype=torch.bfloat16),
                    torch.randn((1, 4, 4, 288), dtype=torch.bfloat16),
                )

            # GQA head mismatch / non-divisibility rejected
            with self.assertRaisesRegex(ValueError, "heads"):
                call(
                    torch.randn((1, 7, 4, 64), dtype=torch.bfloat16),
                    torch.randn((1, 4, 4, 64), dtype=torch.bfloat16),
                    torch.randn((1, 4, 4, 64), dtype=torch.bfloat16),
                )
            with self.assertRaisesRegex(ValueError, "heads"):
                call(
                    torch.randn((1, 8, 4, 64), dtype=torch.bfloat16),
                    torch.randn((1, 4, 4, 64), dtype=torch.bfloat16),
                    torch.randn((1, 2, 4, 64), dtype=torch.bfloat16),
                )

            # query_len > past_length + key_len rejected before cache.update on empty & pre-populated caches
            k_init = torch.randn((1, 4, 2, 64), dtype=torch.bfloat16)
            v_init = torch.randn((1, 4, 2, 64), dtype=torch.bfloat16)
            k_step = torch.randn((1, 4, 4, 64), dtype=torch.bfloat16)
            v_step = torch.randn((1, 4, 4, 64), dtype=torch.bfloat16)
            for make_cache in (
                ContiguousKVCache,
                QuantizedKVCache,
                lambda: PagedKVCache(PagePool(page_size=4, capacity=4)),
            ):
                empty_cache = make_cache()
                with self.assertRaisesRegex(ValueError, "query length"):
                    call(
                        torch.randn((1, 8, 6, 64), dtype=torch.bfloat16),
                        k_step,
                        v_step,
                        cache=empty_cache,
                    )
                self.assertEqual(empty_cache.get_seq_length(0), 0)
                empty_cache.close()

        for make_cache in (
            ContiguousKVCache,
            QuantizedKVCache,
            lambda: PagedKVCache(PagePool(page_size=4, capacity=4)),
        ):
            pop_cache = make_cache()
            pop_cache.update(k_init, v_init, 0)
            self.assertEqual(pop_cache.get_seq_length(0), 2)
            with patch.object(torch.Tensor, "is_cuda", new=property(lambda self: True)):
                with self.assertRaisesRegex(ValueError, "query length"):
                    call(
                        torch.randn((1, 8, 7, 64), dtype=torch.bfloat16),
                        k_step,
                        v_step,
                        cache=pop_cache,
                    )
            self.assertEqual(pop_cache.get_seq_length(0), 2)
            pop_cache.close()

        # Device mismatch rejected when is_cuda is False/mixed
        if mps_available():
            q_cpu = torch.randn((1, 8, 4, 64), dtype=torch.bfloat16)
            k_mps = torch.randn((1, 4, 4, 64), dtype=torch.bfloat16, device="mps")
            v_mps = torch.randn((1, 4, 4, 64), dtype=torch.bfloat16, device="mps")
            with self.assertRaisesRegex(ValueError, "CUDA"):
                call(q_cpu, k_mps, v_mps)


class TestRMSNormCompileAndDtypeParity(unittest.TestCase):
    def test_add_and_normalize_honors_use_compiled_for_both_unit_offsets(self):
        x = torch.randn((1, 3, 64), dtype=torch.bfloat16)
        r = torch.randn((1, 3, 64), dtype=torch.bfloat16)
        for unit in (False, True):
            norm = RMSNorm(64, 1e-6, unit_offset=unit)
            norm.weight.data = norm.weight.data.to(torch.bfloat16)
            target_compiled = (
                "llm_inference_workshop.layers.transformer._compiled_add_unit_rms_norm"
                if unit
                else "llm_inference_workshop.layers.transformer._compiled_add_rms_norm"
            )
            norm.use_compiled = False
            with patch.object(torch.Tensor, "is_cuda", new=property(lambda self: True)), patch(
                target_compiled, side_effect=AssertionError("compiled op must not run when use_compiled=False")
            ):
                y, res = norm.add_and_normalize(x, r)
                self.assertEqual(y.dtype, torch.bfloat16)
                self.assertEqual(res.dtype, torch.bfloat16)

            norm.use_compiled = True
            with patch.object(torch.Tensor, "is_cuda", new=property(lambda self: True)), patch(
                target_compiled, return_value=(torch.ones_like(x), x + r)
            ) as mock_fn:
                norm.add_and_normalize(x, r)
                mock_fn.assert_called_once()

    def test_rms_norm_math_mixed_dtype_does_not_promote_bf16_or_fp16(self):
        w_fp32 = torch.ones((64,), dtype=torch.float32) * 1.25
        for dt in (torch.bfloat16, torch.float16):
            x = torch.randn((2, 5, 64), dtype=dt)
            out_false = _rms_norm_math(x, w_fp32, 1e-6, unit_offset=False)
            out_true = _rms_norm_math(x, w_fp32, 1e-6, unit_offset=True)
            self.assertEqual(out_false.dtype, dt)
            self.assertEqual(out_true.dtype, dt)

        # Bit-exact when weight dtype matches hidden dtype
        x_bf = torch.randn((2, 5, 64), dtype=torch.bfloat16)
        w_bf = torch.randn((64,), dtype=torch.bfloat16)
        fp32 = x_bf.float()
        ref = w_bf * (fp32 * (fp32.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()).to(torch.bfloat16)
        self.assertTrue(torch.equal(_rms_norm_math(x_bf, w_bf, 1e-6, unit_offset=False), ref))


class TestFakeTensorCudaQuantFastPaths(unittest.TestCase):
    def test_int8_fp8_int4_kv_formats_fake_cuda_dispatch_and_fallbacks(self):
        with FakeTensorMode():
            # Int8Linear: SM75+ M>16 triggers _int_mm; M<=16, M=0, unaligned K/N, or SM70 fall back
            w_i8 = torch.randint(-127, 127, (64, 32), device="cuda", dtype=torch.int8)
            s_i8 = torch.ones((64, 1), device="cuda", dtype=torch.float32) * 0.02
            b_i8 = torch.randn((64,), device="cuda", dtype=torch.float32)

            for dt in (torch.bfloat16, torch.float16, torch.float32):
                x_big = torch.randn((2, 10, 32), device="cuda", dtype=dt)
                with patch("llm_inference_workshop.engine.compression.weights._cuda_capability", return_value=(7, 5)), \
                     patch("torch._int_mm", wraps=torch._int_mm) as spy_int_mm:
                    y = Int8Linear._forward_chunk(x_big, w_i8, s_i8, b_i8)
                    spy_int_mm.assert_called_once()
                    self.assertEqual(y.shape, (2, 10, 64))
                    self.assertEqual(y.dtype, dt)

            for bad_m, cap in ((1, (8, 9)), (16, (8, 9)), (0, (8, 9)), (20, (7, 0))):
                x_fb = torch.randn((bad_m, 32), device="cuda", dtype=torch.bfloat16)
                with patch("llm_inference_workshop.engine.compression.weights._cuda_capability", return_value=cap), \
                     patch("torch._int_mm", side_effect=AssertionError("_int_mm should not run")):
                    y_fb = Int8Linear._forward_chunk(x_fb, w_i8, s_i8, b_i8)
                    self.assertEqual(y_fb.shape, (bad_m, 64))

            # Unaligned K=10 falls back cleanly
            w_unaligned = torch.randint(-127, 127, (64, 10), device="cuda", dtype=torch.int8)
            with patch("llm_inference_workshop.engine.compression.weights._cuda_capability", return_value=(8, 9)), \
                 patch("torch._int_mm", side_effect=AssertionError("_int_mm should not run")):
                y_u = Int8Linear._forward_chunk(torch.randn((20, 10), device="cuda", dtype=torch.bfloat16), w_unaligned, s_i8, b_i8)
                self.assertEqual(y_u.shape, (20, 64))

            # FP8Linear: SM90+ rowwise vs SM89 tensorwise vs fallback
            w_fp8 = torch.randint(0, 100, (64, 32), device="cuda", dtype=torch.uint8)
            s_fp8 = torch.ones((64, 1), device="cuda", dtype=torch.bfloat16) * 0.05
            for cap, exp_scale_a_ndim in (((9, 0), 2), ((8, 9), 1)):
                for m in (1, 15):
                    for dt in (torch.bfloat16, torch.float16, torch.float32):
                        x_fp8 = torch.randn((m, 32), device="cuda", dtype=dt)
                        with patch("llm_inference_workshop.engine.compression.weights._cuda_capability", return_value=cap), \
                             patch("torch._scaled_mm", wraps=torch._scaled_mm) as spy_scaled:
                            y_fp8 = FP8Linear._forward_chunk(x_fp8, w_fp8, s_fp8, b_i8)
                            spy_scaled.assert_called_once()
                            kw = spy_scaled.call_args.kwargs
                            self.assertEqual(kw["scale_a"].ndim, exp_scale_a_ndim)
                            if cap == (8, 9) and dt == torch.float16:
                                self.assertEqual(kw["out_dtype"], torch.float32)
                            self.assertEqual(y_fp8.shape, (m, 64))
                            self.assertEqual(y_fp8.dtype, dt)

            for m_bad, k_bad, cap in ((0, 32, (9, 0)), (4, 10, (9, 0)), (4, 32, (8, 0))):
                w_test = w_fp8 if k_bad == 32 else torch.randint(0, 100, (64, k_bad), device="cuda", dtype=torch.uint8)
                with patch("llm_inference_workshop.engine.compression.weights._cuda_capability", return_value=cap), \
                     patch("torch._scaled_mm", side_effect=AssertionError("_scaled_mm should not run")):
                    y_fb = FP8Linear._forward_chunk(
                        torch.randn((m_bad, k_bad), device="cuda", dtype=torch.bfloat16),
                        w_test, s_fp8, None,
                    )
                    self.assertEqual(y_fb.shape, (m_bad, 64))

            # Int4 dequantize_int4 CUDA compiled/int32 LUT path + tokens==0 fast return
            packed = torch.randint(0, 255, (64, 16), device="cuda", dtype=torch.uint8)
            scales4 = torch.ones((64, 1), device="cuda", dtype=torch.bfloat16)
            with patch.object(wmod, "_compiled_dequantize_int4_exact", wraps=wmod._dequantize_int4_exact_impl) as spy_dq4:
                w4 = dequantize_int4(packed, scales4, 32, 32, torch.bfloat16)
                spy_dq4.assert_called_once()
                self.assertEqual(w4.shape, (64, 32))
                self.assertEqual(w4.dtype, torch.bfloat16)

            fake_lin4 = SimpleNamespace(
                rows=SimpleNamespace(in_features=32, group_size=32),
            )
            y0 = Int4Linear._forward_chunk(fake_lin4, torch.empty((0, 32), device="cuda", dtype=torch.bfloat16), packed, scales4, None)
            self.assertEqual(y0.shape, (0, 64))

            # formats.py on CUDA FakeTensor (no .cpu() copy in float_to_e4m3fn_u8)
            raw_cuda = torch.randn((16, 32), device="cuda", dtype=torch.bfloat16)
            u8_cuda = float_to_e4m3fn_u8(raw_cuda)
            self.assertEqual(u8_cuda.device.type, "cuda")
            self.assertEqual(u8_cuda.dtype, torch.uint8)
            self.assertEqual(e4m3fn_to_float(u8_cuda, dtype=torch.bfloat16).dtype, torch.bfloat16)

            nv_w = torch.randint(0, 255, (16, 16), device="cuda", dtype=torch.uint8)
            nv_s = torch.ones((16, 2), device="cuda", dtype=torch.uint8)
            nv_a = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            nv_out = dequantize_modelopt_nvfp4(nv_w, nv_s, nv_a, dtype=torch.bfloat16)
            self.assertEqual(nv_out.shape, (16, 32))
            self.assertEqual(nv_out.device.type, "cuda")

            # kv.py quantize/dequantize CUDA FakeTensor path
            kv_t = torch.randn((1, 4, 8, 32), device="cuda", dtype=torch.bfloat16)
            kq, ks = kv_quantize(kv_t)
            self.assertEqual(kq.dtype, torch.int8)
            self.assertEqual(ks.dtype, torch.bfloat16)
            k_rec = kv_dequantize(kq, ks, torch.bfloat16)
            self.assertEqual(k_rec.dtype, torch.bfloat16)
            self.assertEqual(k_rec.device.type, "cuda")

    def test_lut_caches_remain_safe_inside_fake_cuda_after_cpu_warmup(self):
        # Warm CPU LUT caches first to ensure FakeTensorMode does not touch real CPU tensors.
        w_cpu = torch.randn((16, 32), dtype=torch.bfloat16)
        packed_cpu, scales_cpu, in_f, gs = wmod.quantize_int4(w_cpu, group_size=32)
        _ = dequantize_int4(packed_cpu, scales_cpu, in_f, gs, torch.bfloat16)
        _ = wmod._unit_fp32_scale(torch.device("cpu"))
        _ = wmod._nf4_byte_lut(torch.device("cpu"), torch.float32)

        from llm_inference_workshop.engine.compression import formats as fmod

        _ = fmod._e4m3fn_lut(torch.device("cpu"), torch.float32)
        _ = fmod._e2m1_byte_lut(torch.device("cpu"), torch.float32)

        with FakeTensorMode():
            packed_cuda = torch.randint(0, 255, (16, 16), device="cuda", dtype=torch.uint8)
            scales_cuda = torch.ones((16, 1), device="cuda", dtype=torch.bfloat16)
            out4 = dequantize_int4(packed_cuda, scales_cuda, 32, 32, torch.bfloat16)
            self.assertEqual(out4.device.type, "cuda")
            self.assertEqual(out4.dtype, torch.bfloat16)

            nv_w = torch.randint(0, 255, (16, 16), device="cuda", dtype=torch.uint8)
            nv_s = torch.ones((16, 2), device="cuda", dtype=torch.uint8)
            nv_a = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            nv_out = dequantize_modelopt_nvfp4(nv_w, nv_s, nv_a, dtype=torch.bfloat16)
            self.assertEqual(nv_out.device.type, "cuda")
            self.assertEqual(nv_out.dtype, torch.bfloat16)

            unit_s = wmod._unit_fp32_scale(packed_cuda.device)
            self.assertEqual(unit_s.device.type, "cuda")
            e4_lut = fmod._e4m3fn_lut(packed_cuda.device, torch.bfloat16)
            self.assertEqual(e4_lut.device.type, "cuda")


class TestCpuNumericalParityForCudaMath(unittest.TestCase):
    def test_int8_cuda_math_numerical_parity_and_fp16_overflow_guard(self):
        torch.manual_seed(101)
        # Small scale tests FP16 overflow safety (weights * 127 without scale could exceed 65504 if summed directly)
        lin = torch.nn.Linear(64, 48, bias=True, dtype=torch.float16)
        with torch.no_grad():
            lin.weight.mul_(0.005)
            lin.bias.mul_(0.05)
        rows = WeightRows(lin.weight)
        q_lin = Int8Linear(lin, rows)

        x = torch.randn((2, 12, 64), dtype=torch.float16) * 0.5  # M=24 > 16
        ref = q_lin(x)
        cuda_math = wmod._int8_cuda_linear_impl(
            x.reshape(-1, 64), rows.values, rows.scales, q_lin.bias, torch.float16
        ).reshape(2, 12, 48)
        self.assertEqual(cuda_math.dtype, torch.float16)
        self.assertTrue(cuda_math.isfinite().all())
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), cuda_math.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.995)

        # Verify PackedQKVLinear + 1-D fallback + 3-D routing with patched is_cuda
        qkv = PackedQKVLinear(64, 32, 16, bias=True).to(torch.bfloat16)
        qkv_rows = WeightRows(qkv.weight)
        qkv_i8 = Int8Linear(qkv, qkv_rows)
        x3 = torch.randn((2, 10, 64), dtype=torch.bfloat16)
        with patch.object(torch.Tensor, "is_cuda", new=property(lambda self: True)), \
             patch("llm_inference_workshop.engine.compression.weights._cuda_capability", return_value=(8, 0)):
            q_out, k_out, v_out = qkv_i8(x3)
            self.assertEqual(q_out.shape, (2, 10, 32))
            self.assertEqual(k_out.shape, (2, 10, 16))
            self.assertEqual(v_out.shape, (2, 10, 16))
            y1d = qkv_i8(torch.randn((64,), dtype=torch.bfloat16))
            self.assertEqual(len(y1d), 3)
            self.assertEqual(y1d[0].shape, (32,))

    def test_fp8_tensorwise_cuda_math_numerical_parity_and_fp16_overflow_guard(self):
        torch.manual_seed(202)
        lin = torch.nn.Linear(64, 48, bias=True, dtype=torch.float16)
        with torch.no_grad():
            lin.weight.mul_(0.002)
            lin.bias.mul_(0.05)
        rows = FP8WeightRows(lin.weight)
        q_lin = FP8Linear(lin, rows)

        x = torch.randn((3, 5, 64), dtype=torch.float16) * 0.5  # M=15 (non-multiple of 16)
        ref = q_lin(x)
        cuda_math = wmod._fp8_cuda_tensorwise_impl(
            x.reshape(-1, 64), rows.values, rows.scales, q_lin.bias, torch.float16
        ).reshape(3, 5, 48)
        self.assertEqual(cuda_math.dtype, torch.float16)
        self.assertTrue(cuda_math.isfinite().all())
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), cuda_math.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.995)


class TestGraphDecoderAndPagedAttentionParity(unittest.TestCase):
    def test_graph_decoder_rejects_mistral_sliding_window_and_validates_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mistral_sw = _create_mistral_checkpoint(root / "mistral_sw", sliding_window=3)
            mistral_full = _create_mistral_checkpoint(root / "mistral_full", sliding_window=None)
            m_sw = MistralForCausalLM.from_pretrained(mistral_sw, torch_dtype=torch.bfloat16)
            m_full = MistralForCausalLM.from_pretrained(mistral_full, torch_dtype=torch.bfloat16)

            with patch("llm_inference_workshop.engine.decoding.cuda_graph.load_flash_kv", return_value=lambda *a, **kw: None), \
                 patch("torch.cuda.Stream", return_value=None):
                with self.assertRaisesRegex(ValueError, "flash-graph"):
                    GraphDecoder(m_sw, slots=2, device=torch.device("cpu"))

                # InferenceEngine.validate also rejects Mistral(sliding_window=3) when model_config is passed
                with patch("llm_inference_workshop.engine.runner.load_flash_kv", return_value=lambda *a, **kw: None):
                    with self.assertRaisesRegex(ValueError, "flash-graph"):
                        InferenceEngine.validate(
                            EngineConfig(device="cuda", attention="flash-graph"),
                            torch.device("cuda"),
                            model_config=m_sw.config,
                        )

                # Full-attention Mistral (sliding_window=None) initializes cleanly
                gd = GraphDecoder(m_full, slots=1, device=torch.device("cpu"))
                with self.assertRaisesRegex(ValueError, "at least one"):
                    GraphDecoder(m_full, slots=0, device=torch.device("cpu"))

                slot = gd.reserve(8)
                with self.assertRaisesRegex(RuntimeError, "exhausted"):
                    gd.reserve(8)
                with self.assertRaisesRegex(ValueError, "batch size 1"):
                    slot.update(torch.zeros((2, 2, 1, 12)), torch.zeros((2, 2, 1, 12)), 0)
                with self.assertRaisesRegex(ValueError, "at least one request"):
                    gd.decode([])
                with self.assertRaisesRegex(ValueError, "exceeds reserved slots"):
                    gd.decode([SimpleNamespace(), SimpleNamespace()])
                slot.close()
                gd.close()

    def test_paged_attention_parity_long_context_softcap_window_tree_eviction_and_fork(self):
        torch.manual_seed(303)
        scale = 32 ** -0.5

        # 1. Long context end > 1024 (1100 tokens -> chunked OnlineSoftmax with _ONLINE_CHUNK_TOKENS=512)
        for int8 in (False, True):
            pool = PagePool(page_size=16, capacity=128, int8=int8)
            pg = PagedKVCache(pool)
            st = QuantizedKVCache() if int8 else ContiguousKVCache()

            qp = torch.randn((1, 8, 1088, 32), dtype=torch.bfloat16)
            kp = torch.randn((1, 4, 1088, 32), dtype=torch.bfloat16)
            vp = torch.randn((1, 4, 1088, 32), dtype=torch.bfloat16)
            pos_p = torch.arange(1088)
            o_st = standard_attention(qp, kp, vp, layer_idx=0, cache=st, cache_position=pos_p, attention_mask=None, scale=scale, metadata=None)
            o_pg = paged_attention(qp, kp, vp, layer_idx=0, cache=pg, cache_position=pos_p, attention_mask=None, scale=scale, metadata=None)
            self.assertLess((o_st.float() - o_pg.float()).abs().max().item(), 2e-2)

            qd = torch.randn((1, 8, 1, 32), dtype=torch.bfloat16)
            kd = torch.randn((1, 4, 1, 32), dtype=torch.bfloat16)
            vd = torch.randn((1, 4, 1, 32), dtype=torch.bfloat16)
            pos_d = torch.tensor([1088])
            o_st_d = standard_attention(qd, kd, vd, layer_idx=0, cache=st, cache_position=pos_d, attention_mask=None, scale=scale, metadata=None)
            o_pg_d = paged_attention(qd, kd, vd, layer_idx=0, cache=pg, cache_position=pos_d, attention_mask=None, scale=scale, metadata=None)
            self.assertLess((o_st_d.float() - o_pg_d.float()).abs().max().item(), 2e-2)

            pg.close()
            st.close()

        # 2. Chunked prefill (1 < q_len < end), sliding_window, softcap, tree_mask + logical_past_length (_evicted > 0), and fork
        pool = PagePool(page_size=4, capacity=64, int8=False)
        pg = PagedKVCache(pool)
        st = ContiguousKVCache()
        k0 = torch.randn((1, 2, 12, 32), dtype=torch.float32)
        v0 = torch.randn((1, 2, 12, 32), dtype=torch.float32)
        pg.append(k0, v0, 0)
        st.update(k0, v0, 0)
        pg.record_eviction(0, 6)
        st.record_eviction(0, 6)

        tree = DraftTree(tokens=[1, 2, 3, 4], parents=[-1, 0, 0, 1], depths=[0, 1, 1, 2])
        meta = TreeAttentionMetadata(tree.build_mask(torch.device("cpu")))
        qt = torch.randn((1, 4, 4, 32), dtype=torch.float32)
        kt = torch.randn((1, 2, 4, 32), dtype=torch.float32)
        vt = torch.randn((1, 2, 4, 32), dtype=torch.float32)

        # Intentionally pass cache_position=None to test logical_past_length propagation
        pg_fork = pg.fork(12)
        st_fork = st.fork(12)
        o_st_sw = standard_attention(qt, kt, vt, layer_idx=0, cache=st_fork, cache_position=None, attention_mask=None, scale=scale, metadata=meta, sliding_window=6)
        o_pg_sw = paged_attention(qt, kt, vt, layer_idx=0, cache=pg_fork, cache_position=None, attention_mask=None, scale=scale, metadata=meta, sliding_window=6)
        self.assertLess((o_st_sw - o_pg_sw).abs().max().item(), 1e-5)

        o_st_sc = standard_attention(qt, kt, vt, layer_idx=0, cache=st, cache_position=None, attention_mask=None, scale=scale, metadata=meta, sliding_window=6, softcap=30.0)
        o_pg_sc = paged_attention(qt, kt, vt, layer_idx=0, cache=pg, cache_position=None, attention_mask=None, scale=scale, metadata=meta, sliding_window=6, softcap=30.0)
        self.assertLess((o_st_sc - o_pg_sc).abs().max().item(), 1e-5)

        # OnlineSoftmax preserves combine_ranks & multi-chunk consistency
        sm = OnlineSoftmax(qt, 2, scale, softcap=None)
        allowed = torch.ones((1, 1, 1, 4, 12), dtype=torch.bool)
        sm.add(k0[:, :, :5, :], v0[:, :, :5, :], allowed[..., :5])
        sm.add(k0[:, :, 5:, :], v0[:, :, 5:, :], allowed[..., 5:])
        self.assertEqual(sm.finish().shape, qt.shape)

        pg_fork.close()
        pg.close()
        st_fork.close()
        st.close()

    def test_greedy_load_model_rejects_sliding_window_on_flash_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mistral_sw = _create_mistral_checkpoint(root / "mistral_sw", sliding_window=3)
            mistral_full = _create_mistral_checkpoint(root / "mistral_full", sliding_window=None)
            qwen2_sw = _create_qwen2_checkpoint(root / "qwen2_sw", sliding_window=4)

            for bad_ckpt in (mistral_sw, qwen2_sw):
                cfg = ModelConfig.from_directory(bad_ckpt)
                with self.assertRaisesRegex(ValueError, "flash-graph"):
                    load_model(
                        bad_ckpt,
                        cfg,
                        torch.device("cpu"),
                        EngineConfig(model_id=str(bad_ckpt), device="cpu", attention="flash-graph"),
                    )

            full_cfg = ModelConfig.from_directory(mistral_full)
            loaded = load_model(
                mistral_full,
                full_cfg,
                torch.device("cpu"),
                EngineConfig(model_id=str(mistral_full), device="cpu", attention="flash-graph"),
            )
            self.assertIsInstance(loaded, MistralForCausalLM)


if __name__ == "__main__":
    unittest.main()
