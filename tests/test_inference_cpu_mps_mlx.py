"""End-to-end synthetic Qwen3/Llama3 inference parity tests on CPU, MPS, and MLX."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import torch

from tests import (
    create_tiny_llama_checkpoint,
    create_tiny_qwen3_checkpoint,
    mlx_available,
    mps_available,
)
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend, QKVProjection
from llm_inference_workshop.engine.compression import CompressionConfig
from llm_inference_workshop.engine.kv_cache import KVCacheAllocation
from llm_inference_workshop.engine.prefix import PrefixStrategy
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.engine.scheduler import SchedulerStrategy


def _run_tokens(runner: InferenceEngine, token_rows: list[list[int]], max_new_tokens: int, *, ignore_eos: bool = True):
    outputs = {}
    reused = {}
    for row in token_rows:
        tensor = torch.tensor([row], dtype=torch.long)
        rid = runner.submit_tokens(tensor, max_new_tokens, ignore_eos=ignore_eos)
        outputs[rid] = []
        reused[rid] = 0
    while runner.has_work:
        for event in runner.step():
            reused[event.request_id] = event.reused_tokens
            if event.token_id is not None:
                outputs[event.request_id].append(event.token_id)
    rids = list(outputs.keys())
    return [outputs[rid] for rid in rids], [reused[rid] for rid in rids]


class SyntheticInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.qwen3_fp32 = create_tiny_qwen3_checkpoint(root / "qwen3_fp32", torch_dtype="float32", seed=42)
        cls.qwen3_bf16 = create_tiny_qwen3_checkpoint(root / "qwen3_bf16", torch_dtype="bfloat16", seed=42)
        cls.qwen3_sharded = create_tiny_qwen3_checkpoint(
            root / "qwen3_sharded", torch_dtype="float32", seed=42, sharded=True
        )
        cls.llama3_fp32 = create_tiny_llama_checkpoint(
            root / "llama3_fp32",
            torch_dtype="float32",
            seed=99,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64,
            },
        )
        cls.qwen3_moe_dir = root / "qwen3_moe_stub"
        create_tiny_qwen3_checkpoint(cls.qwen3_moe_dir, torch_dtype="float32", seed=11)
        import json
        cfg_path = cls.qwen3_moe_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.update(
            {
                "model_type": "qwen3_moe",
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 64,
                "decoder_sparse_step": 1,
            }
        )
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        cls.batch_tokens = [
            [3, 4, 5],
            [3, 4, 5, 6, 7, 8],
            [9, 10],
        ]
        cls.batch_prompts = [
            "tok3 tok4 tok5",
            "tok3 tok4 tok5 tok6 tok7 tok8",
            "tok9 tok10",
        ]
        cls.cpu_baseline = cls._reference_cpu_outputs()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @classmethod
    def _reference_cpu_outputs(cls):
        cfg = EngineConfig(
            model_id=str(cls.qwen3_fp32),
            device="cpu",
            attention=AttentionBackend.STANDARD,
            qkv_projection=QKVProjection.SEPARATE,
            input_layout="dense",
        )
        with InferenceEngine.from_pretrained(cfg) as runner:
            single = []
            for row in cls.batch_tokens:
                outs, _ = _run_tokens(runner, [row], 6, ignore_eos=True)
                single.append(outs[0])
            batched, _ = _run_tokens(runner, cls.batch_tokens, 6, ignore_eos=True)
            texts = runner.generate(cls.batch_prompts, 6)
        assert single == batched, f"CPU single vs batched mismatch: {single} != {batched}"
        return {"tokens": batched, "texts": texts}

    def test_cpu_variants_and_lifecycle(self):
        base = EngineConfig(model_id=str(self.qwen3_fp32), device="cpu")
        variants = [
            replace(base, attention=AttentionBackend.SDPA, qkv_projection=QKVProjection.SEPARATE),
            replace(base, attention=AttentionBackend.SDPA, qkv_projection=QKVProjection.PACKED),
            replace(base, attention=AttentionBackend.STANDARD, qkv_projection=QKVProjection.PACKED, input_layout="packed"),
            replace(base, attention=AttentionBackend.SDPA, mlp="packed", rope="cached", residual_norm="fused", rms_norm="compiled"),
            replace(
                base,
                scheduler=SchedulerStrategy.CONTINUOUS,
                kv_cache=KVCacheAllocation.PAGED,
                attention=AttentionBackend.PAGED,
                prefix=PrefixStrategy.APC,
                page_size=4,
            ),
            replace(
                base,
                scheduler=SchedulerStrategy.CACHE_AWARE,
                kv_cache=KVCacheAllocation.PAGED,
                attention=AttentionBackend.PAGED,
                prefix=PrefixStrategy.RADIX,
                page_size=4,
            ),
        ]
        for cfg in variants:
            with InferenceEngine.from_pretrained(cfg) as runner:
                tokens, _ = _run_tokens(runner, self.batch_tokens, 6, ignore_eos=True)
                self.assertEqual(tokens, self.cpu_baseline["tokens"], msg=str(cfg))
                self.assertEqual(runner.generate(self.batch_prompts, 6), self.cpu_baseline["texts"], msg=str(cfg))

        # Prefix cache hit verification on CPU (APC and Radix)
        for prefix_mode, block_size in ((PrefixStrategy.APC, 4), (PrefixStrategy.RADIX, 4)):
            cfg = replace(
                base,
                scheduler=SchedulerStrategy.CACHE_AWARE,
                kv_cache=KVCacheAllocation.PAGED,
                attention=AttentionBackend.PAGED,
                prefix=prefix_mode,
                page_size=block_size,
            )
            with InferenceEngine.from_pretrained(cfg) as runner:
                out1, _ = _run_tokens(runner, [[3, 4, 5, 6, 7, 8]], 4, ignore_eos=True)
                out2, reused2 = _run_tokens(runner, [[3, 4, 5, 6, 7, 8, 9]], 4, ignore_eos=True)
                self.assertGreater(reused2[0], 0, msg=f"expected prefix reuse for {prefix_mode}")
                self.assertEqual(len(out1[0]), 4)
                self.assertEqual(len(out2[0]), 4)

        # Chunked prefill + cancel + has_work
        chunked_cfg = replace(base, prefill_chunk_size=2, max_step_tokens=8)
        with InferenceEngine.from_pretrained(chunked_cfg) as runner:
            self.assertFalse(runner.has_work)
            rid1 = runner.submit_tokens(torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.long), 4, ignore_eos=True)
            rid2 = runner.submit_tokens(torch.tensor([[9, 10, 11]], dtype=torch.long), 4, ignore_eos=True)
            self.assertTrue(runner.has_work)
            self.assertTrue(runner.cancel(rid2))
            self.assertFalse(runner.cancel(rid2))
            collected = []
            while runner.has_work:
                for ev in runner.step():
                    if ev.request_id == rid1 and ev.token_id is not None:
                        collected.append(ev.token_id)
            self.assertEqual(collected, self.cpu_baseline["tokens"][1][:4])

        # INT8 weight and KV cache quantization
        int8_cfg = replace(
            base,
            mlp="separate",
            compression=CompressionConfig(weight_quantization="int8", kv_cache_quantization="int8"),
        )
        with InferenceEngine.from_pretrained(int8_cfg) as runner:
            out_int8, _ = _run_tokens(runner, self.batch_tokens, 4, ignore_eos=True)
            self.assertEqual([len(row) for row in out_int8], [4, 4, 4])

    @unittest.skipUnless(mps_available(), "MPS is not available in this environment")
    def test_mps_greedy_parity_and_bfloat16(self):
        base = EngineConfig(model_id=str(self.qwen3_fp32), device="mps")
        variants = [
            replace(base, attention=AttentionBackend.STANDARD, qkv_projection=QKVProjection.SEPARATE),
            replace(base, attention=AttentionBackend.SDPA, qkv_projection=QKVProjection.PACKED, input_layout="dense"),
            replace(base, attention=AttentionBackend.SDPA, qkv_projection=QKVProjection.PACKED, input_layout="packed"),
            replace(
                base,
                scheduler=SchedulerStrategy.CACHE_AWARE,
                kv_cache=KVCacheAllocation.PAGED,
                attention=AttentionBackend.PAGED,
                prefix=PrefixStrategy.RADIX,
                page_size=4,
            ),
        ]
        for cfg in variants:
            with InferenceEngine.from_pretrained(cfg) as runner:
                tokens, _ = _run_tokens(runner, self.batch_tokens, 6, ignore_eos=True)
                self.assertEqual(tokens, self.cpu_baseline["tokens"], msg=str(cfg))
                self.assertEqual(runner.generate(self.batch_prompts, 6), self.cpu_baseline["texts"], msg=str(cfg))

        # Verify submit_tokens / cancel / has_work on MPS
        with InferenceEngine.from_pretrained(replace(base, attention=AttentionBackend.SDPA)) as runner:
            rid = runner.submit_tokens(torch.tensor([[3, 4, 5]], dtype=torch.long), 4, ignore_eos=True)
            self.assertTrue(runner.has_work)
            self.assertTrue(runner.cancel(rid))
            self.assertFalse(runner.has_work)

        # Verify bfloat16 checkpoint loads and generates cleanly on MPS
        bf16_cfg = EngineConfig(model_id=str(self.qwen3_bf16), device="mps", attention=AttentionBackend.SDPA)
        with InferenceEngine.from_pretrained(bf16_cfg) as runner:
            outs, _ = _run_tokens(runner, self.batch_tokens, 4, ignore_eos=True)
            self.assertEqual([len(row) for row in outs], [4, 4, 4])

    @unittest.skipUnless(mlx_available(), "MLX is not available in this environment")
    def test_mlx_greedy_parity_batching_prefix_and_sharded(self):
        import mlx.core as mx
        from llm_inference_workshop.engine.mlx_backend import MLXInferenceEngine

        base = EngineConfig(model_id=str(self.qwen3_fp32), device="mlx")
        matrix = [
            replace(base, attention=AttentionBackend.STANDARD, qkv_projection=QKVProjection.SEPARATE, mlp="separate"),
            replace(base, attention=AttentionBackend.SDPA, qkv_projection=QKVProjection.PACKED, mlp="packed"),
            replace(base, attention=AttentionBackend.SDPA, qkv_projection=QKVProjection.PACKED, input_layout="packed", rope="cached"),
            replace(base, scheduler=SchedulerStrategy.CONTINUOUS, attention=AttentionBackend.SDPA, prefix=PrefixStrategy.APC, page_size=4),
            replace(base, scheduler=SchedulerStrategy.CACHE_AWARE, attention=AttentionBackend.SDPA, prefix=PrefixStrategy.RADIX, page_size=4),
        ]
        for cfg in matrix:
            with InferenceEngine.from_pretrained(cfg) as runner:
                self.assertIsInstance(runner, MLXInferenceEngine)
                tokens, _ = _run_tokens(runner, self.batch_tokens, 6, ignore_eos=True)
                self.assertEqual(tokens, self.cpu_baseline["tokens"], msg=str(cfg))
                self.assertEqual(runner.generate(self.batch_prompts, 6), self.cpu_baseline["texts"], msg=str(cfg))

        # Prefix cache reuse parity (APC & Radix)
        for prefix_mode in (PrefixStrategy.APC, PrefixStrategy.RADIX):
            with InferenceEngine.from_pretrained(
                replace(base, scheduler=SchedulerStrategy.CACHE_AWARE, prefix=prefix_mode, page_size=4)
            ) as mlx_runner, InferenceEngine.from_pretrained(
                replace(base, device="cpu", scheduler=SchedulerStrategy.CACHE_AWARE, prefix=prefix_mode, page_size=4)
            ) as cpu_runner:
                mlx_runner.submit_tokens([3, 4, 5, 6, 7, 8], 4, ignore_eos=True)
                while mlx_runner.has_work:
                    mlx_runner.step()

                cpu_runner.submit_tokens(torch.tensor([[3, 4, 5, 6, 7, 8, 9]], dtype=torch.long), 4, ignore_eos=True)
                cpu_out = []
                while cpu_runner.has_work:
                    for ev in cpu_runner.step():
                        if ev.token_id is not None:
                            cpu_out.append(ev.token_id)

                mlx_rid = mlx_runner.submit_tokens(mx.array([3, 4, 5, 6, 7, 8, 9]), 4, ignore_eos=True)
                mlx_out = []
                reused_val = 0
                while mlx_runner.has_work:
                    for ev in mlx_runner.step():
                        if ev.request_id == mlx_rid:
                            reused_val = ev.reused_tokens
                            if ev.token_id is not None:
                                mlx_out.append(ev.token_id)
                self.assertGreater(reused_val, 0, msg=f"expected MLX prefix hit for {prefix_mode}")
                self.assertEqual(mlx_out, cpu_out, msg=f"MLX prefix-hit parity failed for {prefix_mode}")

        # Chunked prefill, cancel, and input types (torch.Tensor, mx.array, list[int])
        with InferenceEngine.from_pretrained(replace(base, prefill_chunk_size=2, max_step_tokens=8)) as runner:
            rid1 = runner.submit_tokens([3, 4, 5, 6, 7, 8], 4, ignore_eos=True)
            rid2 = runner.submit_tokens(mx.array([[9, 10, 11]]), 4, ignore_eos=True)
            self.assertTrue(runner.has_work)
            self.assertTrue(runner.cancel(rid2))
            self.assertFalse(runner.cancel(rid2))
            collected = []
            while runner.has_work:
                for ev in runner.step():
                    if ev.request_id == rid1 and ev.token_id is not None:
                        collected.append(ev.token_id)
            self.assertEqual(collected, self.cpu_baseline["tokens"][1][:4])

        # Sharded SafeTensors + bfloat16 + Llama3 RoPE scaling
        with InferenceEngine.from_pretrained(EngineConfig(model_id=str(self.qwen3_sharded), device="mlx")) as runner:
            tokens, _ = _run_tokens(runner, self.batch_tokens, 6, ignore_eos=True)
            self.assertEqual(tokens, self.cpu_baseline["tokens"])

        with InferenceEngine.from_pretrained(EngineConfig(model_id=str(self.qwen3_bf16), device="mlx")) as runner:
            tokens, _ = _run_tokens(runner, self.batch_tokens, 4, ignore_eos=True)
            self.assertEqual([len(row) for row in tokens], [4, 4, 4])

        with InferenceEngine.from_pretrained(
            EngineConfig(model_id=str(self.llama3_fp32), device="cpu")
        ) as cpu_llama, InferenceEngine.from_pretrained(
            EngineConfig(model_id=str(self.llama3_fp32), device="mlx")
        ) as mlx_llama:
            cpu_toks, _ = _run_tokens(cpu_llama, self.batch_tokens, 6, ignore_eos=True)
            mlx_toks, _ = _run_tokens(mlx_llama, self.batch_tokens, 6, ignore_eos=True)
            self.assertEqual(mlx_toks, cpu_toks)

        # Reject qwen3_moe on MLX
        with self.assertRaises(ValueError):
            InferenceEngine.from_pretrained(EngineConfig(model_id=str(self.qwen3_moe_dir), device="mlx"))


if __name__ == "__main__":
    unittest.main()
