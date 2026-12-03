"""Tests for Mac device resolution, XML configs, dtype policy, and engine validation."""

from types import SimpleNamespace
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

from tests import REPO_ROOT, mlx_available, mps_available
from llm_inference_workshop.cli import read_config
from llm_inference_workshop.config import ENGINE_CHOICES, EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend, QKVProjection
from llm_inference_workshop.engine.compression import CompressionConfig
from llm_inference_workshop.engine.kv_cache import KVCacheAllocation
from llm_inference_workshop.engine.parallelism import ParallelismStrategy
from llm_inference_workshop.engine.prefix import PrefixStrategy
from llm_inference_workshop.engine.runner import InferenceEngine


class EngineDefaultsAndConfigsTest(unittest.TestCase):
    def test_engine_config_defaults_preserved(self):
        cfg = EngineConfig()
        self.assertEqual(cfg.device, "cuda")
        self.assertEqual(cfg.attention, AttentionBackend.STANDARD)
        self.assertEqual(cfg.qkv_projection, QKVProjection.PACKED)
        self.assertEqual(AttentionBackend.SDPA.value, "sdpa")
        self.assertIn("sdpa", ENGINE_CHOICES["attention"])

    def test_existing_cuda_xml_configs_preserved(self):
        existing = [
            "configs/qwen3.xml",
            "configs/qwen3-paged.xml",
            "configs/qwen3-graph.xml",
            "configs/qwen3-graph-optimized.xml",
            "configs/qwen3-graph-separate-qkv.xml",
            "configs/qwen3-graph-matched.xml",
        ]
        for rel in existing:
            req = read_config(REPO_ROOT / rel)
            self.assertEqual(req.engine.device, "cuda", msg=rel)

    def test_mac_xml_configs_parse(self):
        mps_req = read_config(REPO_ROOT / "configs/qwen3-mps.xml")
        self.assertEqual(mps_req.engine.device, "mps")
        self.assertEqual(mps_req.engine.attention, AttentionBackend.SDPA)
        self.assertEqual(mps_req.engine.qkv_projection, QKVProjection.PACKED)
        self.assertEqual(mps_req.max_new_tokens, 64)

        mlx_req = read_config(REPO_ROOT / "configs/qwen3-mlx.xml")
        self.assertEqual(mlx_req.engine.device, "mlx")
        self.assertEqual(mlx_req.engine.attention, AttentionBackend.SDPA)
        self.assertEqual(mlx_req.engine.qkv_projection, QKVProjection.PACKED)
        self.assertEqual(mlx_req.max_new_tokens, 64)

        cpu_req = read_config(REPO_ROOT / "configs/qwen3-cpu.xml")
        self.assertEqual(cpu_req.engine.device, "cpu")
        self.assertEqual(cpu_req.engine.attention, AttentionBackend.SDPA)
        self.assertEqual(cpu_req.engine.qkv_projection, QKVProjection.PACKED)
        self.assertEqual(cpu_req.max_new_tokens, 32)


class DeviceResolutionTest(unittest.TestCase):
    def test_generation_device_cpu_and_auto(self):
        from llm_inference_workshop.engine.decoding.greedy import generation_device

        self.assertEqual(generation_device("cpu"), torch.device("cpu"))

        with patch("torch.cuda.is_available", return_value=False), \
                patch("llm_inference_workshop.engine.parallelism.runtime.mps_is_available", return_value=False):
            self.assertEqual(generation_device("auto"), torch.device("cpu"))

        with patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(generation_device("auto"), torch.device("cuda"))

        if mps_available():
            with patch("torch.cuda.is_available", return_value=False):
                self.assertEqual(generation_device("auto"), torch.device("mps"))

    def test_generation_device_errors(self):
        from llm_inference_workshop.engine.decoding.greedy import generation_device

        with self.assertRaises(ValueError):
            generation_device("mlx")

        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError) as ctx:
                generation_device("cuda")
            msg = str(ctx.exception).lower()
            self.assertTrue("cpu" in msg or "mps" in msg or "auto" in msg)

        with patch("llm_inference_workshop.engine.parallelism.runtime.mps_is_available", return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                generation_device("mps")
            msg = str(ctx.exception).lower()
            self.assertIn("mps", msg)

    def test_backend_device_and_resolve_target_device(self):
        from llm_inference_workshop.engine.parallelism.runtime import (
            MLX_DEVICE,
            BackendDevice,
            resolve_target_device,
            synchronize_device,
        )

        self.assertEqual(MLX_DEVICE.type, "mlx")
        self.assertIsNone(MLX_DEVICE.index)
        self.assertEqual(str(MLX_DEVICE), "mlx")
        self.assertEqual(MLX_DEVICE, "mlx")
        self.assertEqual(MLX_DEVICE, BackendDevice("mlx"))
        self.assertNotEqual(MLX_DEVICE, "cpu")

        self.assertEqual(resolve_target_device("cpu"), torch.device("cpu"))
        self.assertEqual(resolve_target_device(torch.device("cpu")), torch.device("cpu"))
        synchronize_device(torch.device("cpu"))

        if mps_available():
            self.assertEqual(resolve_target_device("auto"), torch.device("mps"))
            synchronize_device(torch.device("mps"))

        with patch.dict(sys.modules, {"mlx": None, "mlx.core": None}):
            with self.assertRaises(RuntimeError):
                resolve_target_device("mlx")

    @unittest.skipUnless(mlx_available(), "MLX is not available in this environment")
    def test_inference_device_mlx_available(self):
        from llm_inference_workshop.engine.parallelism.runtime import (
            MLX_DEVICE,
            device_name,
            inference_device,
            resolve_target_device,
            synchronize_device,
        )

        self.assertEqual(resolve_target_device("mlx"), MLX_DEVICE)
        with inference_device("mlx") as dev:
            self.assertEqual(dev, MLX_DEVICE)
            self.assertEqual(dev.type, "mlx")
            self.assertIn("MLX", device_name(dev))
            synchronize_device(dev)

    def test_inference_device_mlx_missing_or_multirank(self):
        from llm_inference_workshop.engine.parallelism.runtime import inference_device

        with patch.dict(os.environ, {"WORLD_SIZE": "2"}):
            with self.assertRaises((RuntimeError, ValueError)):
                with inference_device("mlx"):
                    pass

        with patch.dict(sys.modules, {"mlx": None, "mlx.core": None}):
            with self.assertRaises(RuntimeError):
                with inference_device("mlx"):
                    pass

    def test_preferred_torch_dtype_and_device_name(self):
        from llm_inference_workshop.engine.decoding.greedy import mps_supports_bfloat16, preferred_torch_dtype
        from llm_inference_workshop.engine.parallelism.runtime import device_name

        self.assertEqual(device_name(torch.device("cpu")), "CPU")
        self.assertEqual(preferred_torch_dtype(torch.device("cpu")), torch.float32)
        self.assertEqual(preferred_torch_dtype(torch.device("cuda")), "auto")

        if mps_available():
            name = device_name(torch.device("mps"))
            self.assertIn("MPS", name)
            self.assertNotEqual(name, "CPU")

            mps_dev = torch.device("mps")
            self.assertEqual(
                preferred_torch_dtype(mps_dev, SimpleNamespace(torch_dtype="float32")),
                torch.float32,
            )
            self.assertEqual(
                preferred_torch_dtype(mps_dev, SimpleNamespace(torch_dtype="float16")),
                torch.float16,
            )
            expected_bf16 = torch.bfloat16 if mps_supports_bfloat16() else torch.float16
            self.assertEqual(
                preferred_torch_dtype(mps_dev, SimpleNamespace(torch_dtype="bfloat16")),
                expected_bf16,
            )
            with patch.dict(os.environ, {"UNILLM_MPS_DTYPE": "float16"}):
                self.assertEqual(
                    preferred_torch_dtype(mps_dev, SimpleNamespace(torch_dtype="float32")),
                    torch.float16,
                )


class ValidationMatrixTest(unittest.TestCase):
    def _validate_rejected(self, device, **kwargs):
        with self.assertRaises(ValueError, msg=f"device={device}, kwargs={kwargs}"):
            InferenceEngine.validate(EngineConfig(**kwargs), device)

    def test_cpu_and_mps_validation(self):
        devices = [torch.device("cpu")]
        if mps_available():
            devices.append(torch.device("mps"))

        for dev in devices:
            InferenceEngine.validate(EngineConfig(device=dev.type, attention=AttentionBackend.STANDARD), dev)
            InferenceEngine.validate(EngineConfig(device=dev.type, attention=AttentionBackend.SDPA), dev)
            self._validate_rejected(dev, attention=AttentionBackend.FLASH)
            self._validate_rejected(dev, attention=AttentionBackend.FLASH_GRAPH)
            self._validate_rejected(dev, parallelism=ParallelismStrategy.PIPELINE)
            self._validate_rejected(dev, parallelism=ParallelismStrategy.TENSOR)
            self._validate_rejected(dev, parallelism=ParallelismStrategy.CONTEXT)
            self._validate_rejected(dev, parallelism=ParallelismStrategy.EXPERT)

    def test_mlx_validation_matrix(self):
        from llm_inference_workshop.engine.parallelism.runtime import MLX_DEVICE

        for attention in (AttentionBackend.STANDARD, AttentionBackend.SDPA):
            for qkv in (QKVProjection.SEPARATE, QKVProjection.PACKED):
                for mlp in ("separate", "packed"):
                    for prefix in (PrefixStrategy.NONE, PrefixStrategy.APC, PrefixStrategy.RADIX):
                        for layout in ("dense", "packed"):
                            for rope in ("standard", "cached"):
                                InferenceEngine.validate(
                                    EngineConfig(
                                        device="mlx",
                                        attention=attention,
                                        qkv_projection=qkv,
                                        mlp=mlp,
                                        prefix=prefix,
                                        input_layout=layout,
                                        rope=rope,
                                    ),
                                    MLX_DEVICE,
                                )

        self._validate_rejected(MLX_DEVICE, attention=AttentionBackend.FLASH)
        self._validate_rejected(MLX_DEVICE, attention=AttentionBackend.FLASH_GRAPH)
        self._validate_rejected(MLX_DEVICE, kv_cache=KVCacheAllocation.PAGED, attention=AttentionBackend.PAGED)
        self._validate_rejected(MLX_DEVICE, kv_cache=KVCacheAllocation.PAGED)
        self._validate_rejected(MLX_DEVICE, compression=CompressionConfig(weight_quantization="int8"))
        self._validate_rejected(MLX_DEVICE, compression=CompressionConfig(kv_cache_quantization="int8"))
        self._validate_rejected(MLX_DEVICE, rms_norm="compiled")
        self._validate_rejected(MLX_DEVICE, residual_norm="fused")
        self._validate_rejected(MLX_DEVICE, rope="cached-fused")
        self._validate_rejected(MLX_DEVICE, rope="cached-qk-fused")
        self._validate_rejected(MLX_DEVICE, parallelism=ParallelismStrategy.PIPELINE)
        self._validate_rejected(MLX_DEVICE, parallelism=ParallelismStrategy.TENSOR)
        self._validate_rejected(MLX_DEVICE, embedding="vocab_parallel")
        self._validate_rejected(MLX_DEVICE, output_projection="row_parallel")
        self._validate_rejected(MLX_DEVICE, lm_head="vocab_parallel")

    def test_optional_mlx_and_torch_compile_import_safety(self):
        script = (
            "import builtins, sys\n"
            "real_import = builtins.__import__\n"
            "def blocked(name, *args, **kwargs):\n"
            "    if name == 'mlx' or name.startswith('mlx.'):\n"
            "        raise ImportError('mlx blocked for test')\n"
            "    return real_import(name, *args, **kwargs)\n"
            "builtins.__import__ = blocked\n"
            "import torch\n"
            "torch.compile = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError('compile unsupported'))\n"
            "import llm_inference_workshop\n"
            "from llm_inference_workshop.engine.runner import InferenceEngine\n"
            "from llm_inference_workshop.engine.attention.sdpa import sdpa_attention\n"
            "assert 'mlx' not in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
