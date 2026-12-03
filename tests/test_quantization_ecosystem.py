"""Offline tests for runtime INT4/FP8 compression and pre-quantized SafeTensors formats."""

from copy import deepcopy
import json
from pathlib import Path
from threading import Thread
import tempfile
import unittest
from urllib.request import ProxyHandler, build_opener

import torch
from safetensors.torch import save_file

from tests import create_tiny_qwen3_checkpoint, mlx_available, mps_available
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend, QKVProjection
from llm_inference_workshop.engine.compression import CompressionConfig
from llm_inference_workshop.engine.compression.formats import (
    float_to_e4m3fn_u8,
    pack_awq_w4,
    pack_gptq_w4,
    pack_modelopt_mxfp8,
    pack_modelopt_nvfp4,
    validate_quantization_config,
)
from llm_inference_workshop.engine.compression.weights import (
    FP8Embedding,
    FP8Linear,
    Int4Embedding,
    Int4Linear,
    quantize_model,
)
from llm_inference_workshop.engine.parallelism.runtime import MLX_DEVICE
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.models.config import ModelConfig
from llm_inference_workshop.models.qwen3 import Qwen3ForCausalLM
from llm_inference_workshop.web.__main__ import WebServer
from llm_inference_workshop.web.inference import InferenceService


def _module_bytes(model) -> int:
    total = 0
    seen = set()
    for t in (*model.parameters(), *model.buffers()):
        ptr = (t.untyped_storage().data_ptr(), t.numel(), t.element_size())
        if ptr not in seen:
            seen.add(ptr)
            total += t.numel() * t.element_size()
    return total


class RuntimeWeightCompressionTest(unittest.TestCase):
    def test_runtime_int4_and_fp8_accuracy_memory_and_tied_sharing(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_qwen3_checkpoint(
                Path(tmp) / "qwen3_fp32",
                torch_dtype="float32",
                hidden_size=128,
                intermediate_size=256,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                seed=77,
            )
            dense_cfg = EngineConfig(model_id=str(ckpt), device="cpu", mlp="separate", qkv_projection="packed")
            with InferenceEngine.from_pretrained(dense_cfg, device="cpu") as dense_runner:
                dense_bytes = _module_bytes(dense_runner.model)
                ids = torch.tensor([[5, 12, 23, 34, 45]])
                dense_logits = dense_runner.model(ids, use_cache=False).logits
                dense_tokens = dense_runner.generate(["tok5 tok12 tok23 tok34"], 4)

            for mode, linear_cls, emb_cls, max_ratio in (
                ("int4", Int4Linear, Int4Embedding, 0.30),
                ("fp8", FP8Linear, FP8Embedding, 0.40),
            ):
                q_cfg = EngineConfig(
                    model_id=str(ckpt), device="cpu", mlp="separate", qkv_projection="packed",
                    compression=CompressionConfig(weight_quantization=mode),
                )
                with InferenceEngine.from_pretrained(q_cfg, device="cpu") as runner:
                    self.assertIsInstance(runner.model.model.embed_tokens, emb_cls)
                    self.assertIsInstance(runner.model.lm_head, linear_cls)
                    self.assertIs(runner.model.model.embed_tokens.rows, runner.model.lm_head.rows)
                    self.assertLess(_module_bytes(runner.model), dense_bytes * max_ratio)
                    q_logits = runner.model(ids, use_cache=False).logits
                    cos = torch.nn.functional.cosine_similarity(
                        dense_logits.flatten().float(), q_logits.flatten().float(), dim=0
                    ).item()
                    self.assertGreater(cos, 0.85 if mode == "int4" else 0.99, msg=mode)
                    if mode == "int4":
                        with InferenceEngine.from_pretrained(dense_cfg, device="cpu") as ref:
                            probe = torch.randn(3, 128)
                            ref_y = ref.model.model.layers[0].mlp.down_proj(torch.randn(3, 256))
                            ref_x = torch.randn(3, 256)
                            dense_y = ref.model.model.layers[0].mlp.down_proj(ref_x)
                            q_y = runner.model.model.layers[0].mlp.down_proj(ref_x)
                            layer_cos = torch.nn.functional.cosine_similarity(
                                dense_y.flatten(), q_y.flatten(), dim=0
                            ).item()
                            self.assertGreater(layer_cos, 0.98)
                            del probe, ref_y
                    self.assertEqual(len(runner.generate(["tok5 tok12 tok23 tok34"], 4)), 1)

                if mps_available():
                    mps_cfg = EngineConfig(
                        model_id=str(ckpt), device="mps", mlp="separate", attention=AttentionBackend.SDPA,
                        compression=CompressionConfig(weight_quantization=mode),
                    )
                    with InferenceEngine.from_pretrained(mps_cfg, device="mps") as mps_runner:
                        mps_text = mps_runner.generate(["tok5 tok12 tok23 tok34"], 4)
                        self.assertEqual(len(mps_text), 1)
                        self.assertTrue(all(isinstance(t, str) for t in mps_text))

            # Negative validation checks
            for mode in ("int4", "fp8"):
                with self.assertRaises(ValueError):
                    InferenceEngine.validate(
                        EngineConfig(device="mlx", compression=CompressionConfig(weight_quantization=mode)),
                        MLX_DEVICE,
                    )
                with self.assertRaises(ValueError):
                    InferenceEngine.validate(
                        EngineConfig(device="cpu", mlp="packed", compression=CompressionConfig(weight_quantization=mode)),
                        torch.device("cpu"),
                    )
            with self.assertRaises(ValueError):
                quantize_model(Qwen3ForCausalLM.from_pretrained(ckpt), mode="int2")
            self.assertEqual(len(dense_tokens), 1)


class PreQuantizedCheckpointLoaderTest(unittest.TestCase):
    def _build_quantized_qwen3_variant(self, directory: Path, quant_config: dict, quant_kind: str) -> Path:
        base_dir = directory / "base"
        create_tiny_qwen3_checkpoint(
            base_dir,
            torch_dtype="float32",
            tie_word_embeddings=False,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            seed=99,
        )
        base_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
        q_dir = directory / quant_kind
        q_dir.mkdir(parents=True, exist_ok=True)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            if (base_dir / name).is_file():
                (q_dir / name).write_text((base_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
        new_cfg = deepcopy(base_cfg)
        new_cfg["quantization_config"] = quant_config
        (q_dir / "config.json").write_text(json.dumps(new_cfg, indent=2), encoding="utf-8")

        from safetensors.torch import load_file
        src = load_file(str(base_dir / "model.safetensors"))
        out = {}
        linear_suffixes = ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                           "gate_proj.weight", "up_proj.weight", "down_proj.weight")

        for k, v in src.items():
            if not any(k.endswith(suf) for suf in linear_suffixes):
                out[k] = v
                continue
            prefix = k[:-len(".weight")]
            if quant_kind == "fp8_row":
                scale = (v.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
                out[k] = float_to_e4m3fn_u8(v / scale).view(torch.float8_e4m3fn)
                out[f"{prefix}.weight_scale_inv"] = scale.squeeze(-1).to(torch.float32)
                out[f"{prefix}.activation_scale"] = torch.tensor(1.0, dtype=torch.float32)
            elif quant_kind == "fp8_block":
                bh, bw = 16, 16
                blocks = v.view(v.size(0) // bh, bh, v.size(1) // bw, bw)
                scale = (blocks.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12)
                expanded = scale.repeat_interleave(bh, dim=0).repeat_interleave(bw, dim=1)
                out[k] = float_to_e4m3fn_u8(v / expanded).view(torch.float8_e4m3fn)
                out[f"{prefix}.weight_scale_inv"] = scale.to(torch.float32)
            elif quant_kind == "compressed_tensors_fp8":
                scale = (v.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-12)
                out[k] = float_to_e4m3fn_u8(v / scale).view(torch.float8_e4m3fn)
                out[f"{prefix}.weight_scale"] = scale.to(torch.float32)
            elif quant_kind == "awq":
                qw, qz, sc = pack_awq_w4(v, group_size=16)
                out[f"{prefix}.qweight"] = qw
                out[f"{prefix}.qzeros"] = qz
                out[f"{prefix}.scales"] = sc
            elif quant_kind in ("gptq", "gptq_desc_act"):
                perm = torch.randperm(v.size(1)) if quant_kind == "gptq_desc_act" else None
                qw, qz, sc, g_idx = pack_gptq_w4(v, group_size=16, perm=perm)
                out[f"{prefix}.qweight"] = qw
                out[f"{prefix}.qzeros"] = qz
                out[f"{prefix}.scales"] = sc
                if perm is not None:
                    out[f"{prefix}.g_idx"] = g_idx
            elif quant_kind == "modelopt_nvfp4":
                q, bs, amax, denom = pack_modelopt_nvfp4(v)
                out[k] = q
                out[f"{prefix}.weight_scale"] = bs.view(torch.float8_e4m3fn)
                out[f"{prefix}.weight_amax"] = amax
                out[f"{prefix}.weight_outer_scale_denominator"] = denom
            elif quant_kind == "modelopt_mxfp8":
                q, bs = pack_modelopt_mxfp8(v)
                out[k] = q.view(torch.float8_e4m3fn)
                out[f"{prefix}.weight_scale"] = bs
        save_file(out, str(q_dir / "model.safetensors"))
        return base_dir, q_dir

    def test_prequantized_formats_roundtrip_and_unknown_rejection(self):
        with self.assertRaisesRegex(ValueError, "unsupported"):
            validate_quantization_config({"quant_method": "bitsandbytes", "load_in_4bit": True})
        with self.assertRaisesRegex(ValueError, "8-bit float"):
            validate_quantization_config({
                "quant_method": "compressed-tensors",
                "config_groups": {"g0": {"weights": {"num_bits": 4, "type": "int"}}},
            })
        with self.assertRaisesRegex(ValueError, "unsupported GPTQ"):
            validate_quantization_config({"quant_method": "gptq", "bits": 2, "group_size": 128})

        specs = [
            ("fp8_row", {"quant_method": "fp8"}, 0.99),
            ("fp8_block", {"quant_method": "fp8", "weight_block_size": [16, 16]}, 0.99),
            ("compressed_tensors_fp8", {
                "quant_method": "compressed-tensors",
                "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float"}}},
            }, 0.99),
            ("awq", {"quant_method": "awq", "bits": 4, "group_size": 16, "version": "gemm"}, 0.95),
            ("gptq", {"quant_method": "gptq", "bits": 4, "group_size": 16}, 0.95),
            ("gptq_desc_act", {"quant_method": "gptq", "bits": 4, "group_size": 16, "desc_act": True}, 0.95),
            ("modelopt_nvfp4", {"quant_method": "modelopt", "quant_algo": "NVFP4"}, 0.94),
            ("modelopt_mxfp8", {"quant_method": "modelopt", "quant_algo": "MXFP8"}, 0.98),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ids = torch.tensor([[6, 15, 29, 44]])
            for kind, qcfg, min_cos in specs:
                base_dir, q_dir = self._build_quantized_qwen3_variant(Path(tmp) / kind, qcfg, kind)
                ref_model = Qwen3ForCausalLM.from_pretrained(base_dir)
                ref_logits = ref_model(ids, use_cache=False).logits
                for proj in (QKVProjection.SEPARATE, QKVProjection.PACKED):
                    q_model = Qwen3ForCausalLM.from_pretrained(q_dir, qkv_projection=proj)
                    q_logits = q_model(ids, use_cache=False).logits
                    cos = torch.nn.functional.cosine_similarity(
                        ref_logits.flatten().float(), q_logits.flatten().float(), dim=0
                    ).item()
                    self.assertGreater(cos, min_cos, msg=f"{kind}/{proj}")

    def test_web_ui_advertises_int4_and_fp8_tutorials(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_qwen3_checkpoint(Path(tmp) / "qwen3_web", torch_dtype="float32", seed=5)
            service = InferenceService(
                EngineConfig(model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA),
                torch.device("cpu"),
                default_max_new_tokens=4,
            )
            server = WebServer(0, service)
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            opener = build_opener(ProxyHandler({}))
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with opener.open(f"{base}/api/config", timeout=5) as resp:
                    cfg = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(cfg["options"]["weight_quantization"], ["none", "int8", "int4", "fp8"])
                for slug in ("int4-weights", "fp8-weights"):
                    with opener.open(f"{base}/tutorials/weight-quantization/{slug}.md", timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
                service.close()


if __name__ == "__main__":
    unittest.main()
