"""Offline tests for runtime INT4/FP8 compression and pre-quantized SafeTensors formats."""

from copy import deepcopy
import json
from pathlib import Path
from threading import Thread
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

import torch
from safetensors.torch import save_file

from tests import create_tiny_qwen3_checkpoint, mps_available
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend, QKVProjection
from llm_inference_workshop.engine.compression import CompressionConfig
from llm_inference_workshop.engine.compression.formats import (
    dequantize_awq_w4,
    float_to_e4m3fn_u8,
    pack_awq_w4,
    pack_gptq_w4,
    pack_modelopt_mxfp8,
    pack_modelopt_nvfp4,
    validate_quantization_config,
)
from llm_inference_workshop.engine.compression.kv import (
    QuantizedKVCache,
    dequantize as kv_dequantize,
    quantize as kv_quantize,
)
from llm_inference_workshop.engine.compression.weights import (
    FP8Embedding,
    FP8Linear,
    FP8WeightRows,
    Int4Embedding,
    Int4Linear,
    Int4WeightRows,
    Int8Embedding,
    Int8Linear,
    WeightRows,
    dequantize_int4,
    quantize_int4,
    quantize_model,
)
from llm_inference_workshop.engine.decoding.greedy import load_model
from llm_inference_workshop.engine.kv_cache.paged import PagePool, PagedKVCache
from llm_inference_workshop.engine.parallelism.runtime import MLX_DEVICE
from llm_inference_workshop.engine.runner import InferenceEngine
from llm_inference_workshop.models.checkpoint import _dequantize_checkpoint_tensors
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


class QuantizationDefectsAndOptimizationsRegressionTest(unittest.TestCase):
    def test_validate_quantization_config_rejects_awq_gemv_and_ct_kv_cache_scheme(self):
        with self.assertRaisesRegex(ValueError, "unsupported AWQ"):
            validate_quantization_config({"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemv"})
        with self.assertRaisesRegex(ValueError, "kv_cache_scheme"):
            validate_quantization_config({
                "quant_method": "compressed-tensors",
                "config_groups": {"g0": {"weights": {"num_bits": 8, "type": "float"}}},
                "kv_cache_scheme": {"num_bits": 8, "type": "float"},
            })
        self.assertEqual(
            validate_quantization_config({
                "quant_method": "compressed-tensors",
                "config_groups": {"g0": {"weights": {"num_bits": 8, "type": "FLOAT"}}},
                "kv_cache_scheme": None,
            }),
            "fp8",
        )
        with self.assertRaises(ValueError):
            dequantize_awq_w4(
                torch.zeros((16, 2), dtype=torch.int32),
                torch.zeros((2, 2), dtype=torch.int32),
                torch.ones((1, 16), dtype=torch.float32),
                group_size=16,
            )

    def test_aux_scale_consumption_orphan_rejection_and_nvfp4_missing_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, q_dir = PreQuantizedCheckpointLoaderTest()._build_quantized_qwen3_variant(
                Path(tmp) / "fp8", {"quant_method": "fp8"}, "fp8_row"
            )
            from safetensors.torch import load_file

            raw = load_file(str(q_dir / "model.safetensors"))
            # Add scoped aux scales for quantized linear, unquantized linear, and attention module.
            raw["model.layers.0.self_attn.q_proj.input_scale_inv"] = torch.tensor(1.0)
            raw["model.layers.0.self_attn.q_proj.weight_scale_2"] = torch.tensor(1.0)
            raw["model.layers.0.self_attn.k_scale"] = torch.tensor(1.0)
            raw["model.layers.0.self_attn.v_scale"] = torch.tensor(1.0)
            raw["model.layers.0.self_attn.kv_scale"] = torch.tensor(1.0)
            raw["lm_head.input_scale"] = torch.tensor(1.0)
            save_file(raw, str(q_dir / "model.safetensors"))
            loaded = Qwen3ForCausalLM.from_pretrained(q_dir)
            self.assertIsNotNone(loaded)

            # Truly orphan scale keys must still fail explicitly.
            raw_orphan = load_file(str(q_dir / "model.safetensors"))
            raw_orphan["model.layers.0.nonexistent_proj.input_scale_inv"] = torch.tensor(1.0)
            save_file(raw_orphan, str(q_dir / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "unexpected checkpoint weight"):
                Qwen3ForCausalLM.from_pretrained(q_dir)

        # FP8 tensor missing weight_scale / weight_scale_inv must fail explicitly.
        with self.assertRaisesRegex(ValueError, "missing FP8 weight scale"):
            _dequantize_checkpoint_tensors(
                {"model.layers.0.mlp.gate_proj.weight": float_to_e4m3fn_u8(torch.ones(16, 16)).view(torch.float8_e4m3fn)},
                {"quant_method": "fp8"},
                "fp8",
                torch.float32,
            )

        # NVFP4 missing weight_amax and weight_scale_2 must NOT fall back to MXFP8.
        with self.assertRaisesRegex(ValueError, "incomplete ModelOpt NVFP4 scales"):
            _dequantize_checkpoint_tensors(
                {
                    "model.layers.0.mlp.gate_proj.weight": torch.zeros((16, 8), dtype=torch.uint8),
                    "model.layers.0.mlp.gate_proj.weight_scale": torch.zeros((16, 1), dtype=torch.uint8),
                },
                {"quant_method": "modelopt", "quant_algo": "NVFP4"},
                "modelopt_nvfp4",
                torch.bfloat16,
            )

        # NVFP4 with weight_scale_2 (and no weight_amax) must succeed.
        q_nv, bs_nv, amax_nv, denom_nv = pack_modelopt_nvfp4(torch.randn(16, 32))
        out_nv = _dequantize_checkpoint_tensors(
            {
                "w.weight": q_nv,
                "w.weight_scale": bs_nv.view(torch.float8_e4m3fn),
                "w.weight_scale_2": amax_nv / denom_nv,
            },
            {"quant_method": "modelopt", "quant_algo": "NVFP4"},
            "modelopt_nvfp4",
            torch.bfloat16,
        )
        self.assertEqual(out_nv["w.weight"].dtype, torch.bfloat16)
        self.assertEqual(out_nv["w.weight"].shape, (16, 32))

    def test_load_model_guardrails_config_validation_and_proposer_dtype_probe(self):
        with self.assertRaisesRegex(ValueError, "int8"):
            EngineConfig(compression=CompressionConfig(kv_cache_quantization="fp8"))
        with self.assertRaisesRegex(ValueError, "compression supports"):
            EngineConfig(compression=CompressionConfig(weight_quantization="int2"))

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_qwen3_checkpoint(
                Path(tmp) / "qwen3_guard",
                torch_dtype="float32",
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                seed=11,
            )
            mcfg = ModelConfig.from_directory(ckpt)
            for bad_kwargs in (
                {"mlp": "packed"},
                {"parallelism": "tensor"},
                {"qkv_projection": "tensor_parallel"},
            ):
                with self.assertRaisesRegex(ValueError, "separate"):
                    load_model(
                        ckpt, mcfg, torch.device("cpu"),
                        EngineConfig(model_id=str(ckpt), device="cpu", compression=CompressionConfig(weight_quantization="int8"), **bad_kwargs),
                    )
            inkling_cfg = ModelConfig(
                model_type="inkling2_loop_text",
                vocab_size=64,
                unpadded_vocab_size=64,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                n_routed_experts=2,
                num_experts_per_tok=1,
                moe_intermediate_size=16,
            )
            with self.assertRaisesRegex(ValueError, "Inkling-2-Loop"):
                load_model(
                    ckpt, inkling_cfg, torch.device("cpu"),
                    EngineConfig(model_id=str(ckpt), device="cpu", compression=CompressionConfig(weight_quantization="int8")),
                )

            # _probe_model_dtype must inspect quantized embeddings rather than falling back to float32.
            model_bf16 = Qwen3ForCausalLM.from_pretrained(ckpt, torch_dtype=torch.bfloat16)
            quantize_model(model_bf16, mode="int4")
            for p in model_bf16.parameters():
                p.data = p.data.float()
            self.assertEqual(InferenceEngine._probe_model_dtype(model_bf16, torch.device("cpu")), torch.bfloat16)

    def test_nf4_int4_accuracy_dtype_native_outputs_and_paged_int8_single_dequant(self):
        torch.manual_seed(0)
        raw_w = torch.randn(64, 130, dtype=torch.float32)
        packed, scales, in_f, gs = quantize_int4(raw_w, group_size=128)
        self.assertEqual((in_f, gs), (130, 2))
        rec = dequantize_int4(packed, scales, in_f, gs, torch.float32)
        self.assertGreater(torch.nn.functional.cosine_similarity(raw_w.flatten(), rec.flatten(), dim=0).item(), 0.98)

        rows_default = Int4WeightRows(torch.randn(32, 128, dtype=torch.bfloat16))
        self.assertEqual(rows_default.group_size, 64)
        self.assertEqual(rows_default.values.dtype, torch.uint8)
        self.assertEqual(rows_default.scales.dtype, torch.bfloat16)

        devices = [torch.device("cpu")]
        if mps_available():
            devices.append(torch.device("mps"))
        for dev in devices:
            dtypes = (torch.float32, torch.bfloat16, torch.float16)
            for dt in dtypes:
                lin = torch.nn.Linear(128, 64, bias=True, device=dev, dtype=dt)
                emb = torch.nn.Embedding(32, 128, device=dev, dtype=dt)
                x = torch.randn(2, 5, 128, device=dev, dtype=dt)
                ids = torch.tensor([[1, 3, 7]], device=dev)
                for mode, l_cls, e_cls in (
                    ("int8", Int8Linear, Int8Embedding),
                    ("int4", Int4Linear, Int4Embedding),
                    ("fp8", FP8Linear, FP8Embedding),
                ):
                    lin_c = torch.nn.Linear(128, 64, bias=True, device=dev, dtype=dt)
                    lin_c.load_state_dict(lin.state_dict())
                    emb_c = torch.nn.Embedding(32, 128, device=dev, dtype=dt)
                    emb_c.load_state_dict(emb.state_dict())
                    seq = torch.nn.Sequential(emb_c, lin_c)
                    quantize_model(seq, mode=mode)
                    self.assertIsInstance(seq[0], e_cls)
                    self.assertIsInstance(seq[1], l_cls)
                    out_l = seq[1](x)
                    out_e = seq[0](ids)
                    self.assertEqual(out_l.dtype, dt)
                    self.assertEqual(out_e.dtype, dt)
                    self.assertTrue(out_l.isfinite().all().item(), msg=f"{dev}/{dt}/{mode}")
                    self.assertTrue(out_e.isfinite().all().item(), msg=f"{dev}/{dt}/{mode}")

        # KV quantize/dequantize dtype-native + PagedKVCache single-shot dequantize across multiple pages
        k_bf16 = torch.randn(1, 2, 10, 16, dtype=torch.bfloat16)
        kq, ks = kv_quantize(k_bf16)
        self.assertEqual(ks.dtype, torch.bfloat16)
        self.assertEqual(kv_dequantize(kq, ks, torch.bfloat16).dtype, torch.bfloat16)
        _, ks_f16 = kv_quantize(k_bf16.half())
        self.assertEqual(ks_f16.dtype, torch.float32)

        pool = PagePool(page_size=4, capacity=16, int8=True)
        paged = PagedKVCache(pool)
        k1 = torch.randn(1, 2, 10, 16, dtype=torch.bfloat16)
        v1 = torch.randn(1, 2, 10, 16, dtype=torch.bfloat16)
        paged.append(k1[:, :, :7], v1[:, :, :7], layer_idx=0)
        expected_k = torch.cat([k for k, _ in paged.blocks(0, torch.bfloat16)], dim=-2)
        with patch("llm_inference_workshop.engine.kv_cache.paged.dequantize", wraps=kv_dequantize) as dq_spy:
            out_k, out_v = paged.update(k1[:, :, 7:], v1[:, :, 7:], layer_idx=0)
            self.assertEqual(dq_spy.call_count, 2)
            got_keys = paged.get_keys(0, dtype=torch.bfloat16)
            self.assertEqual(dq_spy.call_count, 3)
        ref_k = torch.cat([k for k, _ in paged.blocks(0, torch.bfloat16)], dim=-2)
        ref_v = torch.cat([v for _, v in paged.blocks(0, torch.bfloat16)], dim=-2)
        self.assertTrue(torch.equal(out_k, ref_k))
        self.assertTrue(torch.equal(out_v, ref_v))
        self.assertTrue(torch.equal(got_keys, ref_k))
        self.assertEqual(expected_k.size(-2), 7)
        paged.close()

    def test_iteration2_edge_cases_uint8_scales_1d_zero_token_and_paged_empty_update(self):
        # Challenge 1: uint8-packed FP8 / MXFP8 weights missing weight_scale must raise ValueError.
        with self.assertRaisesRegex(ValueError, "missing FP8 weight scale"):
            _dequantize_checkpoint_tensors(
                {"model.layers.0.mlp.gate_proj.weight": float_to_e4m3fn_u8(torch.ones(16, 16))},
                {"quant_method": "fp8"},
                "fp8",
                torch.bfloat16,
            )
        mxfp8_q, _ = pack_modelopt_mxfp8(torch.randn(16, 32))
        with self.assertRaisesRegex(ValueError, "missing MXFP8 weight scale"):
            _dequantize_checkpoint_tensors(
                {"model.layers.0.mlp.gate_proj.weight": mxfp8_q},
                {"quant_method": "modelopt", "quant_algo": "MXFP8"},
                "modelopt_mxfp8",
                torch.bfloat16,
            )

        # Challenge 2: 1-D (K,) and 0-token (0, K) inputs preserve expected shape & dtype across modes.
        devices = [torch.device("cpu")]
        if mps_available():
            devices.append(torch.device("mps"))
        for dev in devices:
            for dt in (torch.float32, torch.bfloat16, torch.float16):
                base_lin = torch.nn.Linear(128, 64, bias=True, device=dev, dtype=dt)
                x_1d = torch.randn(128, device=dev, dtype=dt)
                x_0 = torch.empty((0, 128), device=dev, dtype=dt)
                for rows_cls, lin_cls in (
                    (WeightRows, Int8Linear),
                    (Int4WeightRows, Int4Linear),
                    (FP8WeightRows, FP8Linear),
                ):
                    q_lin = lin_cls(base_lin, rows_cls(base_lin.weight))
                    y_1d = q_lin(x_1d)
                    y_0 = q_lin(x_0)
                    self.assertEqual(y_1d.shape, (64,), msg=f"{dev}/{dt}/{lin_cls.__name__}")
                    self.assertEqual(y_1d.dtype, dt, msg=f"{dev}/{dt}/{lin_cls.__name__}")
                    self.assertTrue(y_1d.isfinite().all().item(), msg=f"{dev}/{dt}/{lin_cls.__name__}")
                    self.assertEqual(y_0.shape, (0, 64), msg=f"{dev}/{dt}/{lin_cls.__name__}")
                    self.assertEqual(y_0.dtype, dt, msg=f"{dev}/{dt}/{lin_cls.__name__}")

            # Reviewer Finding 3: mixed-dtype bias on Int4Linear keeps hidden.dtype instead of promoting.
            bf16_lin = torch.nn.Linear(128, 64, bias=True, device=dev, dtype=torch.bfloat16)
            int4_lin = Int4Linear(bf16_lin, Int4WeightRows(bf16_lin.weight))
            int4_lin.bias = int4_lin.bias.float()
            y_mixed = int4_lin(torch.randn(2, 128, device=dev, dtype=torch.bfloat16))
            self.assertEqual(y_mixed.dtype, torch.bfloat16)

        # Challenge 3: QuantizedKVCache and PagedKVCache(int8=True/False).update(seq_len=0) handle empty and populated caches cleanly.
        for cache in (
            QuantizedKVCache(),
            PagedKVCache(PagePool(page_size=4, capacity=16, int8=True)),
            PagedKVCache(PagePool(page_size=4, capacity=16, int8=False)),
        ):
            empty_k = torch.empty((1, 2, 0, 16), dtype=torch.bfloat16)
            empty_v = torch.empty((1, 2, 0, 16), dtype=torch.bfloat16)
            out_k, out_v = cache.update(empty_k, empty_v, layer_idx=0)
            self.assertEqual(out_k.shape, (1, 2, 0, 16))
            self.assertEqual(out_v.shape, (1, 2, 0, 16))
            self.assertEqual(out_k.dtype, torch.bfloat16)
            self.assertEqual(cache.get_seq_length(0), 0)

            k_pop = torch.randn((1, 2, 3, 16), dtype=torch.bfloat16)
            v_pop = torch.randn((1, 2, 3, 16), dtype=torch.bfloat16)
            cache.update(k_pop, v_pop, layer_idx=0)
            out_k2, out_v2 = cache.update(empty_k, empty_v, layer_idx=0)
            self.assertEqual(out_k2.shape, (1, 2, 3, 16))
            self.assertEqual(out_v2.shape, (1, 2, 3, 16))
            cache.close()

        # Reviewer Finding 2: reject bool group_size and AWQ mismatched scales columns with ValueError.
        for method in ("awq", "gptq"):
            with self.assertRaisesRegex(ValueError, "unsupported"):
                validate_quantization_config({"quant_method": method, "bits": 4, "group_size": True})
        with self.assertRaisesRegex(ValueError, "scales columns"):
            dequantize_awq_w4(
                torch.zeros((16, 2), dtype=torch.int32),
                torch.zeros((1, 2), dtype=torch.int32),
                torch.ones((1, 8), dtype=torch.float32),
                group_size=16,
            )

    def test_projection_scoped_kv_aux_scales_and_non_kv_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ct_cfg = {
                "quant_method": "compressed-tensors",
                "kv_cache_scheme": None,
                "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float"}}},
            }
            _, q_dir = PreQuantizedCheckpointLoaderTest()._build_quantized_qwen3_variant(
                Path(tmp) / "ct_kv_aux", ct_cfg, "compressed_tensors_fp8"
            )
            from safetensors.torch import load_file

            raw = load_file(str(q_dir / "model.safetensors"))
            for key in list(raw):
                if key.endswith(".weight") and (".self_attn." in key or ".mlp." in key):
                    prefix = key[: -len(".weight")]
                    raw[f"{prefix}.input_scale_inv"] = torch.tensor(1.0)
                    if key.endswith(("k_proj.weight", "v_proj.weight")):
                        raw[f"{prefix}.k_scale"] = torch.tensor(1.0)
                        raw[f"{prefix}.v_scale"] = torch.tensor(1.0)
                        raw[f"{prefix}.kv_scale"] = torch.tensor(1.0)
            save_file(raw, str(q_dir / "model.safetensors"))

            loaded_sep = Qwen3ForCausalLM.from_pretrained(q_dir, qkv_projection=QKVProjection.SEPARATE)
            loaded_packed = Qwen3ForCausalLM.from_pretrained(q_dir, qkv_projection=QKVProjection.PACKED)
            self.assertIsNotNone(loaded_sep)
            self.assertIsNotNone(loaded_packed)

            # qkv_proj-scoped KV aux scales must also be consumed when qkv_proj.weight exists.
            qkv_dense = _dequantize_checkpoint_tensors(
                {
                    "model.layers.0.self_attn.qkv_proj.weight": torch.ones((16, 16), dtype=torch.float32),
                    "model.layers.0.self_attn.qkv_proj.k_scale": torch.tensor(1.0),
                    "model.layers.0.self_attn.qkv_proj.v_scale": torch.tensor(1.0),
                    "model.layers.0.self_attn.qkv_proj.kv_scale": torch.tensor(1.0),
                },
                ct_cfg,
                "fp8",
                torch.float32,
            )
            self.assertEqual(set(qkv_dense), {"model.layers.0.self_attn.qkv_proj.weight"})

            # Truly orphan or non-KV projection scale keys must still fail explicitly.
            for bad_key in (
                "model.layers.0.nonexistent_proj.k_scale",
                "model.layers.0.mlp.gate_proj.k_scale",
            ):
                bad_raw = load_file(str(q_dir / "model.safetensors"))
                bad_raw[bad_key] = torch.tensor(1.0)
                bad_dir = Path(tmp) / bad_key.replace(".", "_")
                bad_dir.mkdir(parents=True, exist_ok=True)
                (bad_dir / "config.json").write_text((q_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
                save_file(bad_raw, str(bad_dir / "model.safetensors"))
                with self.assertRaisesRegex(ValueError, "unexpected checkpoint weight"):
                    Qwen3ForCausalLM.from_pretrained(bad_dir)


if __name__ == "__main__":
    unittest.main()
