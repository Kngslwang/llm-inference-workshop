"""Tests for InferenceService, GpuMemory, WebServer HTTP API, app.js, CLI, and bench scripts."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
from urllib.request import ProxyHandler, Request, build_opener

import torch

from tests import REPO_ROOT, create_tiny_qwen3_checkpoint, mlx_available, mps_available
from llm_inference_workshop.config import EngineConfig
from llm_inference_workshop.engine.attention import AttentionBackend
from llm_inference_workshop.web.__main__ import WebServer
from llm_inference_workshop.web.inference import GpuMemory, InferenceService


def _default_selections(service: InferenceService) -> dict:
    return dict(service.describe()["defaults"])


def _run_service_job(service: InferenceService, job: dict) -> list[dict]:
    events = []
    options = service.validate(job)
    service.dispatch(job, options, events.append)
    return events


class WebServiceAndAppJSTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.checkpoint = create_tiny_qwen3_checkpoint(Path(cls._tmp.name) / "qwen3_web", torch_dtype="float32", seed=7)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_app_js_mac_and_sdpa_support(self):
        app_js = (REPO_ROOT / "llm_inference_workshop/web/static/app.js").read_text(encoding="utf-8")
        self.assertIn("sdpa:", app_js)
        self.assertIn("sdpa-attention", app_js)
        self.assertIn("device_type", app_js)
        self.assertIn("mlx", app_js)

    def test_service_describe_and_generate_cpu(self):
        engine = EngineConfig(model_id=str(self.checkpoint), device="cpu", attention=AttentionBackend.SDPA)
        service = InferenceService(engine, torch.device("cpu"), default_max_new_tokens=8)
        try:
            info = service.describe()
            self.assertEqual(info["device_type"], "cpu")
            self.assertEqual(info["device"], "CPU")
            self.assertEqual(info["cuda_devices"], 0)
            self.assertEqual(info["mps_available"], mps_available())
            self.assertEqual(info["mlx_available"], mlx_available())
            self.assertIn("sdpa", info["options"]["attention"])

            job = {
                "prompts": ["tok3 tok4 tok5"],
                "max_new_tokens": 5,
                "selections": _default_selections(service),
            }
            events = _run_service_job(service, job)
            done = [ev for ev in events if ev["type"] == "done"]
            self.assertEqual(len(done), 1)
            self.assertEqual(done[0]["metrics"]["input_tokens"], 3)
            self.assertGreaterEqual(done[0]["metrics"]["output_tokens"], 1)

            tok_job = {
                "prompt_token_ids": [[3, 4, 5]],
                "max_new_tokens": 5,
                "selections": _default_selections(service),
                "ignore_eos": True,
            }
            tok_events = _run_service_job(service, tok_job)
            tok_done = [ev for ev in tok_events if ev["type"] == "done"]
            self.assertEqual(tok_done[0]["metrics"]["output_tokens"], 5)
        finally:
            service.close()

    def test_http_api_config_and_infer_cpu(self):
        engine = EngineConfig(model_id=str(self.checkpoint), device="cpu", attention=AttentionBackend.SDPA)
        service = InferenceService(engine, torch.device("cpu"), default_max_new_tokens=8)
        server = WebServer(0, service)
        http_thread = Thread(target=server.serve_forever, daemon=True)
        http_thread.start()
        opener = build_opener(ProxyHandler({}))
        try:
            port = server.server_port
            with opener.open(f"http://127.0.0.1:{port}/api/config", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                cfg_data = json.load(resp)
            self.assertEqual(cfg_data["device_type"], "cpu")
            self.assertIn("sdpa", cfg_data["options"]["attention"])
            with opener.open(f"http://127.0.0.1:{port}/tutorials/attention/sdpa-attention.md", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("PyTorch SDPA Attention", resp.read().decode("utf-8"))

            payload = json.dumps(
                {
                    "prompt_token_ids": [[3, 4, 5]],
                    "max_new_tokens": 4,
                    "selections": cfg_data["defaults"],
                    "ignore_eos": True,
                }
            ).encode()
            req = Request(
                f"http://127.0.0.1:{port}/api/infer",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            response_box = {}

            def client_call():
                with opener.open(req, timeout=15) as resp:
                    lines = [json.loads(line) for line in resp.read().decode().splitlines() if line.strip()]
                    response_box["lines"] = lines

            client_thread = Thread(target=client_call, daemon=True)
            client_thread.start()
            result, job, options, emit = server.jobs.get(timeout=10)
            try:
                service.dispatch(job, options, emit)
            except Exception as exc:
                result.set_exception(exc)
            else:
                result.set_result(None)
            client_thread.join(timeout=10)
            self.assertIn("lines", response_box)
            done = [ev for ev in response_box["lines"] if ev["type"] == "done"]
            self.assertEqual(len(done), 1)
            self.assertEqual(done[0]["metrics"]["output_tokens"], 4)
        finally:
            server.shutdown()
            server.server_close()
            http_thread.join(timeout=5)
            service.close()

    @unittest.skipUnless(mps_available(), "MPS is not available in this environment")
    def test_service_and_gpu_memory_mps(self):
        dev = torch.device("mps")
        with GpuMemory([dev]) as mem:
            x = torch.ones((256, 256), device=dev)
            _ = (x @ x).sum().item()
        self.assertGreaterEqual(mem.peak, 0)
        self.assertGreaterEqual(mem.mean, 0)

        cpu_service = InferenceService(EngineConfig(model_id=str(self.checkpoint), device="cpu"), torch.device("cpu"))
        mps_service = InferenceService(
            EngineConfig(model_id=str(self.checkpoint), device="mps", attention=AttentionBackend.SDPA),
            dev,
        )
        try:
            info = mps_service.describe()
            self.assertEqual(info["device_type"], "mps")
            self.assertTrue(info["mps_available"])
            self.assertIn("MPS", info["device"])
            self.assertNotEqual(info["device"], "CPU")

            cpu_job = {
                "prompt_token_ids": [[3, 4, 5]],
                "max_new_tokens": 5,
                "selections": _default_selections(cpu_service),
                "ignore_eos": True,
            }
            mps_job = {
                "prompt_token_ids": [[3, 4, 5]],
                "max_new_tokens": 5,
                "selections": _default_selections(mps_service),
                "ignore_eos": True,
            }
            cpu_done = [ev for ev in _run_service_job(cpu_service, cpu_job) if ev["type"] == "done"][0]
            mps_done = [ev for ev in _run_service_job(mps_service, mps_job) if ev["type"] == "done"][0]
            self.assertEqual(mps_done["texts"], cpu_done["texts"])
            self.assertIsNotNone(mps_done["metrics"]["peak_memory"])
            self.assertIsNotNone(mps_done["metrics"]["mean_memory"])
        finally:
            cpu_service.close()
            mps_service.close()

    @unittest.skipUnless(mlx_available(), "MLX is not available in this environment")
    def test_service_and_gpu_memory_mlx(self):
        import mlx.core as mx
        from llm_inference_workshop.engine.parallelism.runtime import MLX_DEVICE

        with GpuMemory([MLX_DEVICE]) as mem:
            arr = mx.ones((256, 256))
            mx.eval(arr @ arr)
        self.assertGreaterEqual(mem.peak, 0)
        self.assertGreaterEqual(mem.mean, 0)

        cpu_service = InferenceService(EngineConfig(model_id=str(self.checkpoint), device="cpu"), torch.device("cpu"))
        mlx_service = InferenceService(
            EngineConfig(model_id=str(self.checkpoint), device="mlx", attention=AttentionBackend.SDPA),
            MLX_DEVICE,
        )
        try:
            info = mlx_service.describe()
            self.assertEqual(info["device_type"], "mlx")
            self.assertTrue(info["mlx_available"])
            self.assertIn("MLX", info["device"])
            self.assertNotEqual(info["device"], "CPU")

            # PyTorch-only selections must be rejected on MLX
            base_sel = _default_selections(mlx_service)
            for key, bad_val in (
                ("attention", "flash"),
                ("kv_cache", "paged"),
                ("weight_quantization", "int8"),
                ("kv_cache_quantization", "int8"),
                ("rms_norm", "compiled"),
                ("residual_norm", "fused"),
                ("rope", "cached-fused"),
                ("rope", "cached-qk-fused"),
            ):
                bad_sel = {**base_sel, key: bad_val}
                with self.assertRaises(ValueError, msg=f"{key}={bad_val}"):
                    mlx_service.validate({"prompts": ["tok3"], "max_new_tokens": 4, "selections": bad_sel})

            cpu_job = {
                "prompt_token_ids": [[3, 4, 5], [6, 7, 8, 9]],
                "max_new_tokens": 5,
                "selections": _default_selections(cpu_service),
                "ignore_eos": True,
            }
            mlx_job = {
                "prompt_token_ids": [[3, 4, 5], [6, 7, 8, 9]],
                "max_new_tokens": 5,
                "selections": _default_selections(mlx_service),
                "ignore_eos": True,
            }
            cpu_done = [ev for ev in _run_service_job(cpu_service, cpu_job) if ev["type"] == "done"][0]
            mlx_done = [ev for ev in _run_service_job(mlx_service, mlx_job) if ev["type"] == "done"][0]
            self.assertEqual(mlx_done["texts"], cpu_done["texts"])
            self.assertIsNotNone(mlx_done["metrics"]["peak_memory"])
            self.assertIsNotNone(mlx_done["metrics"]["mean_memory"])
        finally:
            cpu_service.close()
            mlx_service.close()


class CLIBenchAndNanoFailureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        cls.checkpoint = create_tiny_qwen3_checkpoint(root / "qwen3_cli", torch_dtype="float32", seed=17)
        cls.xml_path = root / "test_cpu.xml"
        cls.xml_path.write_text(
            f"""<?xml version="1.0" encoding="UTF-8"?>
<llm-inference-workshop>
    <model_id>{cls.checkpoint}</model_id>
    <device>cpu</device>
    <attention>sdpa</attention>
    <qkv_projection>packed</qkv_projection>
    <max_new_tokens>4</max_new_tokens>
</llm-inference-workshop>
""",
            encoding="utf-8",
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_stdlib_previews_and_bench_preview_device_error(self):
        prev = subprocess.run(
            [sys.executable, "bench.py", "--batch-size", "4", "--input-tokens", "128", "--output-tokens", "32"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(prev.returncode, 0, msg=prev.stderr)
        self.assertIn("Benchmark preview", prev.stdout)

        bad_prev = subprocess.run(
            [sys.executable, "bench.py", "--device", "mps", "--batch-size", "4"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_prev.returncode, 0)
        self.assertIn("timed benchmark options require --config", bad_prev.stderr)

    def test_cli_and_bench_timed_runs(self):
        from llm_inference_workshop.cli import main as cli_main

        out_cpu = Path(self._tmp.name) / "cli_cpu.txt"
        rc = cli_main(["--config", str(self.xml_path), "--device", "cpu", "--prompt", "tok3 tok4 tok5", "--out", str(out_cpu)])
        self.assertEqual(rc, 0)
        cpu_text = out_cpu.read_text(encoding="utf-8")

        bench_cpu = subprocess.run(
            [
                sys.executable,
                "bench.py",
                "--config",
                str(self.xml_path),
                "--device",
                "cpu",
                "--prompt",
                "tok3 tok4 tok5",
                "--output-tokens",
                "4",
                "--warmup",
                "1",
                "--runs",
                "1",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bench_cpu.returncode, 0, msg=bench_cpu.stderr or bench_cpu.stdout)
        self.assertIn("CPU", bench_cpu.stdout)

        if mps_available():
            out_mps = Path(self._tmp.name) / "cli_mps.txt"
            rc_mps = cli_main(["--config", str(self.xml_path), "--device", "mps", "--prompt", "tok3 tok4 tok5", "--out", str(out_mps)])
            self.assertEqual(rc_mps, 0)
            self.assertEqual(out_mps.read_text(encoding="utf-8"), cpu_text)

            bench_mps = subprocess.run(
                [
                    sys.executable,
                    "bench.py",
                    "--config",
                    str(self.xml_path),
                    "--device",
                    "mps",
                    "--prompt",
                    "tok3 tok4 tok5",
                    "--output-tokens",
                    "4",
                    "--warmup",
                    "1",
                    "--runs",
                    "1",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bench_mps.returncode, 0, msg=bench_mps.stderr or bench_mps.stdout)
            self.assertIn("MPS", bench_mps.stdout)

        if mlx_available():
            out_mlx = Path(self._tmp.name) / "cli_mlx.txt"
            rc_mlx = cli_main(["--config", str(self.xml_path), "--device", "mlx", "--prompt", "tok3 tok4 tok5", "--out", str(out_mlx)])
            self.assertEqual(rc_mlx, 0)
            self.assertEqual(out_mlx.read_text(encoding="utf-8"), cpu_text)

            bench_mlx = subprocess.run(
                [
                    sys.executable,
                    "bench.py",
                    "--config",
                    str(self.xml_path),
                    "--device",
                    "mlx",
                    "--prompt",
                    "tok3 tok4 tok5",
                    "--output-tokens",
                    "4",
                    "--warmup",
                    "1",
                    "--runs",
                    "1",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bench_mlx.returncode, 0, msg=bench_mlx.stderr or bench_mlx.stdout)
            self.assertIn("MLX", bench_mlx.stdout)

    def test_bench_nano_modules_fails_cleanly_without_cuda(self):
        if torch.cuda.is_available():
            self.skipTest("CUDA is available")
        for extra in (["--on-workshop"], []):
            proc = subprocess.run(
                [sys.executable, "bench_nano_modules.py", "--model", str(self.checkpoint), *extra],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            combined = proc.stdout + proc.stderr
            self.assertIn("CUDA", combined)
            self.assertNotIn("Traceback (most recent call last)", combined)

    def test_inference_service_eos_step_telemetry(self):
        from tests import create_tiny_decoder_checkpoint
        from safetensors.torch import save_file
        from llm_inference_workshop.models.config import ModelConfig
        from llm_inference_workshop.models.qwen3 import Qwen3ForCausalLM

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = create_tiny_decoder_checkpoint(
                Path(tmp) / "eos_tele", torch_dtype="float32", tie_word_embeddings=False, seed=7,
            )
            model = Qwen3ForCausalLM(ModelConfig.from_directory(ckpt))
            eos_id = model.config.eos_token_id
            with torch.no_grad():
                for p in model.parameters():
                    p.zero_()
                model.model.norm.weight.fill_(1.0)
                for layer in model.model.layers:
                    layer.input_layernorm.weight.fill_(1.0)
                    layer.post_attention_layernorm.weight.fill_(1.0)
                    layer.self_attn.q_norm.weight.fill_(1.0)
                    layer.self_attn.k_norm.weight.fill_(1.0)
                # Token 5 -> predicts token 6 (non-EOS on prefill); token 6 -> predicts eos_id (EOS on decode step 1)
                model.model.embed_tokens.weight[5, 0] = 1.0
                model.model.embed_tokens.weight[6, 1] = 1.0
                model.lm_head.weight[6, 0] = 10.0
                model.lm_head.weight[eos_id, 1] = 10.0
            save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(ckpt / "model.safetensors"))

            svc = InferenceService(
                EngineConfig(model_id=str(ckpt), device="cpu", attention=AttentionBackend.SDPA),
                torch.device("cpu"),
            )
            try:
                base_sel = _default_selections(svc)
                job_eos = {
                    "prompt_token_ids": [[5]],
                    "max_new_tokens": 5,
                    "selections": base_sel,
                    "ignore_eos": False,
                }
                done_eos = [ev for ev in _run_service_job(svc, job_eos) if ev["type"] == "done"][0]
                m_eos = done_eos["metrics"]
                self.assertEqual(m_eos["output_tokens"], 1)
                self.assertEqual(m_eos["decode_steps"], 1)
                self.assertEqual(m_eos["decode_emitted_tokens"], 1)
                self.assertAlmostEqual(m_eos["tokens_per_step"], 1.0)

                job_no_eos = {
                    "prompt_token_ids": [[5]],
                    "max_new_tokens": 5,
                    "selections": base_sel,
                    "ignore_eos": True,
                }
                done_no_eos = [ev for ev in _run_service_job(svc, job_no_eos) if ev["type"] == "done"][0]
                m_no = done_no_eos["metrics"]
                self.assertEqual(m_no["output_tokens"], 5)
                self.assertEqual(m_no["decode_steps"], 4)
                self.assertEqual(m_no["decode_emitted_tokens"], 4)
                self.assertAlmostEqual(m_no["tokens_per_step"], 1.0)
            finally:
                svc.close()


if __name__ == "__main__":
    unittest.main()
