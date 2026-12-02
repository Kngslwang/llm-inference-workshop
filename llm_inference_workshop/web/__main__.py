"""Serve the LLM Inference Workshop inference interface on loopback."""

import argparse
from concurrent.futures import Future
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
from pathlib import Path
from queue import Empty, Queue
import signal
from threading import Event, Lock, Thread
from urllib.parse import urlsplit
from xml.etree.ElementTree import ParseError

from ..cli import read_config
from ..config import ENGINE_CHOICES, EngineConfig, LAYER_CHOICES


ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}
MAX_BODY_BYTES = 256 * 1024


class WebServer(ThreadingHTTPServer):
    def __init__(self, port, service):
        super().__init__(("127.0.0.1", port), Handler)
        self.service = service
        self.run_lock = Lock()
        self.job_lock = Lock()
        self.jobs = Queue()
        self.stopped = Event()

    def dispatch(self, job, options, emit):
        result = Future()
        with self.job_lock:
            if self.stopped.is_set():
                raise RuntimeError("The inference server is shutting down.")
            self.jobs.put((result, job, options, emit))
        result.result()

    def run(self):
        """Keep model loading and collectives on one thread across HTTP requests."""
        previous_handler = signal.signal(signal.SIGINT, lambda *_: self.stopped.set())
        http_thread = Thread(target=self.serve_forever, daemon=True)
        http_thread.start()
        try:
            while True:
                with self.job_lock:
                    if self.stopped.is_set() and self.jobs.empty():
                        break
                try:
                    result, job, options, emit = self.jobs.get(timeout=0.15)
                except Empty:
                    continue
                try:
                    self.service.dispatch(job, options, emit)
                except Exception as error:
                    result.set_exception(error)
                else:
                    result.set_result(None)
        finally:
            self.stopped.set()
            self.shutdown()
            http_thread.join()
            signal.signal(signal.SIGINT, previous_handler)


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, body):
        self.send_bytes(status, "application/json", json.dumps(body).encode())

    def local_host(self):
        host = self.headers.get("Host", "")
        if host.partition(":")[0] not in {"127.0.0.1", "localhost"}:
            self.send_json(403, {"error": "Use the loopback address printed by LLM Inference Workshop."})
            return False
        return True

    def do_GET(self):
        if not self.local_host():
            return
        path = urlsplit(self.path).path
        if path == "/api/config":
            self.send_json(200, self.server.service.describe())
        elif path in ASSETS:
            name, content_type = ASSETS[path]
            data = files("llm_inference_workshop.web").joinpath("static").joinpath(name).read_bytes()
            self.send_bytes(200, content_type, data)
        else:
            self.send_json(404, {"error": "Not found."})

    def do_POST(self):
        if not self.local_host():
            return
        if urlsplit(self.path).path != "/api/infer":
            self.send_json(404, {"error": "Not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(415, {"error": "Expected application/json."})
            return
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers["Host"]:
            self.send_json(403, {"error": "Inference requests must come from this page."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY_BYTES:
                raise ValueError("Request body is empty or too large.")
            job = json.loads(self.rfile.read(length))
            options = self.server.service.validate(job)
        except (ValueError, UnicodeError) as error:
            self.send_json(400, {"error": str(error)})
            return
        if not self.server.run_lock.acquire(blocking=False):
            self.send_json(409, {"error": "Another inference run is in progress."})
            return
        try:
            self.stream(job, options)
        finally:
            self.server.run_lock.release()

    def stream(self, job, options):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        connected = True

        def emit(event):
            nonlocal connected
            if connected:
                try:
                    self.wfile.write((json.dumps(event) + "\n").encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    connected = False

        try:
            self.server.dispatch(job, options, emit)
        except Exception as error:
            emit({"type": "error", "message": str(error) or type(error).__name__})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        help="XML file for the initial selections (defaults to optimized settings when available)")
    parser.add_argument("--model", help="Override the model ID or local checkpoint path")
    parser.add_argument("--device", help="Override the inference device")
    parser.add_argument("--rope", choices=LAYER_CHOICES["rope"], help="Set the initial RoPE selection")
    parser.add_argument("--graph-scope", choices=ENGINE_CHOICES["graph_scope"], help="Set the initial CUDA graph scope")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        if not 0 <= args.port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        request = read_config(args.config) if args.config else None
        engine = request.engine if request else EngineConfig()
        engine = replace(engine, model_id=args.model or engine.model_id, device=args.device or engine.device)
        from ..engine.parallelism.runtime import inference_device, is_primary
        from .inference import InferenceService

        with inference_device(engine.device) as device:
            service = InferenceService(
                engine, device, default_max_new_tokens=request.max_new_tokens if request else 64,
                optimized_defaults=request is None,
            )
            try:
                service.engine = replace(
                    service.engine,
                    rope=args.rope or service.engine.rope,
                    graph_scope=args.graph_scope or service.engine.graph_scope,
                )
                if not is_primary():
                    service.work()
                    return
                try:
                    server = WebServer(args.port, service)
                except OSError:
                    service.stop_workers()
                    raise
                with server:
                    print(f"LLM Inference Workshop UI: http://127.0.0.1:{server.server_port}", flush=True)
                    try:
                        server.run()
                    finally:
                        service.stop_workers()
            finally:
                service.close()
    except ImportError as error:
        parser.exit(1, f"llm-inference-workshop-web: install inference dependencies with pip install '.[inference]' ({error})\n")
    except (RuntimeError, ValueError, OSError, ParseError) as error:
        parser.exit(1, f"llm-inference-workshop-web: {error}\n")


if __name__ == "__main__":
    main()
