"""Loopback streaming adapter for benchmarking Nano-vLLM's native engine."""

import argparse
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from unittest.mock import patch


# Nano-vLLM requires positive temperature. Keep its native sampler.
NEAR_GREEDY_TEMPERATURE = 1e-5


def fixed_nano_cache(tokens):
    """Set the startup budget so the pinned Nano-vLLM allocates exactly this many slots.

    The budget calculation adapts ModelRunner.allocate_kv_cache from Nano-vLLM
    (Xingkai Yu, MIT). See NOTICE.md for the pinned source and notice.
    """
    import torch
    from nanovllm.engine.model_runner import ModelRunner

    allocate = ModelRunner.allocate_kv_cache

    def allocate_fixed(runner):
        config = runner.config
        model = config.hf_config
        blocks, remainder = divmod(tokens, runner.block_size)
        if not blocks or remainder or runner.world_size != 1:
            raise ValueError("Nano-vLLM needs a positive whole-page KV budget on one GPU")
        width = getattr(model, "head_dim", model.hidden_size // model.num_attention_heads)
        page_bytes = (2 * model.num_hidden_layers * runner.block_size
                      * model.num_key_value_heads * width * model.dtype.itemsize)
        free, total = torch.cuda.mem_get_info()
        stats = torch.cuda.memory_stats()
        overhead = total - free + stats["allocated_bytes.all.peak"] - stats["allocated_bytes.all.current"]
        fraction = (overhead + (blocks + 0.5) * page_bytes) / total
        with patch.object(config, "gpu_memory_utilization", fraction):
            allocate(runner)
        if config.num_kvcache_blocks != blocks:
            raise RuntimeError(f"Nano-vLLM allocated {config.num_kvcache_blocks} KV blocks, expected {blocks}")

    return patch.object(ModelRunner, "allocate_kv_cache", allocate_fixed)


class NanoHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        config = self.server.engine.model_runner.config
        body = json.dumps({
            "data": [{"id": self.server.model_name}],
            "kv_tokens": config.num_kvcache_blocks * config.kvcache_block_size,
            "context_tokens": config.max_model_len,
            "batch_slots": config.max_num_seqs,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/v1/completions":
            self.send_error(404)
            return
        engine = self.server.engine
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompts = payload["prompt"]
            if isinstance(prompts, list) and prompts and type(prompts[0]) is int:
                prompts = [prompts]
            limit = payload["max_tokens"]
            config = engine.model_runner.config
            vocab_size = config.hf_config.vocab_size
            if (
                payload.get("model") != self.server.model_name
                or payload.get("stream") is not True
                or payload.get("temperature") != 0
                or payload.get("ignore_eos") is not True
                or type(limit) is not int or limit < 1
                or not isinstance(prompts, list) or not prompts
                or any(
                    not isinstance(row, list) or not row
                    or len(row) + limit > config.max_model_len
                    or any(type(token) is not int or not 0 <= token < vocab_size for token in row)
                    for row in prompts
                )
            ):
                raise ValueError("expected streaming, fixed-length token-ID completions within the model limits")
        except (KeyError, TypeError, ValueError) as error:
            self.send_error(400, str(error))
            return
        if not engine.is_finished():
            self.send_error(503, "Nano-vLLM engine is busy or needs a restart")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        connected = True

        def emit(event):
            nonlocal connected
            if connected:
                try:
                    data = event if isinstance(event, str) else json.dumps(event)
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                except ConnectionError:
                    # Finish draining the batch so the next client can reuse the engine.
                    connected = False

        try:
            params = self.server.sampling_params(
                temperature=NEAR_GREEDY_TEMPERATURE, max_tokens=limit, ignore_eos=True,
            )
            sequences = []
            for prompt in prompts:
                engine.add_request(prompt, params)
                # add_request returns None. Observe the sequence updated by native step().
                sequences.append(engine.scheduler.waiting[-1])
            counts = [0] * len(sequences)
            texts = [""] * len(sequences)
            while not engine.is_finished():
                engine.step()
                choices = []
                for index, sequence in enumerate(sequences):
                    count = sequence.num_completion_tokens
                    if count == counts[index]:
                        continue
                    counts[index] = count
                    text = engine.tokenizer.decode(
                        sequence.completion_token_ids, skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    if not sequence.is_finished:
                        text = text.rstrip("\ufffd")
                    delta = text[len(texts[index]):]
                    texts[index] = text
                    if delta or sequence.is_finished:
                        choices.append({"index": index, "text": delta,
                                        "finish_reason": "length" if sequence.is_finished else None})
                if choices:
                    emit({"choices": choices})
            emit({"choices": [], "usage": {"prompt_tokens": sum(map(len, prompts)),
                                           "completion_tokens": sum(counts)}})
        except Exception as error:
            emit({"error": str(error)})
        emit("[DONE]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3 checkpoint or Hugging Face model ID")
    parser.add_argument("--served-model-name", help="Model identifier exposed to the benchmark client")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--kv-cache-tokens", type=int)
    parser.add_argument("--greedy", action="store_true", help="Use exact argmax sampling")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from nanovllm import LLM, SamplingParams

    local = Path(args.model).expanduser()
    if not local.is_dir():
        local = Path(snapshot_download(args.model, allow_patterns=[
            "config.json", "model*.safetensors", "tokenizer*", "vocab.json",
            "merges.txt", "added_tokens.json", "special_tokens_map.json",
        ]))
    limits = {key: getattr(args, key) for key in (
        "max_model_len", "max_num_seqs", "max_num_batched_tokens",
    ) if getattr(args, key) is not None}
    allocator = fixed_nano_cache(args.kv_cache_tokens) if args.kv_cache_tokens is not None else nullcontext()
    with allocator:
        engine = LLM(str(local), **limits)
    if args.greedy:
        # The stock SamplingParams requires a positive temperature. The matched
        # benchmark uses the same greedy argmax rule as the other engines.
        engine.model_runner.sampler = lambda logits, temperatures: logits.argmax(-1)
    with HTTPServer(("127.0.0.1", args.port), NanoHandler) as server:
        server.engine = engine
        server.sampling_params = SamplingParams
        server.model_name = args.served_model_name or args.model
        server.serve_forever()


if __name__ == "__main__":
    main()
