"use strict";

const byId = (id) => document.getElementById(id);
const engineFields = {
  scheduler: ["Scheduler", {static: "Static batching", continuous: "Continuous batching", "cache-aware": "Cache-aware batching"}],
  kv_cache: ["KV allocation", {contiguous: "Contiguous", paged: "Paged"}],
  prefix: ["Prefix reuse", {none: "No reuse", apc: "Hash-based APC", radix: "Radix tree"}],
  attention: ["Attention backend", {standard: "Standard", flash: "CUDA FlashAttention", "flash-graph": "FlashAttention + CUDA graphs", paged: "Blockwise paged"}],
  graph_scope: ["CUDA graph scope", {decoder: "Decoder forward", greedy: "Decoder + LM head + greedy selection"}],
  weight_quantization: ["Weight compression", {none: "Original precision", int8: "INT8 weights"}],
  kv_cache_quantization: ["KV compression", {none: "Original precision", int8: "INT8 KV cache"}],
  parallelism: ["Parallelism", {"single-gpu": "Single device", tensor: "Tensor parallel", pipeline: "Pipeline placement", expert: "Expert parallel", context: "Context parallel"}],
};
const fields = {
  ...engineFields,
  input_layout: ["Input layout", {dense: "Dense tokens", packed: "Packed tokens"}],
  embedding: ["Token embedding", {dense: "Dense embedding", vocab_parallel: "Vocabulary parallel"}],
  qkv_projection: ["QKV projection", {separate: "Separate Q, K, V", packed: "Packed QKV", tensor_parallel: "Tensor parallel"}],
  rope: ["RoPE", {standard: "Compute on demand", cached: "Cached sin/cos", "cached-fused": "Cached + compiled rotation", "cached-qk-fused": "Cached + fused Q/K RMSNorm and RoPE"}],
  output_projection: ["Output projection", {dense: "Dense linear", row_parallel: "Row parallel"}],
  rms_norm: ["RMSNorm", {eager: "Eager", compiled: "Compiled"}],
  residual_norm: ["Residual norm", {separate: "Separate add + norm", fused: "Fused add + norm"}],
  mlp: ["SwiGLU MLP", {separate: "Separate gate + up", packed: "Packed gate + up", tensor_parallel: "Tensor parallel"}],
  lm_head: ["LM head", {dense: "Dense logits", vocab_parallel: "Vocabulary parallel"}],
};
const metrics = [
  ["throughput", "Output throughput", "tok/s", "Generated output tokens per second during server generation, including prefill."],
  ["e2e_ms", "End-to-end latency", "ms", "Browser time from sending the request to receiving the final output and metrics."],
  ["ttft_ms", "TTFT", "ms", "Server time to the first token, averaged across prompts when batched."],
  ["tpot_ms", "TPOT", "ms", "Mean time per output token after the first, averaged across prompts when batched."],
  ["ttof_ms", "TTOF", "ms", "Browser time from Run to the first visible output, including loading and network time."],
  ["ttst_ms", "TTST", "ms", "Server time to the second token, averaged across prompts when batched."],
  ["itl_p99_ms", "P99 ITL", "ms", "99th percentile of token-to-token gaps within this run."],
  ["output_tokens", "Output tokens", "tokens", "Number of generated output tokens, excluding the stop token."],
  ["latency_ms", "Server latency", "ms", "Server generation time, excluding checkpoint loading and tokenization."],
  ["total_throughput", "Total token rate", "tok/s", "Prompt and output tokens per second during server generation."],
  ["peak_memory", "Peak memory", "MiB", "Peak PyTorch CUDA allocation during generation, summed across active devices."],
  ["mean_memory", "Mean memory", "MiB", "Time-weighted PyTorch CUDA allocation sampled every 20 ms, summed across active devices."],
];
const tailMetrics = [
  ["e2e_ms", "Browser run latency"], ["latency_ms", "Server request latency"], ["ttft_ms", "TTFT"],
  ["tpot_ms", "TPOT"], ["itl_ms", "Inter-token latency (ITL)"], ["ttst_ms", "TTST"],
  ["ttof_ms", "TTOF"],
];
const selects = {};
const metricValues = {};
const history = [];
const decimal = new Intl.NumberFormat(undefined, {maximumFractionDigits: 2});
let server;
let currentText = "";
let promptId = 1;
let beforeTensor;
const tensorLayers = {
  embedding: "vocab_parallel", qkv_projection: "tensor_parallel", output_projection: "row_parallel",
  mlp: "tensor_parallel", lm_head: "vocab_parallel",
};

function node(name, attrs, text) {
  const element = document.createElement(name);
  for (const [key, value] of Object.entries(attrs || {})) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function status(message, state = "") {
  byId("runStatus").textContent = message;
  byId("runStatus").dataset.state = state;
}

function valueText(key, value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const amount = key.endsWith("_memory") ? value / (1024 * 1024) : value;
  return decimal.format(amount);
}

function renderMetrics(values) {
  for (const [key, , unit] of metrics) {
    const target = metricValues[key];
    const text = valueText(key, values[key]);
    target.replaceChildren(document.createTextNode(text));
    if (text !== "—") target.append(node("small", {}, unit));
  }
}

function createMetrics() {
  const heading = node("tr");
  heading.append(node("th", {scope: "col"}, "Selection"));
  for (const [key, label, unit, explanation] of metrics) {
    const card = node("div", {class: "metric", title: explanation});
    card.append(node("dt", {}, label));
    const value = node("dd", {});
    metricValues[key] = value;
    card.append(value);
    byId("metrics").append(card);
    heading.append(node("th", {scope: "col", title: explanation}, label + " (" + unit + ")"));
  }
  byId("historyHead").append(heading);
  renderMetrics({});
}

function updateHistory() {
  byId("comparison").hidden = history.length === 0;
  const rows = history.slice(0, 8).map(({selected, values, requests}) => {
    const row = node("tr");
    const changes = Object.entries(selected).filter(([key, value]) => value !== server.options[key][0]);
    const names = ([key, value]) => fields[key][0] + ": " + fields[key][1][value];
    const label = changes.length ? changes.map(names).join(" · ") : "Dense baseline";
    const batch = requests.length > 1 ? requests.length + " prompts · " : "";
    row.append(node("td", {title: Object.entries(selected).map(names).join(" · ")}, batch + label));
    for (const [key] of metrics) row.append(node("td", {}, valueText(key, values[key])));
    return row;
  });
  byId("history").replaceChildren(...rows);
  updateDistribution();
}

function updateDistribution() {
  byId("distribution").hidden = !history.length;
  if (!history.length) return;
  const latest = history[0];
  const matching = history.filter((run) => run.group === latest.group && run.reloaded === latest.reloaded &&
    run.reuse === latest.reuse);
  const count = matching.reduce((total, run) => total + run.requests.length, 0);
  const mode = latest.reloaded ? "Model reloaded" : "Model warm";
  byId("sampleCount").textContent = mode + " · " + count + (count === 1 ? " request" : " requests");
  const rows = tailMetrics.map(([key, label]) => {
    const samples = matching.flatMap((run) => {
      if (key === "e2e_ms" || key === "ttof_ms") return run.values[key] ?? [];
      return run.requests.flatMap((request) => request[key] ?? []);
    })
      .filter(Number.isFinite).sort((a, b) => a - b);
    const n = samples.length;
    const mean = n ? samples.reduce((sum, sample) => sum + sample, 0) / n : null;
    const quantile = (p) => n > 1 ? samples[Math.ceil(p * n) - 1] : null;
    const row = node("tr");
    row.append(node("th", {scope: "row"}, label + " (ms)"), node("td", {}, n));
    for (const val of [mean, quantile(.5), quantile(.9), quantile(.95), quantile(.99)]) {
      row.append(node("td", {}, valueText(key, val)));
    }
    return row;
  });
  byId("distributionRows").replaceChildren(...rows);
  const elapsed = matching.reduce((total, run) => total + run.values.e2e_ms, 0);
  const serialRate = elapsed > 0 ? decimal.format(count * 1000 / elapsed) : "—";
  byId("distributionNote").textContent = "Matched prompts, settings, prefix reuse, and model-load state. " +
    "Request rate during runs: " + serialRate + " req/s. " +
    (count < 100 ? "Request P99 is exploratory with fewer than 100 requests." : "Percentiles use nearest rank.");
}

async function workloadGroup(job) {
  const bytes = new TextEncoder().encode(JSON.stringify(job.prompts));
  let fingerprint;
  if (globalThis.crypto?.subtle) {
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    fingerprint = Array.from(hash, (value) => value.toString(16).padStart(2, "0")).join("");
  } else {
    fingerprint = bytes.reduce((hash, value) => Math.imul(hash ^ value, 16777619), 2166136261);
  }
  return JSON.stringify([fingerprint, job.max_new_tokens, job.selections]);
}

function reset() {
  beforeTensor = undefined;
  for (const key of Object.keys(tensorLayers)) selects[key].disabled = false;
  for (const [key, select] of Object.entries(selects)) {
    const configured = server.defaults[key];
    select.value = selects[key].querySelector('option[value="' + configured + '"]:not(:disabled)')
      ? configured : server.options[key][0];
  }
  syncTensor();
  syncGraphScope();
}

function unsupported(key, value) {
  if (key === "attention" && value === "flash" && server.cuda_devices === 0) return "CUDA only";
  if (key === "attention" && value === "flash-graph" && !server.flash_graph_available) return "Single CUDA device with FlashAttention 2";
  if (key === "rope" && value === "cached-qk-fused" && server.qk_norm_compatible === false) return "Requires Q/K RMSNorm";
  if (key === "parallelism" && value === "expert" && server.expert_compatible === false) return "MoE checkpoint";
  if (key === "parallelism" && value === "pipeline" && (server.ranks !== 1 || server.cuda_devices < 2)) {
    return "1 process, 2+ GPUs";
  }
  if (server.ranks < 2 && (server.parallel_values.includes(value) ||
    (key === "parallelism" && ["tensor", "expert", "context"].includes(value)))) return "2+ ranks";
  return "";
}

function syncTensor() {
  if (selects.parallelism.value === "tensor") {
    if (!beforeTensor) {
      beforeTensor = Object.fromEntries(Object.keys(tensorLayers).map((key) => [key, selects[key].value]));
    }
    for (const [key, value] of Object.entries(tensorLayers)) {
      selects[key].value = value;
      selects[key].disabled = true;
    }
  } else if (beforeTensor) {
    for (const [key, value] of Object.entries(beforeTensor)) {
      selects[key].value = value;
      selects[key].disabled = false;
    }
    beforeTensor = undefined;
  }
}

function syncGraphScope() {
  const graphEnabled = selects.attention.value === "flash-graph";
  selects.graph_scope.disabled = !graphEnabled;
  if (!graphEnabled) selects.graph_scope.value = "decoder";
}

function settingsChanged(event) {
  const key = event.target.id;
  const graphSettings = {
    kv_cache: "contiguous", prefix: "none", weight_quantization: "none",
    kv_cache_quantization: "none", parallelism: "single-gpu",
  };
  if (selects.attention.value === "flash-graph") {
    if (key === "attention") {
      for (const [field, value] of Object.entries(graphSettings)) selects[field].value = value;
    } else if (key in graphSettings && selects[key].value !== graphSettings[key]) {
      selects.attention.value = "flash";
    }
  }
  if (key === "attention" && selects.attention.value === "paged") selects.kv_cache.value = "paged";
  if (key === "kv_cache" && selects.kv_cache.value === "contiguous" && selects.attention.value === "paged") {
    selects.attention.value = "standard";
  }
  if (key === "parallelism" && selects.parallelism.value === "context") {
    selects.attention.value = "standard";
    selects.kv_cache.value = "contiguous";
    selects.kv_cache_quantization.value = "none";
  }
  syncTensor();
  syncGraphScope();
}

function updatePromptControls() {
  const entries = byId("promptList").children;
  Array.from(entries).forEach((entry, index) => {
    entry.querySelector("label").textContent = "Prompt " + (index + 1);
    const remove = entry.querySelector("button");
    if (remove) remove.setAttribute("aria-label", "Remove prompt " + (index + 1));
  });
  byId("addPrompt").disabled = entries.length >= server.max_prompts;
}

function addPrompt() {
  const id = "prompt-" + (++promptId);
  const entry = node("div", {class: "prompt-entry"});
  const header = node("div", {class: "prompt-label"});
  const remove = node("button", {type: "button", class: "text-button"}, "Remove");
  remove.addEventListener("click", () => {
    entry.remove();
    updatePromptControls();
    byId("addPrompt").focus();
  });
  header.append(node("label", {for: id}), remove);
  const input = node("textarea", {id, name: "prompt", required: "", maxlength: "12000", rows: "3"});
  entry.append(header, input);
  byId("promptList").append(entry);
  updatePromptControls();
  input.focus();
}

async function connect() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error("The inference server could not be reached.");
  server = await response.json();
  for (const [key, [label, labels]] of Object.entries(fields)) {
    const select = node("select", {name: key, id: key});
    for (const choice of server.options[key]) {
      const reason = unsupported(key, choice);
      const option = node("option", {value: choice}, labels[choice] + (reason ? " (" + reason + ")" : ""));
      option.disabled = Boolean(reason);
      select.append(option);
    }
    const wrap = node("span", {class: "select-wrap"});
    wrap.append(select);
    const control = node("label", {class: "option", for: key}, label);
    control.append(wrap);
    byId(key in engineFields ? "engineSelectors" : "selectors").append(control);
    select.addEventListener("change", settingsChanged);
    selects[key] = select;
  }
  reset();
  const model = byId("modelName");
  model.textContent = server.model.split("/").filter(Boolean).pop() || server.model;
  model.title = server.model;
  const connection = byId("connection");
  connection.dataset.state = "ready";
  connection.lastElementChild.textContent = (server.ranks > 1 ? server.ranks + " × " : "") + server.device;
  byId("limit").max = server.max_new_tokens;
  byId("limit").value = server.default_max_new_tokens;
  byId("engineHint").textContent = "Up to " + server.batch_slots +
    " prompts can be active at once. Prefix entries are retained for the current configuration.";
  byId("deviceHint").textContent = server.ranks < 2
    ? "Tensor-sharded layers require a multi-rank launch."
    : "Parallel choices use " + server.ranks + " ranks.";
  if (server.device === "CPU") byId("deviceHint").textContent += " GPU memory metrics are unavailable on CPU.";
  byId("resetButton").disabled = false;
  byId("runButton").disabled = false;
  updatePromptControls();
}

async function readStream(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let remaining = "";
  try {
    while (true) {
      const {done, value} = await reader.read();
      remaining += decoder.decode(value, {stream: !done});
      const lines = remaining.split("\n");
      remaining = lines.pop();
      for (const line of lines) {
        if (line) onEvent(JSON.parse(line));
      }
      if (done) break;
    }
    if (remaining.trim()) onEvent(JSON.parse(remaining));
  } finally {
    reader.releaseLock();
  }
}

function outputView(count) {
  const output = byId("output");
  output.replaceChildren();
  currentText = "";
  byId("copyButton").disabled = true;
  const texts = Array(count).fill("");
  const targets = texts.map((_, index) => {
    const body = node("div", {class: "output-text"});
    const entry = node("div", {class: "output-item"});
    if (count > 1) entry.append(node("h3", {}, "Prompt " + (index + 1)));
    body.append(node("span", {class: "placeholder"}, "Waiting for the first token…"));
    entry.append(body);
    output.append(entry);
    return body;
  });
  return function show(index, text, finished = false) {
    const follow = output.scrollHeight - output.scrollTop - output.clientHeight < 28;
    texts[index] = text;
    targets[index].textContent = text;
    if (finished && !text.trim()) {
      targets[index].append(node("span", {class: "placeholder"}, "The model returned no visible text."));
    }
    currentText = count > 1 && texts.some(Boolean)
      ? texts.map((item, i) => "Prompt " + (i + 1) + "\n" + item).join("\n\n")
      : texts[0];
    byId("copyButton").disabled = !currentText;
    if (follow) output.scrollTop = output.scrollHeight;
  };
}

async function run(event) {
  event.preventDefault();
  if (!server || byId("runButton").disabled) return;
  const clicked = performance.now();
  const chosen = Object.fromEntries(Object.entries(selects).map(([key, control]) => [key, control.value]));
  const prompts = Array.from(byId("promptList").querySelectorAll("textarea"), (control) => control.value);
  const job = {prompts, max_new_tokens: Number(byId("limit").value), selections: chosen};
  byId("runButton").disabled = true;
  byId("runButton").lastElementChild.textContent = "Running…";
  byId("error").hidden = true;
  byId("prefixSummary").hidden = true;
  const showOutput = outputView(prompts.length);
  renderMetrics({});
  status("Starting…", "active");
  let ttof = null;
  let finished = false;

  function showVisible(index, text, finished = false) {
    if (text.trim() && ttof === null) {
      ttof = performance.now() - clicked;
      renderMetrics({ttof_ms: ttof});
    }
    showOutput(index, text, finished);
  }

  try {
    const group = await workloadGroup(job);
    const sent = performance.now();
    const response = await fetch("/api/infer", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(job),
    });
    if (!response.ok) throw new Error((await response.json()).error);
    await readStream(response, (message) => {
      if (message.type === "status") status(message.message, "active");
      else if (message.type === "output") showVisible(message.index ?? 0, message.text);
      else if (message.type === "error") throw new Error(message.message);
      else if (message.type === "done") {
        (message.texts ?? [message.text]).forEach((text, index) => showVisible(index, text, true));
        const values = {...message.metrics, ttof_ms: ttof, e2e_ms: performance.now() - sent};
        const requests = message.requests ?? [values];
        const reused = byId("prefixSummary");
        if (chosen.prefix !== "none") {
          reused.textContent = String(values.reused_tokens ?? 0) + " prompt tokens reused";
          reused.hidden = false;
        }
        renderMetrics(values);
        history.unshift({selected: chosen, values, requests, group, reloaded: message.model_reloaded,
          reuse: JSON.stringify(requests.map((request) => request.reused_tokens ?? 0))});
        if (history.length > 200) history.pop();
        updateHistory();
        status("Complete");
        finished = true;
      }
    });
    if (!finished) throw new Error("The inference connection closed before the run finished.");
  } catch (error) {
    const target = byId("error");
    target.textContent = error.message;
    target.hidden = false;
    if (!currentText) byId("output").replaceChildren();
    status("Run failed");
  } finally {
    byId("runButton").lastElementChild.textContent = "Run inference";
    byId("runButton").disabled = false;
  }
}

createMetrics();
byId("runForm").addEventListener("submit", run);
byId("resetButton").addEventListener("click", reset);
byId("addPrompt").addEventListener("click", addPrompt);
byId("clearButton").addEventListener("click", () => {
  history.length = 0;
  updateHistory();
});
byId("copyButton").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(currentText);
    byId("copyButton").textContent = "Copied";
    setTimeout(() => { byId("copyButton").textContent = "Copy"; }, 1000);
  } catch {
    byId("output").focus();
  }
});
connect().catch((error) => {
  byId("connection").dataset.state = "offline";
  byId("connection").lastElementChild.textContent = "Server unavailable";
  byId("error").textContent = error.message;
  byId("error").hidden = false;
});
