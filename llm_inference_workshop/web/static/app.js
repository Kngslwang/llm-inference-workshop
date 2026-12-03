"use strict";

const byId = (id) => document.getElementById(id);
const engineFields = {
  scheduler: ["Scheduler", {static: "Static batching", continuous: "Continuous batching", "cache-aware": "Cache-aware batching"}],
  kv_cache: ["KV allocation", {contiguous: "Contiguous", paged: "Paged"}],
  prefix: ["Prefix reuse", {none: "No reuse", apc: "Hash-based APC", radix: "Radix tree"}],
  attention: ["Attention backend", {standard: "Standard", sdpa: "PyTorch SDPA", flash: "CUDA FlashAttention", "flash-graph": "FlashAttention + CUDA graphs", paged: "Blockwise paged"}],
  graph_scope: ["CUDA graph scope", {decoder: "Decoder forward", greedy: "Decoder + LM head + greedy selection"}],
  weight_quantization: ["Weight compression", {none: "Original precision", int8: "INT8 weights", int4: "INT4 weights", fp8: "FP8 weights"}],
  kv_cache_quantization: ["KV compression", {none: "Original precision", int8: "INT8 KV cache"}],
  prefill_compression: ["Prefill compression", {none: "Original prefill (full KV)", "sink-window": "Sink + window (StreamingLLM)", snapkv: "SnapKV pooling", fastv: "FastV token pruning"}],
  decoding: ["Decoding strategy", {normal: "Normal greedy", ngram: "N-gram lookup", draft: "Draft model", "tree-speculation": "Tree speculation", medusa: "Medusa heads", eagle: "EAGLE draft head"}],
  parallelism: ["Parallelism", {"single-gpu": "Single device", tensor: "Tensor parallel", pipeline: "Pipeline placement", expert: "Expert parallel", context: "Context parallel"}],
};
const fields = {
  ...engineFields,
  input_layout: ["Input layout", {dense: "Dense tokens", packed: "Packed tokens"}],
  embedding: ["Token embedding", {dense: "Dense embedding", vocab_parallel: "Vocabulary parallel"}],
  qkv_projection: ["QKV projection", {separate: "Separate Q, K, V", packed: "Packed QKV", tensor_parallel: "Tensor parallel"}],
  rope: ["Q/K norm + RoPE", {standard: "Compute on demand", cached: "Cached sin/cos", "cached-fused": "Cached + compiled rotation", "cached-qk-fused": "Cached + fused Q/K RMSNorm and RoPE"}],
  output_projection: ["Output projection", {dense: "Dense linear", row_parallel: "Row parallel"}],
  rms_norm: ["RMSNorm", {eager: "Eager", compiled: "Compiled"}],
  residual_norm: ["Residual norm", {separate: "Separate add + norm", fused: "Fused add + norm"}],
  mlp: ["SwiGLU MLP", {separate: "Separate gate + up", packed: "Packed gate + up", tensor_parallel: "Tensor parallel"}],
  lm_head: ["LM head", {dense: "Dense logits", vocab_parallel: "Vocabulary parallel"}],
};
const tutorials = {
  scheduler: ["scheduler", {static: "static-batching", continuous: "continuous-batching", "cache-aware": "cache-aware-batching"}],
  kv_cache: ["kv-cache", {contiguous: "contiguous-allocation", paged: "paged-allocation"}],
  prefix: ["prefix-reuse", {none: "no-reuse", apc: "hash-based-apc", radix: "radix-tree"}],
  attention: ["attention", {standard: "standard-attention", sdpa: "sdpa-attention", flash: "flash-attention", "flash-graph": "flash-attention-with-cuda-graphs", paged: "paged-attention"}],
  graph_scope: ["cuda-graph-scope", {decoder: "decoder-forward", greedy: "decoder-with-lm-head-and-greedy-selection"}],
  weight_quantization: ["weight-quantization", {none: "original-precision", int8: "int8-weights", int4: "int4-weights", fp8: "fp8-weights"}],
  kv_cache_quantization: ["kv-cache-quantization", {none: "original-precision", int8: "int8-kv-cache"}],
  prefill_compression: ["prefill-compression", {none: "original-prefill", "sink-window": "sink-window", snapkv: "snapkv", fastv: "fastv"}],
  decoding: ["decoding", {normal: "normal-decoding", ngram: "ngram-speculation", draft: "draft-model-speculation", "tree-speculation": "tree-speculation", medusa: "medusa-heads", eagle: "eagle-draft-head"}],
  parallelism: ["parallelism", {"single-gpu": "single-gpu", tensor: "tensor-parallel", pipeline: "pipeline-parallel", expert: "expert-parallel", context: "context-parallel"}],
  input_layout: ["input-layout", {dense: "dense-tokens", packed: "packed-tokens"}],
  embedding: ["embedding", {dense: "dense-embedding", vocab_parallel: "vocab-parallel-embedding"}],
  qkv_projection: ["qkv-projection", {separate: "separate-qkv", packed: "packed-qkv", tensor_parallel: "tensor-parallel-qkv"}],
  rope: ["rope", {standard: "on-demand-rope", cached: "cached-rope", "cached-fused": "cached-fused-rope", "cached-qk-fused": "cached-fused-qk-norm-and-rope"}],
  output_projection: ["output-projection", {dense: "dense-linear", row_parallel: "row-parallel-linear"}],
  rms_norm: ["rms-norm", {eager: "eager-rms-norm", compiled: "compiled-rms-norm"}],
  residual_norm: ["residual-norm", {separate: "separate-add-and-norm", fused: "fused-add-and-norm"}],
  mlp: ["swiglu-mlp", {separate: "separate-gate-and-up", packed: "packed-gate-and-up", tensor_parallel: "tensor-parallel-swiglu"}],
  lm_head: ["lm-head", {dense: "dense-lm-head", vocab_parallel: "vocab-parallel-lm-head"}],
};
const phaseTutorials = {
  prefill: {
    "chunked-prefill": "Chunked prefill", "standard-attention": "Standard attention",
    "flash-attention": "FlashAttention", "paged-attention": "Paged attention",
  },
  decode: {"greedy-decoding": "Greedy decoding", "cuda-graph-decoding": "CUDA graph decoding"},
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
  ["peak_memory", "Peak memory", "MiB", "Peak device memory allocation during generation, summed across active devices."],
  ["mean_memory", "Mean memory", "MiB", "Time-weighted device memory allocation sampled every 20 ms, summed across active devices."],
  ["acceptance_rate", "Acceptance rate", "%", "Accepted draft tokens divided by proposed draft tokens during speculative decoding."],
  ["tokens_per_step", "Tokens / step", "tok/step", "Mean emitted tokens per target decode forward step (1.0 in standard greedy decoding)."],
  ["kv_retained_ratio", "KV retained", "%", "Physical KV cache entries kept after prefill compression divided by logical prompt tokens across layers."],
];
const tailMetrics = [
  ["e2e_ms", "Browser run latency"], ["latency_ms", "Server request latency"], ["ttft_ms", "TTFT"],
  ["tpot_ms", "TPOT"], ["itl_ms", "Inter-token latency (ITL)"], ["ttst_ms", "TTST"],
  ["ttof_ms", "TTOF"],
];
const selects = {};
const pipelineComponents = {};
const componentControls = {};
const metricValues = {};
const history = [];
const decimal = new Intl.NumberFormat(undefined, {maximumFractionDigits: 2});
let server;
let currentText = "";
let promptId = 1;
let beforeTensor;
let phase = "prefill";
let activeComponent;
let initialSelections;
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

function tutorialList(folder, entries, label) {
  const links = node("ul", {class: "tutorial-links", "aria-label": label});
  for (const [file, title, choice] of entries) {
    const item = node("li");
    const link = node("a", {
      href: "/tutorials/" + folder + "/" + file + ".md", target: "_blank", rel: "noopener",
    }, title);
    if (choice !== undefined) link.dataset.choice = choice;
    item.append(link);
    links.append(item);
  }
  return links;
}

function pipelineRow(steps, connected = true) {
  const row = node("div", {class: "pipeline-track"});
  const list = node("ol", {
    class: "pipeline-row" + (connected ? " pipeline-flow" : ""),
    style: "--steps: " + steps.length,
    role: "list",
  });
  for (const step of steps) {
    const item = node("li");
    if (typeof step === "string") {
      const button = node("button", {
        class: "pipeline-node pipeline-choice", type: "button", "aria-expanded": "false",
        "data-component": step,
      });
      const value = node("span", {class: "pipeline-value"});
      button.append(node("span", {class: "pipeline-label"}, fields[step][0]), value);
      button.addEventListener("click", () => openComponent(step));
      pipelineComponents[step] = {button, value, row};
      item.append(button);
    } else {
      const [label, value, id] = step;
      const fixed = node("div", {class: "pipeline-node"});
      fixed.append(node("span", {class: "pipeline-label"}, label), node("span", {
        class: "pipeline-value", ...(id ? {id} : {}),
      }, value));
      item.append(fixed);
    }
    list.append(item);
  }
  row.append(list);
  return row;
}

function pipelineSection(theme, title, ...rows) {
  const section = node("section", {class: "pipeline-section pipeline-" + theme, "aria-label": title});
  section.append(node("h3", {}, title), ...rows);
  return section;
}

function createPipeline() {
  const phases = node("div", {class: "phase-toggle", role: "group", "aria-label": "View pipeline phase"});
  for (const [key, label, description] of [
    ["prefill", "Prefill", "Prompt chunks"], ["decode", "Decode", "One token per sequence"],
  ]) {
    const button = node("button", {type: "button", "data-phase": key, "aria-pressed": String(key === phase)});
    button.append(node("strong", {}, label), node("small", {}, description));
    phases.append(button);
  }

  const admission = pipelineSection("engine", "Request intake & scheduling",
    pipelineRow([["API + tokenizer", "Prompt → token IDs"], ["Request queues", "Waiting and active requests"]]),
    pipelineRow(["scheduler", "prefix"], false));
  const runner = pipelineSection("runner", "Batch construction & model runner",
    pipelineRow(["input_layout", "parallelism", "weight_quantization"], false));
  const model = pipelineSection("model", "Model execution",
    phases,
    node("p", {id: "phaseInput", class: "pipeline-phase-note", "aria-live": "polite"}),
    node("div", {id: "phaseTutorials"}),
    pipelineRow(["embedding", "graph_scope"], false),
    node("h4", {}, "Transformer block · repeated per layer"),
    pipelineRow(["rms_norm", "qkv_projection", "rope"]),
    pipelineRow(["attention"], false),
    pipelineSection("cache", "Attention ↔ KV cache",
      pipelineRow(["kv_cache", "kv_cache_quantization", "prefill_compression"], false),
      node("p", {id: "phaseCache", class: "pipeline-phase-note"})),
    pipelineRow(["output_projection", "residual_norm", "mlp"]),
    pipelineRow([["Residual add", "Pass to the next layer"]], false));
  const output = pipelineSection("output", "Token selection & streaming",
    pipelineRow([["Final RMSNorm", "", "finalNorm"], "lm_head", "decoding"]),
    pipelineRow([["Stop check", "EOS or output token limit"], ["Detokenize + stream", "Token IDs → visible text"]]),
    node("p", {id: "phaseOutput", class: "pipeline-phase-note"}));
  const pipeline = byId("pipeline");
  pipeline.replaceChildren(admission, runner, model, output);
  pipeline.setAttribute("aria-busy", "false");
}

const editor = node("div", {id: "componentEditor", class: "component-editor"});
const editorNote = node("p", {id: "editorNote", class: "pipeline-phase-note", role: "status"});
const editorTutorials = node("div", {class: "editor-tutorials"});
const closeEditor = node("button", {
  type: "button", class: "text-button", "aria-label": "Close component settings",
}, "Close");

function openComponent(key) {
  if (activeComponent === key) {
    hideEditor();
    return;
  }
  if (activeComponent) hideEditor(false);
  activeComponent = key;
  const {button, row} = pipelineComponents[key];
  const select = selects[key];
  const [folder, files] = tutorials[key];
  const [label, names] = fields[key];
  editorTutorials.replaceChildren(
    node("p", {class: "tutorial-label"}, "Tutorials"),
    tutorialList(folder, server.options[key].map((value) => [files[value], names[value], value]), label + " tutorials"),
  );
  editor.replaceChildren(componentControls[key], closeEditor, editorNote, editorTutorials);
  row.append(editor);
  button.setAttribute("aria-expanded", "true");
  button.setAttribute("aria-controls", editor.id);
  updateEditorNote();
  (select.disabled ? closeEditor : select).focus();
}

function hideEditor(restoreFocus = true) {
  if (!activeComponent) return;
  const {button} = pipelineComponents[activeComponent];
  button.setAttribute("aria-expanded", "false");
  button.removeAttribute("aria-controls");
  editor.remove();
  activeComponent = undefined;
  if (restoreFocus) button.focus();
}

function updateEditorNote() {
  if (!activeComponent) return;
  const key = activeComponent;
  const select = selects[key];
  let explanation = "";
  if (select.disabled) {
    explanation = key === "graph_scope" ? "Select FlashAttention + CUDA graphs to enable capture scope."
      : "Tensor parallelism controls this layer.";
  } else if (key === "input_layout" && phase === "decode" && selects.attention.value === "flash-graph") {
    explanation = "CUDA graph decode batches one token per active sequence. This choice applies to eager forwards.";
  }
  editorNote.textContent = explanation;
  editorNote.hidden = !explanation;
  select.setAttribute("aria-describedby", editorNote.id);
  for (const link of editorTutorials.querySelectorAll("a")) {
    if (link.dataset.choice === select.value) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
}

function updatePipeline() {
  byId("pipeline").dataset.view = phase;
  const graph = selects.attention.value === "flash-graph";
  for (const [key, {button, value}] of Object.entries(pipelineComponents)) {
    const selected = selects[key].value;
    const inactive = key === "graph_scope" && !graph;
    value.textContent = inactive ? "Inactive" : fields[key][1][selected];
    button.classList.toggle("pipeline-changed", selected !== initialSelections[key]);
    button.classList.toggle("pipeline-inactive", inactive);
  }
  byId("finalNorm").textContent = fields.rms_norm[1][selects.rms_norm.value];
  const prefill = phase === "prefill";
  byId("phaseInput").textContent = prefill
    ? "Process uncached prompt chunks." + (graph ? " FlashAttention runs eagerly during prefill." : "")
    : "Process one new token per active sequence." + (graph ? " CUDA graphs capture and replay the decode batch." : "");
  byId("phaseCache").textContent = prefill
    ? "Read any reused prefix and write prompt keys and values."
    : "Read cached history and append the current keys and values.";
  byId("phaseOutput").textContent = prefill
    ? "↓ Emit the first token after the final prompt chunk, then begin decode."
    : "↺ Emit a token and repeat decode until EOS or the token limit.";
  const phaseLinks = byId("phaseTutorials");
  if (phaseLinks.dataset.renderedPhase !== phase) {
    const label = prefill ? "Prefill tutorials" : "Decode tutorials";
    phaseLinks.dataset.renderedPhase = phase;
    phaseLinks.replaceChildren(
      node("p", {class: "tutorial-label"}, label),
      tutorialList(phase, Object.entries(phaseTutorials[phase]), label),
    );
  }
  updateEditorNote();
}

function status(message, state = "") {
  byId("runStatus").textContent = message;
  byId("runStatus").dataset.state = state;
}

function valueText(key, value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const amount = key.endsWith("_memory")
    ? value / (1024 * 1024)
    : (key.endsWith("_rate") || key.endsWith("_ratio")) ? value * 100 : value;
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
    const changes = Object.entries(selected).filter(([key, value]) => value !== initialSelections[key]);
    const names = ([key, value]) => fields[key][0] + ": " + fields[key][1][value];
    const label = changes.length ? changes.map(names).join(" · ") : "Server defaults";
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

function currentSelections() {
  return Object.fromEntries(Object.entries(selects).map(([key, control]) => [key, control.value]));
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
  initialSelections ??= currentSelections();
  updatePipeline();
}

function unsupported(key, value) {
  if (server.device_type === "mlx") {
    if (key === "attention" && ["flash", "flash-graph", "paged"].includes(value)) return "PyTorch only";
    if (key === "graph_scope" && value === "greedy") return "PyTorch only";
    if (key === "kv_cache" && value === "paged") return "PyTorch only";
    if (key === "weight_quantization" && value !== "none") return "PyTorch only";
    if (key === "kv_cache_quantization" && value === "int8") return "PyTorch only";
    if (key === "prefill_compression" && value !== "none") return "PyTorch only";
    if (key === "decoding" && value !== "normal") return "PyTorch only";
    if (key === "rms_norm" && value === "compiled") return "PyTorch only";
    if (key === "residual_norm" && value === "fused") return "PyTorch only";
    if (key === "rope" && ["cached-fused", "cached-qk-fused"].includes(value)) return "PyTorch only";
    if (key === "parallelism" && value !== "single-gpu") return "PyTorch only";
    if (server.parallel_values.includes(value)) return "PyTorch only";
  }
  if (key === "attention" && value === "flash" && server.cuda_devices === 0) return "CUDA only";
  if (key === "attention" && value === "flash-graph" && !server.flash_graph_available) return "Single CUDA device with FlashAttention 2";
  if (key === "decoding" && ["draft", "medusa", "eagle"].includes(value) && server.draft_compatible === false) {
    return "Launch with --draft-model";
  }
  if (key === "decoding" && value !== "normal" && ["inkling2_loop", "inkling2_loop_text"].includes(server.model_type)) {
    return "Not supported on Inkling-2-Loop";
  }
  if (key === "prefill_compression" && value !== "none" && ["inkling2_loop", "inkling2_loop_text"].includes(server.model_type)) {
    return "Not supported on Inkling-2-Loop";
  }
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
    kv_cache_quantization: "none", prefill_compression: "none", decoding: "normal", parallelism: "single-gpu",
  };
  if (selects.attention.value === "flash-graph") {
    if (key === "attention") {
      for (const [field, value] of Object.entries(graphSettings)) selects[field].value = value;
    } else if (key in graphSettings && selects[key].value !== graphSettings[key]) {
      selects.attention.value = "flash";
    }
  }
  if (key === "prefill_compression" && selects.prefill_compression.value !== "none") {
    selects.prefix.value = "none";
    if (selects.attention.value === "flash-graph") selects.attention.value = "sdpa";
    if (selects.parallelism.value !== "single-gpu") selects.parallelism.value = "single-gpu";
  }
  if (key === "prefix" && selects.prefix.value !== "none") selects.prefill_compression.value = "none";
  if (key === "decoding" && selects.decoding.value !== "normal") {
    if (selects.attention.value === "flash-graph") selects.attention.value = "sdpa";
    if (selects.decoding.value === "tree-speculation" && selects.attention.value === "flash") {
      selects.attention.value = "sdpa";
    }
    if (selects.parallelism.value !== "single-gpu") selects.parallelism.value = "single-gpu";
  }
  if (key === "attention" && selects.attention.value === "flash" && selects.decoding.value === "tree-speculation") {
    selects.decoding.value = "normal";
  }
  if (key === "attention" && selects.attention.value === "paged") selects.kv_cache.value = "paged";
  if (key === "kv_cache" && selects.kv_cache.value === "contiguous" && selects.attention.value === "paged") {
    selects.attention.value = "standard";
  }
  if (key === "parallelism" && selects.parallelism.value !== "single-gpu") {
    selects.decoding.value = "normal";
    selects.prefill_compression.value = "none";
  }
  if (key === "parallelism" && selects.parallelism.value === "context") {
    selects.attention.value = "standard";
    selects.kv_cache.value = "contiguous";
    selects.kv_cache_quantization.value = "none";
  }
  syncTensor();
  syncGraphScope();
  updatePipeline();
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
    componentControls[key] = control;
    select.addEventListener("change", settingsChanged);
    selects[key] = select;
  }
  createPipeline();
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
  if (server.device_type === "cpu" || (!server.device_type && server.device === "CPU")) {
    byId("deviceHint").textContent += " GPU memory metrics are unavailable on CPU.";
  } else if (server.device_type === "mps") {
    byId("deviceHint").textContent += " Running on Apple Metal via PyTorch MPS (sampled memory telemetry).";
  } else if (server.device_type === "mlx") {
    byId("deviceHint").textContent += " Running natively on Apple Silicon via MLX.";
  }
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
  const chosen = currentSelections();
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
closeEditor.addEventListener("click", () => hideEditor());
byId("pipeline").addEventListener("keydown", (event) => {
  if (event.key === "Escape" && activeComponent) hideEditor();
});
byId("pipeline").addEventListener("click", (event) => {
  const button = event.target.closest("[data-phase]");
  if (!button) return;
  phase = button.dataset.phase;
  for (const toggle of byId("pipeline").querySelectorAll("[data-phase]")) {
    toggle.setAttribute("aria-pressed", String(toggle === button));
  }
  updatePipeline();
});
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
  byId("pipeline").setAttribute("aria-busy", "false");
  const placeholder = byId("pipelineStatus");
  if (placeholder) placeholder.textContent = "Component settings are unavailable.";
});
