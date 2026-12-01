"use strict";

const byId = (id) => document.getElementById(id);
const fields = {
  input_layout: ["Input layout", {dense: "Dense tokens", packed: "Packed tokens"}],
  embedding: ["Token embedding", {dense: "Dense embedding", vocab_parallel: "Vocabulary parallel"}],
  qkv_projection: ["QKV projection", {separate: "Separate Q, K, V", packed: "Packed QKV", tensor_parallel: "Tensor parallel"}],
  rope: ["RoPE", {standard: "Compute on demand", cached: "Cached sin/cos"}],
  output_projection: ["Output projection", {dense: "Dense linear", row_parallel: "Row parallel"}],
  residual_norm: ["Residual norm", {separate: "Separate add + norm", fused: "Fused add + norm"}],
  mlp: ["SwiGLU MLP", {separate: "Separate gate + up", packed: "Packed gate + up", tensor_parallel: "Tensor parallel"}],
  lm_head: ["LM head", {dense: "Dense logits", vocab_parallel: "Vocabulary parallel"}],
};
const metrics = [
  ["throughput", "Output throughput", "tok/s", "Generated output tokens per second during server generation, including prefill."],
  ["e2e_ms", "End-to-end latency", "ms", "Browser time from sending the request to receiving the final output and metrics."],
  ["ttft_ms", "TTFT", "ms", "Server time from the start of generation to the first output token."],
  ["tpot_ms", "TPOT", "ms", "Mean time per output token after the first, within one request."],
  ["ttof_ms", "TTOF", "ms", "Browser time from Run to the first visible output, including loading and network time."],
  ["ttst_ms", "TTST", "ms", "Server time from the start of generation to the second output token."],
  ["itl_p99_ms", "P99 ITL", "ms", "99th percentile of token-to-token gaps within this run."],
  ["output_tokens", "Output tokens", "tokens", "Number of generated output tokens, excluding the stop token."],
  ["latency_ms", "Server latency", "ms", "Server generation time, excluding checkpoint loading and tokenization."],
  ["total_throughput", "Total token rate", "tok/s", "Prompt and output tokens per second during server generation."],
  ["peak_memory", "Peak memory", "MiB", "Peak PyTorch CUDA allocation during generation, summed across active devices."],
  ["mean_memory", "Mean memory", "MiB", "Time-weighted PyTorch CUDA allocation sampled every 20 ms, summed across active devices."],
];
const tailMetrics = [
  ["e2e_ms", "End-to-end latency"], ["latency_ms", "Server latency"], ["ttft_ms", "TTFT"],
  ["tpot_ms", "TPOT"], ["itl_ms", "Inter-token latency (ITL)"], ["ttst_ms", "TTST"],
  ["ttof_ms", "TTOF"],
];
const selects = {};
const metricValues = {};
const history = [];
const decimal = new Intl.NumberFormat(undefined, {maximumFractionDigits: 2});
let server;
let currentText = "";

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
  const rows = history.slice(0, 8).map(({selected, values}) => {
    const row = node("tr");
    const changes = Object.entries(selected).filter(([key, value]) => value !== server.options[key][0]);
    const names = ([key, value]) => fields[key][0] + ": " + fields[key][1][value];
    row.append(node("td", {title: Object.entries(selected).map(names).join(" · ")},
      changes.length ? changes.map(names).join(" · ") : "Dense baseline"));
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
  const matching = history.filter((run) => run.group === latest.group && run.reloaded === latest.reloaded);
  const count = matching.length;
  const mode = latest.reloaded ? "Model reloaded" : "Model warm";
  byId("sampleCount").textContent = mode + " · " + count + (count === 1 ? " request" : " requests");
  const rows = tailMetrics.map(([key, label]) => {
    const samples = matching.flatMap((run) => run.values[key] ?? [])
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
  byId("distributionNote").textContent = "Same prompt, output limit, selections, and model-load state. " +
    "Serial request rate: " + serialRate + " req/s. " +
    (count < 100 ? "Request P99 is exploratory with fewer than 100 requests." : "Percentiles use nearest rank.");
}

async function workloadGroup(job) {
  const bytes = new TextEncoder().encode(job.prompt);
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
  for (const [key, select] of Object.entries(selects)) {
    const configured = server.defaults[key];
    select.value = selects[key].querySelector('option[value="' + configured + '"]:not(:disabled)')
      ? configured : server.options[key][0];
  }
}

async function connect() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error("The inference server could not be reached.");
  server = await response.json();
  const parallel = new Set(server.parallel_values);
  for (const [key, [label, labels]] of Object.entries(fields)) {
    const select = node("select", {name: key, id: key});
    for (const choice of server.options[key]) {
      const unavailable = server.ranks < 2 && parallel.has(choice);
      const option = node("option", {value: choice}, labels[choice] + (unavailable ? " (2+ ranks)" : ""));
      option.disabled = unavailable;
      select.append(option);
    }
    const wrap = node("span", {class: "select-wrap"});
    wrap.append(select);
    const control = node("label", {class: "option", for: key}, label);
    control.append(wrap);
    byId("selectors").append(control);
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
  byId("deviceHint").textContent = server.ranks < 2
    ? "Parallel choices require a multi-GPU launch."
    : "Parallel choices use " + server.ranks + " ranks.";
  if (server.device === "CPU") byId("deviceHint").textContent += " GPU memory metrics are unavailable on CPU.";
  byId("resetButton").disabled = false;
  byId("runButton").disabled = false;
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

function showOutput(text) {
  const output = byId("output");
  const follow = output.scrollHeight - output.scrollTop - output.clientHeight < 28;
  output.textContent = text;
  if (follow) output.scrollTop = output.scrollHeight;
  currentText = text;
  byId("copyButton").disabled = !text;
}

async function run(event) {
  event.preventDefault();
  if (!server || byId("runButton").disabled) return;
  const clicked = performance.now();
  const chosen = Object.fromEntries(Object.entries(selects).map(([key, control]) => [key, control.value]));
  const job = {prompt: byId("prompt").value, max_new_tokens: Number(byId("limit").value), selections: chosen};
  byId("runButton").disabled = true;
  byId("runButton").lastElementChild.textContent = "Running…";
  byId("error").hidden = true;
  showOutput("");
  byId("output").append(node("span", {class: "placeholder"}, "Waiting for the first token…"));
  renderMetrics({});
  status("Starting…", "active");
  let ttof = null;
  let finished = false;

  function showVisible(text) {
    if (text.trim() && ttof === null) {
      ttof = performance.now() - clicked;
      renderMetrics({ttof_ms: ttof});
    }
    if (text) showOutput(text);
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
      else if (message.type === "output") showVisible(message.text);
      else if (message.type === "error") throw new Error(message.message);
      else if (message.type === "done") {
        showVisible(message.text);
        if (!message.text.trim()) {
          showOutput("");
          byId("output").append(node("span", {class: "placeholder"}, "The model returned no visible text."));
        }
        const values = {...message.metrics, ttof_ms: ttof, e2e_ms: performance.now() - sent};
        renderMetrics(values);
        history.unshift({selected: chosen, values, group, reloaded: message.model_reloaded});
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
    if (!currentText) showOutput("");
    status("Run failed");
  } finally {
    byId("runButton").lastElementChild.textContent = "Run inference";
    byId("runButton").disabled = false;
  }
}

createMetrics();
byId("runForm").addEventListener("submit", run);
byId("resetButton").addEventListener("click", reset);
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
