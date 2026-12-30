/* KSCV-Trust front-end — no external libraries, no build step. */
"use strict";

const GITHUB_URL = "https://github.com/Fcaxay/KSCV-Trust";
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const state = {
  overview: null,
  kg: null,
  medical: null,
  fewshot: null,
  rag: null,
  ragCase: null,
  ragSystem: "cross",
  ragEnglish: false,
};

const routeInfo = {
  overview: ["系统总览", "五个前期实验，一个可解释、可校验、可演示的推理闭环。"],
  auto: ["自动驾驶故障诊断", "产生式规则定位故障，依赖图谱追溯影响范围。"],
  medical: ["医疗混合诊断", "规则锁定、贝叶斯后验、D-S 证据融合，让结论带区间。"],
  kg: ["图谱多跳问答", "把 2–4 跳问答建模为状态空间搜索，并把搜索过程讲清楚。"],
  fewshot: ["小样本校准", "标签稀缺时，如何让原型与置信度更接近真实分布。"],
  rag: ["低资源 RAG", "检索到证据，为什么仍然答不对？用系统把落差拆开看。"],
  about: ["关于系统", "KSCV-Trust 的设计说明、运行方式与数据声明。"],
};

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function pct(value, digits = 1) {
  const n = Number(value);
  return Number.isFinite(n) ? `${n.toFixed(digits)}%` : "—";
}

function num(value, digits = 1) {
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : "—";
}

function toast(message, isError = false) {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast show${isError ? " error" : ""}`;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { el.className = "toast"; }, 2800);
}

async function apiGet(path) {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `请求失败：${res.status}`);
  return data;
}

async function apiPost(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || `请求失败：${res.status}`);
  return data;
}

function parseHash() {
  const raw = location.hash.replace(/^#\/?/, "");
  const [path, query = ""] = raw.split("?");
  return { route: path || "overview", params: new URLSearchParams(query) };
}

function setPage(route) {
  const [title, subtitle] = routeInfo[route] || routeInfo.overview;
  $("#pageTitle").textContent = title;
  $("#pageSubtitle").textContent = subtitle;
  $$(".nav-item").forEach((el) => el.classList.toggle("active", el.dataset.route === route));
}

function setGithubLinks() {
  const top = $("#githubTop");
  if (top) {
    top.href = GITHUB_URL;
    top.target = "_blank";
    top.rel = "noopener";
  }
}

function loading() {
  return `<div class="loading-card"><div class="spinner"></div><p>正在加载数据...</p></div>`;
}

function sectionHead(kicker, title, note = "") {
  return `<div class="section-head"><div><p class="section-kicker">${esc(kicker)}</p><h2>${esc(title)}</h2></div>${note ? `<p>${esc(note)}</p>` : ""}</div>`;
}

function tag(text, tone = "gray") {
  return `<span class="tag ${tone}">${esc(text)}</span>`;
}

function kpi(label, value, note = "", tone = "") {
  return `<div class="kpi ${tone}"><div class="kpi-label">${esc(label)}</div><div class="kpi-value">${esc(value)}</div><div class="kpi-note">${esc(note)}</div></div>`;
}

function barChart(rows, suffix = "%", max = 100) {
  return `<div class="bars">${rows.map((row) => {
    const raw = Number(row.value) || 0;
    const width = Math.max(0, Math.min(100, (raw / max) * 100));
    return `<div class="bar-row"><div class="bar-label" title="${esc(row.label)}">${esc(row.label)}</div><div class="bar-track"><div class="bar-fill ${row.cls || ""}" style="width:${width}%"></div></div><div class="bar-value">${esc(row.display ?? `${raw.toFixed(1)}${suffix}`)}</div></div>`;
  }).join("")}</div>`;
}

function table(headers, rows, className = "") {
  return `<div class="table-wrap"><table class="${className}"><thead><tr>${headers.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

function imageCard(src, caption) {
  return `<div class="image-card"><img src="${esc(src)}" alt="${esc(caption)}" loading="lazy" /><div class="image-caption">${esc(caption)}</div></div>`;
}

// ---------------------------------------------------------------------------
// Overview
// ---------------------------------------------------------------------------
async function renderOverview() {
  const data = await apiGet("/api/overview");
  state.overview = data;
  const s = data.stats;
  const statCards = [
    ["5", "功能模块", "覆盖知识、搜索、校准、检索四个环节"],
    ["4", "KSCV 层", "Knowledge / Search / Calibration / Verification"],
    [`${s.kg_entities}`, "知识图谱实体", `${s.kg_triples} 条三元组，${s.kg_questions} 道多跳题`],
    [`${s.rag_test}`, "低资源测试题", "Swahili 问题 + English 证据"],
  ];
  const hero = `
    <section class="hero fade-in">
      <div class="hero-grid">
        <div>
          <p class="hero-kicker">RESEARCH PLATFORM · 2026 FALL</p>
          <h2>把知识、搜索、校准与校验<br/>放进同一个<span>可信推理闭环</span></h2>
          <p>面向知识不完整、标注稀缺、语言资源不足的真实场景，系统把五组前期实验组织成 K-S-C-V 四层能力：用规则和图谱保证“有据可查”，用搜索和不确定性推理保证“过程可追”，用校准保证“置信可信”，用检索校验保证“事实可核”。</p>
          <div class="hero-actions">
            <a class="btn btn-light" href="#/kg">打开图谱问答</a>
            <a class="btn btn-light" href="#/rag">查看低资源诊断</a>
            <a class="btn btn-light" href="#/about">系统说明</a>
          </div>
        </div>
        <div class="hero-stats">
          <div class="hero-stat"><strong>${s.modules}</strong><span>功能模块</span></div>
          <div class="hero-stat"><strong>${s.layers}</strong><span>KSCV 层</span></div>
          <div class="hero-stat"><strong>${s.kg_entities}</strong><span>知识实体</span></div>
          <div class="hero-stat"><strong>${s.rag_test}</strong><span>低资源测试题</span></div>
        </div>
      </div>
    </section>`;

  const stats = `<div class="stats-grid mt-18">${statCards.map(([v, l, n]) => `<div class="stat-card"><div class="stat-label">${esc(l)}</div><div class="stat-value">${esc(v)}</div><div class="stat-note">${esc(n)}</div></div>`).join("")}</div>`;

  const layers = `<div class="layer-grid">${data.layers.map((layer) => `
    <div class="layer-card" style="border-top-color:${layer.color}">
      <div class="layer-top"><span class="layer-key" style="background:${layer.color}">${esc(layer.key)}</span><span class="layer-en">${esc(layer.en)}</span></div>
      <h3>${esc(layer.name)}</h3>
      <p>${esc(layer.desc)}</p>
      <div class="layer-modules">${layer.modules.map((m) => `<span>${esc(m)}</span>`).join("")}</div>
    </div>`).join("")}</div>`;

  const layerColor = Object.fromEntries(data.layers.map((l) => [l.key, l.color]));
  const modules = `<div class="module-grid">${data.modules.map((m) => `
    <a class="module-card" href="${esc(m.href)}">
      <div class="module-top"><h3>${esc(m.title)}</h3><span class="layer-pill" style="background:${layerColor[m.layer] || "#2563eb"}">${esc(m.layer)}</span></div>
      <p>${esc(m.summary)}</p>
      <div class="module-meta"><span class="module-metric">${esc(m.metric)}</span><span class="module-arrow">→</span></div>
    </a>`).join("")}</div>`;

  const flow = `<div class="flow">
    ${data.layers.map((layer, i) => `${i ? `<div class="flow-arrow">→</div>` : ""}<div class="flow-node"><span class="flow-letter" style="background:${layer.color}">${esc(layer.key)}</span><h4>${esc(layer.name)}</h4><p>${esc(layer.en)}</p></div>`).join("")}
  </div>`;

  const metricsRows = [
    ["自动驾驶故障诊断", "K", "15/15", "规则/图谱测试正确", "0.08 ms"],
    ["医疗混合诊断", "S", "0.94", "示例综合可信度", "K = 0.345"],
    ["AI 学术图谱问答", "S", "4.5", "混合搜索平均扩展节点", "BFS 66.4"],
    ["小样本特征校准", "C", "63.91%", "5-way 1-shot", "APU +6.53"],
    ["低资源对比式 RAG", "V", "92.2%", "跨语言 Recall@5", "准确率 29.8%"],
  ].map((row) => row.map((c) => `<span>${esc(c)}</span>`));

  const findings = `<div class="findings">${data.findings.map((f, i) => `<div class="finding"><span class="num">${String(i + 1).padStart(2, "0")}</span><p>${esc(f)}</p></div>`).join("")}</div>`;

  $("#view").innerHTML = `<div class="fade-in">
    ${hero}
    ${stats}
    <section class="section">${sectionHead("FRAMEWORK", "四层能力，五个模块", "从“能答”走向“可信地答”")}${layers}</section>
    <section class="section">${sectionHead("MODULES", "五个可演示的模块", "每个模块都保留输入、过程与结果")}${modules}</section>
    <section class="section">${sectionHead("FLOW", "系统工作流", "知识进入搜索，搜索接受校准，结果接受校验")}${flow}<div class="callout teal mt-12"><strong>运行方式：</strong>故障诊断、医疗混合推理、图谱问答为实时计算；小样本与低资源 RAG 读取已经跑好的实验结果，保证课堂演示稳定、可复现。默认模式只依赖 Python 标准库与 numpy。</div></section>
    <section class="section">${sectionHead("EVIDENCE", "可信性不是单一准确率", "把指标、过程与边界放在同一张表里")}<div class="panel"><div class="table-wrap"><table><thead><tr><th>模块</th><th>层</th><th>指标</th><th>含义</th><th>补充</th></tr></thead><tbody>${metricsRows.map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div></section>
    <section class="section">${sectionHead("FINDINGS", "四个跨案例发现", "论文的讨论部分从这里展开")}${findings}</section>
  </div>`;
  setGithubLinks();
  location.hash.startsWith("#/overview") || (location.hash = "#/overview");
}

// ---------------------------------------------------------------------------
// Auto drive
// ---------------------------------------------------------------------------
async function renderAuto(params) {
  const meta = await apiGet("/api/auto/meta");
  if (!state.autoMeta) state.autoMeta = meta;
  const selected = params.get("scenario") || meta.scenarios[0].id;
  $("#view").innerHTML = `<div class="fade-in">
    <div class="split">
      <div class="panel sticky-panel">
        <div class="panel-head"><div><h2>自动驾驶感知故障诊断</h2><p>规则 + 依赖知识图谱</p></div>${tag("K 层", "blue")}</div>
        <div class="form-row"><label for="autoScenario">预设场景</label><select id="autoScenario">${meta.scenarios.map((s) => `<option value="${esc(s.id)}" ${s.id === selected ? "selected" : ""}>${esc(s.label)}</option>`).join("")}</select></div>
        <div class="btn-row"><button class="btn btn-primary" id="autoRun">运行诊断</button><button class="btn btn-secondary" id="autoGraphToggle">查看图谱规模</button></div>
        <div class="callout mt-18"><strong>知识库：</strong>8 条产生式规则、${meta.triples} 条三元组、${meta.nodes} 个实体。系统先由规则定位故障，再沿“依赖”边反向 BFS 追溯受影响模块与功能，最后触发风险规则。</div>
        <div class="note-strip mt-12"><strong>可信提示：</strong>规则命中可追溯；图谱边缺失会让影响范围漏报，因此需要检查知识覆盖。</div>
        <div id="autoGraphInfo" class="mt-12"></div>
      </div>
      <div id="autoResult" class="panel">${loading()}</div>
    </div>
  </div>`;
  $("#autoScenario").addEventListener("change", () => runAuto());
  $("#autoRun").addEventListener("click", () => runAuto());
  $("#autoGraphToggle").addEventListener("click", () => {
    const el = $("#autoGraphInfo");
    el.innerHTML = el.innerHTML ? "" : `<div class="callout violet"><strong>图谱片段：</strong>“城市NOA / AEB / 高速NOA”依赖“多传感器融合”，“多传感器融合”依赖“目标检测 / 车道线检测 / 障碍物跟踪”，目标检测又依赖摄像头与激光雷达。反向查询从故障传感器出发，逐层找到这些上游节点。</div>`;
  });
  await runAuto();
}

async function runAuto() {
  const box = $("#autoResult");
  const id = $("#autoScenario")?.value;
  if (!id) return;
  box.innerHTML = loading();
  try {
    const r = await apiPost("/api/auto/diagnose", { scenario_id: id });
    box.innerHTML = autoResultHtml(r);
  } catch (e) {
    box.innerHTML = `<div class="callout red">${esc(e.message)}</div>`;
    toast(e.message, true);
  }
}

function autoResultHtml(r) {
  const layers = Object.entries(r.dependency_layers || {}).sort((a, b) => Number(a[0]) - Number(b[0]));
  const layerHtml = layers.map(([depth, nodes]) => `<div class="trace-item"><strong>第 ${esc(depth)} 层</strong><p>${nodes.map((n) => `<span class="tag gray">${esc(n)}</span>`).join(" ")}</p></div>`).join("");
  const trace = (r.rule_trace || []).map((t) => `<div class="trace-item"><strong>${esc(t.rule)}</strong><p>${esc(t.key)} = ${esc(t.value)}</p></div>`).join("") || `<p class="muted">没有触发规则。</p>`;
  const modules = (r.affected_modules || []).map((n) => `<span class="tag blue">${esc(n)}</span>`).join("") || `<span class="muted">未检索到上游模块</span>`;
  const functions = (r.affected_functions || []).map((n) => `<span class="tag teal">${esc(n)}</span>`).join("") || `<span class="muted">未检索到上游功能</span>`;
  const rules = (r.rules || []).map((rule) => `<tr><td class="td-strong">${esc(rule.id)}</td><td>${Object.entries(rule.conditions).map(([k, v]) => `${esc(k)}=${esc(v)}`).join(" ∧ ")}</td><td>${Object.entries(rule.conclusion).map(([k, v]) => `${esc(k)}=${esc(v)}`).join("；")}</td></tr>`).join("");
  return `
    <div class="result-hero">
      <div><div class="result-label">诊断结论</div><div class="result-value">${esc(r.fault || "未触发故障规则")}</div><div class="result-badges">${r.fault_level ? tag(`故障等级 ${r.fault_level}`, "amber") : ""}${r.risk_level ? tag(`风险等级 ${r.risk_level}`, "red") : ""}${tag(`耗时 ${num(r.elapsed_ms, 2)} ms`, "gray")}</div></div>
      <div class="result-score"><strong>${esc(r.fault_entity || "—")}</strong><span>故障实体</span></div>
    </div>
    <div class="metric-strip">
      <div class="metric-mini"><span>触发规则</span><strong>${(r.rule_trace || []).length}</strong></div>
      <div class="metric-mini"><span>影响模块</span><strong>${(r.affected_modules || []).length}</strong></div>
      <div class="metric-mini"><span>影响功能</span><strong>${(r.affected_functions || []).length}</strong></div>
      <div class="metric-mini"><span>依赖层数</span><strong>${layers.length ? Number(layers[layers.length - 1][0]) : 0}</strong></div>
    </div>
    ${r.advice ? `<div class="callout teal mt-12"><strong>处理建议：</strong>${esc(r.advice)}${r.risk ? `；风险：${esc(r.risk)}` : ""}</div>` : ""}
    <div class="grid-2 mt-18">
      <div><h3 class="panel-head" style="margin-bottom:8px">规则推理轨迹</h3><div class="trace">${trace}</div></div>
      <div><h3 class="panel-head" style="margin-bottom:8px">图谱影响范围</h3><div class="trace">${layerHtml || `<p class="muted">没有依赖链。</p>`}</div></div>
    </div>
    <div class="grid-2 mt-18">
      <div class="callout blue"><strong>受影响感知模块：</strong><div class="tag-row mt-6">${modules}</div></div>
      <div class="callout teal"><strong>受影响自动驾驶功能：</strong><div class="tag-row mt-6">${functions}</div></div>
    </div>
    <div class="mt-18"><h3 class="panel-head" style="margin-bottom:8px">规则库</h3><div class="table-wrap"><table><thead><tr><th>规则</th><th>条件</th><th>结论</th></tr></thead><tbody>${rules}</tbody></table></div></div>
    <div class="note-strip mt-12"><strong>说明：</strong>本模块使用课程自建的半合成自动驾驶感知故障数据，用于展示“规则 + 图谱”的组合推理，不代表真实车辆诊断系统。</div>`;
}

// ---------------------------------------------------------------------------
// Medical
// ---------------------------------------------------------------------------
async function renderMedical(params) {
  const meta = await apiGet("/api/medical/meta");
  state.medical = meta;
  const defaults = (params.get("s") || "发热,咳嗽").split(",").map((x) => x.trim()).filter(Boolean);
  const checkboxes = meta.symptoms.map((s) => `<label class="check"><input type="checkbox" value="${esc(s)}" ${defaults.includes(s) ? "checked" : ""}/>${esc(s)}</label>`).join("");
  const rules = meta.rules.map((r) => `<tr><td class="td-strong">${esc(r.id)}</td><td>${r.antecedents.map(esc).join(" ∧ ")}</td><td>${esc(r.consequent)}</td><td class="num">${num(r.cf, 2)}</td></tr>`).join("");
  $("#view").innerHTML = `<div class="fade-in">
    <div class="split">
      <div class="panel sticky-panel">
        <div class="panel-head"><div><h2>医疗症状混合诊断</h2><p>规则演绎 + 贝叶斯网络 + D-S 证据理论</p></div>${tag("S 层", "teal")}</div>
        <div class="form-row"><label>选择症状（可多选）</label><div class="checkbox-grid" id="symptomBox">${checkboxes}</div></div>
        <div class="preset-row"><button class="chip-button" data-preset="发热,咳嗽">发热 + 咳嗽</button><button class="chip-button" data-preset="胸痛,气短">胸痛 + 气短</button><button class="chip-button" data-preset="乏力,咳嗽">乏力 + 咳嗽</button></div>
        <div class="btn-row mt-18"><button class="btn btn-primary" id="medicalRun">运行混合推理</button><button class="btn btn-secondary" id="medicalClear">清空</button></div>
        <div class="callout mt-18"><strong>混合流水线：</strong>规则锁定候选 → 贝叶斯给出后验 → D-S 融合两个证据源 → 输出 Bel/Pl 区间、冲突系数 K 与可追溯证明路径。</div>
        <div class="note-strip mt-12"><strong>可信提示：</strong>冲突 K 越高，说明规则与概率证据越不一致；此时不应只取一个 top 结论，而应查看区间并人工复核。</div>
      </div>
      <div id="medicalResult" class="panel">${loading()}</div>
    </div>
    <section class="section">${sectionHead("KNOWLEDGE", "规则库", "六种症状、四类疾病、五条规则")}<div class="panel"><div class="table-wrap"><table><thead><tr><th>规则</th><th>前件</th><th>结论</th><th class="num">CF</th></tr></thead><tbody>${rules}</tbody></table></div></div></section>
    <div class="callout amber mt-12"><strong>声明：</strong>${esc(meta.disclaimer)}</div>
  </div>`;
  $("#medicalRun").addEventListener("click", () => runMedical());
  $("#medicalClear").addEventListener("click", () => {
    $$("#symptomBox input").forEach((el) => { el.checked = false; });
    $("#medicalResult").innerHTML = `<div class="loading-card"><p>请选择至少一个症状。</p></div>`;
  });
  $$("[data-preset]").forEach((btn) => btn.addEventListener("click", () => {
    const values = btn.dataset.preset.split(",");
    $$("#symptomBox input").forEach((el) => { el.checked = values.includes(el.value); });
    runMedical();
  }));
  await runMedical();
}

async function runMedical() {
  const box = $("#medicalResult");
  const symptoms = $$("#symptomBox input:checked").map((el) => el.value);
  if (!symptoms.length) { toast("请至少选择一个症状。", true); return; }
  box.innerHTML = loading();
  try {
    const r = await apiPost("/api/medical/diagnose", { symptoms });
    box.innerHTML = medicalResultHtml(r);
  } catch (e) {
    box.innerHTML = `<div class="callout red">${esc(e.message)}</div>`;
    toast(e.message, true);
  }
}

function medicalResultHtml(r) {
  const per = Object.entries(r.per_disease || {});
  const postRows = per.map(([name, v]) => ({ label: name, value: 100 * v.bayes_post, display: pct(100 * v.bayes_post) }));
  const dsRows = per.map(([name, v]) => ({ label: name, value: 100 * v.fused_belief, display: pct(100 * v.fused_belief), cls: "violet" }));
  const proof = Object.entries(r.proof || {}).map(([d, items]) => `<div class="trace-item"><strong>${esc(d)}</strong><p>${(items[1] || []).map(esc).join(" → ")}</p></div>`).join("");
  const ruleDetails = (r.rule_details || []).map((x) => `<span class="tag blue">${esc(x.id)}: ${x.antecedents.map(esc).join("+")} → ${esc(x.consequent)} (${num(x.cf, 2)})</span>`).join(" ");
  const top = Number(r.top_credibility || 0);
  const conflict = Number(r.conflict_K || 0);
  const tone = r.conflict_level === "高" ? "amber" : r.conflict_level === "中" ? "amber" : "teal";
  const message = r.conflict_level === "高"
    ? "规则证据与贝叶斯证据冲突较大，建议查看各疾病区间并人工复核。"
    : r.conflict_level === "中"
      ? "两路证据存在一定分歧，结论可参考区间，不宜只看单一 top 值。"
      : "两路证据较一致，结论相对稳定。";
  return `
    <div class="result-hero">
      <div><div class="result-label">辅助诊断结论</div><div class="result-value">${esc(r.top_disease)}</div><div class="result-badges">${tag(`综合可信度 ${pct(100 * top)}`, "green")}${tag(`Bel/Pl [${num(100 * r.top_interval[0])}, ${num(100 * r.top_interval[1])}]`, "violet")}${tag(`冲突 K=${num(conflict, 3)}`, tone === "amber" ? "amber" : "teal")}</div></div>
      <div class="result-score"><strong>${pct(100 * top)}</strong><span>综合可信度</span></div>
    </div>
    <div class="metric-strip">
      <div class="metric-mini"><span>触发规则</span><strong>${(r.rule_trace || []).join(" / ") || "无"}</strong></div>
      <div class="metric-mini"><span>后验最高</span><strong>${pct(100 * Math.max(...per.map(([, v]) => v.bayes_post)))}</strong></div>
      <div class="metric-mini"><span>D-S 最高</span><strong>${pct(100 * Math.max(...per.map(([, v]) => v.fused_belief)))}</strong></div>
      <div class="metric-mini"><span>冲突等级</span><strong>${esc(r.conflict_level || "—")}</strong></div>
    </div>
    <div class="callout ${tone} mt-12"><strong>可信提示：</strong>${esc(message)}</div>
    <div class="grid-2 mt-18">
      <div><h3 class="panel-head" style="margin-bottom:10px">贝叶斯后验</h3>${barChart(postRows)}</div>
      <div><h3 class="panel-head" style="margin-bottom:10px">D-S 合成信任</h3>${barChart(dsRows)}</div>
    </div>
    <div class="grid-2 mt-18">
      <div><h3 class="panel-head" style="margin-bottom:8px">规则与证据</h3><div class="tag-row">${ruleDetails || `<span class="muted">没有规则命中</span>`}</div><div class="trace mt-12">${proof || `<p class="muted">没有可展示的证明路径。</p>`}</div></div>
      <div><h3 class="panel-head" style="margin-bottom:8px">逐疾病可信度</h3><div class="table-wrap"><table><thead><tr><th>疾病</th><th class="num">规则 CF</th><th class="num">贝叶斯</th><th class="num">Bel</th><th class="num">Pl</th></tr></thead><tbody>${per.map(([name, v]) => `<tr><td class="td-strong">${esc(name)}</td><td class="num">${num(v.rule_cf, 2)}</td><td class="num">${pct(100 * v.bayes_post)}</td><td class="num">${pct(100 * v.fused_belief)}</td><td class="num">${pct(100 * v.fused_plausibility)}</td></tr>`).join("")}</tbody></table></div></div>
    </div>
    <div class="note-strip mt-12"><strong>说明：</strong>${esc(r.disclaimer || "")}</div>`;
}

// ---------------------------------------------------------------------------
// KG search
// ---------------------------------------------------------------------------
async function renderKG(params) {
  const data = await apiGet("/api/kg/questions");
  state.kg = data;
  const selected = params.get("q") || "q29";
  const algo = params.get("algo") || "hybrid";
  const groups = ["test", "val", "train"].map((split) => {
    const rows = data.questions.filter((q) => q.split === split);
    if (!rows.length) return "";
    return `<optgroup label="${split === "test" ? "测试集" : split === "val" ? "验证集" : "训练集"}">${rows.map((q) => `<option value="${esc(q.id)}" ${q.id === selected ? "selected" : ""}>${esc(q.id)} · ${esc(q.text.slice(0, 44))}${q.text.length > 44 ? "…" : ""}</option>`).join("")}</optgroup>`;
  }).join("");
  const algoOptions = [
    ["bfs", "BFS（盲目搜索）"],
    ["astar_hand", "A* + 手工启发"],
    ["astar_ga", "A* + GA 优化"],
    ["mcts", "MCTS（300 次模拟）"],
    ["hybrid", "混合架构（推荐）"],
    ["hybrid_halluc", "混合 + 5% 幻觉（压力测试）"],
  ].map(([v, l]) => `<option value="${v}" ${v === algo ? "selected" : ""}>${esc(l)}</option>`).join("");
  const ds = data.metadata.dataset;
  const comparison = data.metadata.comparison;
  $("#view").innerHTML = `<div class="fade-in">
    <div class="split">
      <div class="panel sticky-panel">
        <div class="panel-head"><div><h2>AI 学术图谱多跳问答</h2><p>把 2–4 跳问答建模为状态空间搜索</p></div>${tag("S 层", "teal")}</div>
        <div class="form-row"><label for="kgQuestion">选择问题</label><select id="kgQuestion">${groups}</select></div>
        <div class="form-row"><label for="kgAlgo">搜索算法</label><select id="kgAlgo">${algoOptions}</select></div>
        <div class="btn-row"><button class="btn btn-primary" id="kgRun">运行搜索</button><button class="btn btn-secondary" id="kgExplainToggle">显示检索说明</button></div>
        <div class="callout mt-18"><strong>知识图谱：</strong>${ds.entities} 个实体、${ds.triples} 条三元组、10 类关系；测试集 ${data.metadata.splits.test} 题、验证集 ${data.metadata.splits.val} 题、训练集 ${data.metadata.splits.train} 题。</div>
        <div class="note-strip mt-12"><strong>LLM 的边界：</strong>它只做动作合法性校验、路径打分和自然语言解释，不直接输出答案；5% 的幻觉率就足以让搜索失败，所以系统把 LLM 当作“软证据”。</div>
        <div id="kgLegend" class="mt-12"></div>
      </div>
      <div id="kgResult" class="panel">${loading()}</div>
    </div>
    <section class="section">${sectionHead("COMPARISON", "测试集主结果", "8 道留出题，2–4 跳")}<div class="panel"><div class="grid-2"><div>${barChart(comparison.map((r) => ({ label: r.label, value: r.avg_expanded, display: `${num(r.avg_expanded, 1)}`, cls: r.key === "Hybrid" ? "" : "gray" })), "", 100)}</div><div>${table(["算法", "准确率", "平均扩展", "冗余率", "耗时 ms"], comparison.map((r) => [`<span class="td-strong">${esc(r.label)}</span>`, `${num(r.accuracy, 1)}%`, num(r.avg_expanded, 2), `${num(r.avg_redundant, 1)}%`, num(r.avg_time_ms, 3)]))}</div></div><div class="legend"><span><i style="background:#2563eb"></i>平均扩展节点（越少越好）</span><span class="muted">BFS 66.4 → 混合架构 4.5，下降 93.2%；准确率保持 100%。</span></div></div></section>
  </div>`;
  $("#kgRun").addEventListener("click", () => runKG());
  $("#kgExplainToggle").addEventListener("click", () => {
    const el = $("#kgLegend");
    el.innerHTML = el.innerHTML ? "" : `<div class="callout violet"><strong>为什么要搜索：</strong>多跳问题每一步都有多个候选实体。BFS 保证最短路但会展开同层节点；A* 用启发函数排序；GA 优化启发权重；LLM 与专家规则只对节点/动作做评估，最后仍由搜索找到满足约束的路径。</div>`;
  });
  await runKG();
}

async function runKG() {
  const box = $("#kgResult");
  const qid = $("#kgQuestion")?.value;
  const algo = $("#kgAlgo")?.value;
  if (!qid) return;
  box.innerHTML = loading();
  try {
    const r = await apiPost("/api/kg/search", { qid, algo });
    box.innerHTML = kgResultHtml(r);
  } catch (e) {
    box.innerHTML = `<div class="callout red">${esc(e.message)}</div>`;
    toast(e.message, true);
  }
}

function kgResultHtml(r) {
  const path = (r.path || []).map((node, i) => `${i ? `<span class="path-rel">— ${esc(r.relations[i - 1] || "")} →</span>` : ""}<span class="path-node ${i === 0 ? "start" : i === r.path.length - 1 ? "target" : ""}">${esc(node)}</span>`).join("");
  const trace = (r.trace || []).slice(0, 12).map((t) => `<div class="trace-item"><strong>#${esc(t.id)} ${esc(t.name)}</strong><p>深度 ${esc(t.depth)}${t.action ? ` · ${esc(t.action)}` : ""} · ${esc(t.status)}</p></div>`).join("");
  const compRows = (r.comparison || []).map((x) => `<tr class="${x.key === r.algorithm ? "highlight" : ""}"><td class="td-strong">${esc(x.label)}</td><td class="num">${num(x.accuracy, 1)}%</td><td class="num">${num(x.avg_expanded, 2)}</td><td class="num">${num(x.avg_redundant, 1)}%</td><td class="num">${num(x.avg_time_ms, 3)}</td></tr>`).join("");
  const okTag = r.correct ? tag("答案正确", "green") : tag("答案未命中", "red");
  const llmTag = r.llm_calls ? tag(`LLM 调用 ${r.llm_calls} 次 · 拒绝 ${r.llm_rejects}`, "violet") : "";
  return `
    <div class="result-hero">
      <div><div class="result-label">${esc(r.question.id)} · ${esc(r.question.hops)} 跳 · ${esc(r.question.split)}</div><div class="result-value">${esc(r.answer || "未找到答案")}</div><div class="result-badges">${okTag}${tag(`标准答案 ${esc(r.gold)}`, "gray")}${tag(`算法 ${esc(r.algorithm)}`, "blue")}${tag(`${num(r.time_ms, 2)} ms`, "gray")}</div></div>
      <div class="result-score"><strong>${num(r.redundant_ratio, 1)}%</strong><span>冗余路径占比</span></div>
    </div>
    <div class="metric-strip">
      <div class="metric-mini"><span>扩展节点</span><strong>${r.expanded}</strong></div>
      <div class="metric-mini"><span>生成节点</span><strong>${r.generated}</strong></div>
      <div class="metric-mini"><span>推理步数</span><strong>${r.steps}</strong></div>
      <div class="metric-mini"><span>LLM 调用</span><strong>${r.llm_calls}</strong></div>
    </div>
    <div class="callout teal mt-12"><strong>问题：</strong>${esc(r.question.text)}</div>
    <div class="mt-18"><h3 class="panel-head" style="margin-bottom:10px">搜索路径</h3><div class="path-chain">${path || `<span class="muted">没有找到完整路径。</span>`}</div>${r.explanation ? `<div class="callout mt-12"><strong>路径解释：</strong>${esc(r.explanation)}</div>` : ""}</div>
    <div class="grid-2 mt-18">
      <div><h3 class="panel-head" style="margin-bottom:10px">搜索轨迹（前 12 个节点）</h3><div class="trace">${trace || `<p class="muted">没有保留轨迹。</p>`}</div></div>
      <div><h3 class="panel-head" style="margin-bottom:10px">标准路径</h3><div class="path-chain">${(r.gold_path || []).map((n, i) => `${i ? `<span class="path-rel">→</span>` : ""}<span class="path-node">${esc(n)}</span>`).join("")}</div><div class="tag-row mt-6">${llmTag}${r.expert_rejects ? tag(`专家拒绝 ${r.expert_rejects}`, "amber") : ""}</div><div class="note-strip mt-12"><strong>观察：</strong>${esc(r.algorithm === "hybrid_halluc" ? "5% 幻觉下，LLM 的错误拒绝会直接切断正确路径。" : "启发式让“关系对、类型对”的分支优先，扩展节点显著减少。")}</div></div>
    </div>
    <div class="mt-18"><h3 class="panel-head" style="margin-bottom:10px">算法对比</h3><div class="table-wrap"><table><thead><tr><th>算法</th><th class="num">准确率</th><th class="num">平均扩展</th><th class="num">冗余率</th><th class="num">耗时 ms</th></tr></thead><tbody>${compRows}</tbody></table></div></div>`;
}

// ---------------------------------------------------------------------------
// Few-shot
// ---------------------------------------------------------------------------
async function renderFewshot() {
  const data = await apiGet("/api/fewshot/summary");
  state.fewshot = data;
  const main = data.main;
  const ours = main.find((r) => r.method.includes("Ours")) || {};
  const proto = main.find((r) => r.method.includes("ProtoNet")) || {};
  const bar5 = main.filter((r) => r.shot_5_mean != null).map((r) => ({
    label: r.method.replace("ResNet12 (CE) + ProtoNet", "ProtoNet").replace("Ours (CE+Align + DC + APU)", "Ours"),
    value: r.shot_5_mean,
    display: pct(r.shot_5_mean),
    cls: r.method.includes("Ours") ? "" : r.method.includes("MAML") ? "amber" : "gray",
  }));
  const bar1 = main.filter((r) => r.shot_1_mean != null).map((r) => ({
    label: r.method.replace("ResNet12 (CE) + ProtoNet", "ProtoNet").replace("Ours (CE+Align + DC + APU)", "Ours"),
    value: r.shot_1_mean,
    display: pct(r.shot_1_mean),
    cls: r.method.includes("Ours") ? "" : "gray",
  }));
  const mainRows = main.map((r) => [`<span class="td-strong">${esc(r.method)}</span>`, esc(r.backbone), pct(r.shot_5_mean), r.shot_1_mean != null ? pct(r.shot_1_mean) : "—", num(r.params_m, 2), num(r.ms_per_episode, 1)]);
  const ablationRows = data.ablation.map((r) => [`<span class="td-strong">${esc(r.method)}</span>`, pct(r.shot_5_mean), pct(r.shot_1_mean), num(r.ms_per_episode, 1)]);
  const apu = data.hyperparam.apu_iters_sweep;
  const apuRows = apu.values.map((v, i) => ({ label: `APU T=${v}`, value: apu["5shot"].mean[i], display: pct(apu["5shot"].mean[i]), cls: "violet" }));
  $("#view").innerHTML = `<div class="fade-in">
    <div class="kpi-grid">
      ${kpi("5-way 5-shot", pct(ours.shot_5_mean), "本文方案 · mini-ImageNet")}
      ${kpi("5-way 1-shot", pct(ours.shot_1_mean), `ProtoNet ${pct(proto.shot_1_mean)}，+4.68`) }
      ${kpi("APU 1-shot 增益", "+6.53", "只用 APU 时 59.04 → 65.57", "inverse")}
      ${kpi("单任务耗时", `${num(ours.ms_per_episode, 1)} ms`, "测试阶段无需反向传播")}
    </div>
    <section class="section">${sectionHead("MAIN", "主对比：精度与速度的平衡", "mini-ImageNet，600 个测试任务")}<div class="panel"><div class="grid-2"><div>${barChart(bar5)}<div class="legend"><span><i style="background:#2563eb"></i>5-way 5-shot 准确率</span></div></div><div>${barChart(bar1)}<div class="legend"><span><i style="background:#2563eb"></i>5-way 1-shot 准确率</span></div></div></div><div class="mt-18">${table(["方法", "主干", "5-shot", "1-shot", "参数 M", "耗时 ms"], mainRows)}</div><div class="callout teal mt-12"><strong>结论：</strong>两阶段方案在 5-shot 与 1-shot 上均优于或持平对比方法；它的代价是 47.19 ms 的推理耗时，仍明显低于需要测试期微调的 Baseline（85.61 ms）与 FOMAML（160.36 ms）。</div></div></section>
    <section class="section">${sectionHead("ABLATION", "消融：APU 是主要贡献，DC 可能负迁移", "6 组控制变量")}<div class="panel"><div class="grid-2"><div>${table(["配置", "5-shot", "1-shot", "耗时 ms"], ablationRows)}</div><div>${barChart(ablationRows.map((r, i) => ({ label: r[0].replace(/<[^>]+>/g, "").replace("ResNet12 (CE+Align) + ", ""), value: data.ablation[i].shot_1_mean || 0, display: pct(data.ablation[i].shot_1_mean), cls: i === 4 ? "" : "gray" })))}<div class="legend"><span><i style="background:#2563eb"></i>5-way 1-shot 准确率</span></div></div></div><div class="callout amber mt-12"><strong>可信边界：</strong>等权 DC 在语义跨度较大时会把新类原型拉偏（5-shot 74.70% → 73.20%）；APU 则利用当前查询分布更新原型，1-shot 提升 6.53 个百分点。校准不是“加上就更好”，要看它是否匹配当前任务分布。</div></div></section>
    <section class="section">${sectionHead("DISTRIBUTION", "特征空间：原型偏移与校准", "同一 5-way 5-shot 任务")}<div class="grid-2"><div class="panel"><h3 style="margin-bottom:10px">APU 迭代轮数</h3>${barChart(apuRows)}<div class="legend"><span><i style="background:#7c3aed"></i>5-way 5-shot 准确率</span></div><div class="note-strip mt-12"><strong>观察：</strong>T=0→5，5-shot 从 73.51% 升到 76.73%，前 1 次迭代贡献接近一半涨幅。</div></div><div>${imageCard(data.figures.tsne, "t-SNE：左为原始特征空间，右为校准 + APU 空间（圆点=查询，三角=支持，星=原型）")}</div></div></section>
    <section class="section">${sectionHead("BOUNDARY", "方法边界", "论文的“问题与改进”会继续讨论")}<div class="panel">${(data.key_findings || []).map((f, i) => `<div class="finding"><span class="num">${String(i + 1).padStart(2, "0")}</span><p>${esc(f)}</p></div>`).join("")}<div class="note-strip mt-12"><strong>实验协议：</strong>${esc(data.protocol)}</div></div></section>
  </div>`;
}

// ---------------------------------------------------------------------------
// Low-resource RAG
// ---------------------------------------------------------------------------
async function renderRag(params) {
  const [summary, caseData] = await Promise.all([apiGet("/api/rag/summary"), apiGet("/api/rag/cases")]);
  state.rag = { summary, cases: caseData.cases };
  const qid = params.get("qid") || "q0006";
  state.ragSystem = "cross";
  state.ragEnglish = params.get("en") === "1";
  $("#view").innerHTML = `<div class="fade-in">
    <div class="kpi-grid">
      ${kpi("原生 LLM", pct(summary.metrics.native), "无检索证据", "danger")}
      ${kpi("跨语言 RAG", pct(summary.metrics.cross), "English 证据", "warn")}
      ${kpi("单语 RAG", pct(summary.metrics.mono), "Swahili 证据")}
      ${kpi("English 上界", pct(summary.metrics.upper), "同一模型，移除语言障碍", "inverse")}
    </div>
    <div class="callout amber mt-18"><strong>核心矛盾：</strong>跨语言检索 Recall@5 已经达到 ${pct(100 * summary.metrics.retrieval.cross_lingual["recall@5"], 1)}，但跨语言 RAG 的端到端准确率只有 ${pct(summary.metrics.cross)}；同一模型在 English 上界达到 ${pct(summary.metrics.upper)}。这说明主要瓶颈不在“找不找得到”，而在“找到后能不能读懂并用对”。</div>
    <section class="section">${sectionHead("CASE", "逐题诊断", "141 道测试题，可按题查看检索证据与四个系统的选择")}
      <div class="panel"><div class="form-row"><label for="ragCase">选择题目</label><select id="ragCase">${state.rag.cases.map((c) => `<option value="${esc(c.id)}" ${c.id === qid ? "selected" : ""}>${esc(c.id)} · ${esc(c.case_type === "cross_correct" ? "跨语言答对" : c.case_type === "retrieved_but_wrong" ? "检索命中但答错" : "检索未命中")} · ${esc(c.question.slice(0, 38))}${c.question.length > 38 ? "…" : ""}</option>`).join("")}</select></div><div id="ragCaseBox">${loading()}</div></div>
    </section>
    <section class="section">${sectionHead("OVERALL", "整体指标", "测试集 141 题，按文章切分避免泄漏")}<div class="panel"><div class="grid-2"><div><h3 style="margin-bottom:10px">端到端准确率</h3>${barChart([
      { label: "原生 LLM", value: summary.metrics.native, display: pct(summary.metrics.native), cls: "red" },
      { label: "跨语言 RAG", value: summary.metrics.cross, display: pct(summary.metrics.cross), cls: "amber" },
      { label: "单语 RAG", value: summary.metrics.mono, display: pct(summary.metrics.mono), cls: "gray" },
      { label: "English 上界", value: summary.metrics.upper, display: pct(summary.metrics.upper), cls: "violet" },
    ])}</div><div><h3 style="margin-bottom:10px">检索召回</h3>${barChart([
      { label: "跨语言 R@1", value: 100 * summary.metrics.retrieval.cross_lingual["recall@1"], display: pct(100 * summary.metrics.retrieval.cross_lingual["recall@1"]) },
      { label: "跨语言 R@5", value: 100 * summary.metrics.retrieval.cross_lingual["recall@5"], display: pct(100 * summary.metrics.retrieval.cross_lingual["recall@5"]) },
      { label: "单语 R@1", value: 100 * summary.metrics.retrieval.monolingual["recall@1"], display: pct(100 * summary.metrics.retrieval.monolingual["recall@1"]), cls: "teal" },
      { label: "单语 R@5", value: 100 * summary.metrics.retrieval.monolingual["recall@5"], display: pct(100 * summary.metrics.retrieval.monolingual["recall@5"]), cls: "teal" },
    ])}</div></div><div class="grid-2 mt-18"><div class="callout violet"><strong>重排：</strong>对角对比重排训练后，测试集 R@1 仍为 ${pct(100 * summary.metrics.rerank["recall@1"])}、R@5 仍为 ${pct(100 * summary.metrics.rerank["recall@5"])}，没有可观察增益。</div><div class="callout red"><strong>事实校验：</strong>选项—证据支持度无法稳定区分对错；验证集最优阈值是 0（不修正），argmax 支持度准确率仅 ${pct(100 * summary.metrics.fact.argmax_cross_accuracy)}，低于跨语言 RAG 的 ${pct(100 * summary.metrics.fact.aya_cross_accuracy)}。</div></div></div></section>
    <section class="section">${sectionHead("FINDINGS", "关键发现", "低资源 RAG 的诊断结果")}<div class="panel">${(summary.key_findings || []).map((f, i) => `<div class="finding"><span class="num">${String(i + 1).padStart(2, "0")}</span><p>${esc(f)}</p></div>`).join("")}</div></section>
  </div>`;
  $("#ragCase").addEventListener("change", async (e) => {
    await loadRagCase(e.target.value);
  });
  await loadRagCase(qid);
}

async function loadRagCase(qid) {
  const box = $("#ragCaseBox");
  box.innerHTML = loading();
  try {
    const data = await apiGet(`/api/rag/case/${encodeURIComponent(qid)}`);
    state.ragCase = data;
    renderRagCase();
  } catch (e) {
    box.innerHTML = `<div class="callout red">${esc(e.message)}</div>`;
    toast(e.message, true);
  }
}

function renderRagCase() {
  const box = $("#ragCaseBox");
  const data = state.ragCase;
  if (!data) return;
  const selected = state.ragSystem;
  const sys = data.systems.find((s) => s.key === selected) || data.systems[1];
  const options = (state.ragEnglish ? data.options_en : data.options_sw).map((opt, i) => {
    const letter = "ABCD"[i];
    const isGold = i === data.gold_index;
    const isPred = sys.pred === letter;
    return `<div class="option-row ${isGold ? "correct" : ""} ${isPred ? "pred" : ""}"><span class="option-letter">${letter}</span><span class="option-text">${esc(opt)}</span>${isGold ? tag("gold", "green") : ""}${isPred ? tag("pred", "amber") : ""}</div>`;
  }).join("");
  const tabs = data.systems.map((s) => `<button class="tab ${s.key === selected ? "active" : ""}" data-system="${esc(s.key)}"><span class="dot"></span>${esc(s.label)}</button>`).join("");
  const evidence = selected === "cross" ? data.top5_cross : selected === "mono" ? data.top5_mono : [];
  const evidenceHtml = evidence.length ? evidence.map((d) => `<div class="evidence-card ${d.is_gold ? "gold" : ""}"><div class="evidence-head"><span class="evidence-title">#${d.rank} ${esc(d.title)}</span><span class="tag ${d.is_gold ? "green" : "gray"}">${d.is_gold ? "金标准" : `score ${num(d.score, 3)}`}</span></div><div class="evidence-text">${esc(d.text)}</div><div class="evidence-foot"><span>${esc(d.link)}</span><button class="link-button" data-expand>展开</button></div></div>`).join("") : `<div class="callout">${selected === "native" ? "原生 LLM 只接收问题与四个选项，不接收任何检索证据。" : "English 上界使用 English 问题、English 选项和 English 证据，不经过 Swahili 检索。"}</div>`;
  const diagnosisTone = data.bucket === "cross_correct" ? "teal" : data.bucket === "retrieval_miss" ? "red" : "amber";
  box.innerHTML = `
    <div class="grid-2">
      <div><div class="panel-head"><h3>${esc(data.id)} · ${esc(data.question_sw)}</h3><button class="btn btn-sm btn-secondary" id="ragEnglishToggle">${state.ragEnglish ? "显示 Swahili 题面" : "显示 English 对照"}</button></div>
        <div class="option-list">${options}</div>
        ${state.ragEnglish ? `<div class="note-strip mt-12"><strong>对照：</strong>${esc(data.question_en)}</div>` : ""}
      </div>
      <div><div class="panel-head"><h3>四个系统的选择</h3>${tag(`gold ${data.gold}`, "green")}</div><div class="tab-row">${tabs}</div>
        <div class="result-hero"><div><div class="result-label">${esc(sys.label)}</div><div class="result-value">${esc(sys.pred)}</div><div class="result-badges">${sys.correct ? tag("正确", "green") : tag("错误", "red")}${tag(`证据：${sys.evidence}`, "gray")}${tag(`gold ${data.gold}`, "gray")}</div></div><div class="result-score"><strong>${sys.correct ? "✓" : "✗"}</strong><span>${num(sys.elapsed, 2)} s</span></div></div>
        <div class="callout ${diagnosisTone} mt-12"><strong>诊断：</strong>${esc(data.diagnosis)}</div>
        <div class="metric-strip"><div class="metric-mini"><span>金标准排名</span><strong>${data.gold_rank ?? "—"}</strong></div><div class="metric-mini"><span>Top-5 命中</span><strong>${data.gold_in_top5 ? "是" : "否"}</strong></div><div class="metric-mini"><span>跨语言</span><strong>${data.systems.find((s) => s.key === "cross").correct ? "✓" : "✗"}</strong></div><div class="metric-mini"><span>English 上界</span><strong>${data.systems.find((s) => s.key === "upper").correct ? "✓" : "✗"}</strong></div></div>
      </div>
    </div>
    <div class="mt-18"><h3 class="panel-head" style="margin-bottom:10px">检索证据 Top-5</h3><div class="evidence-list">${evidenceHtml}</div></div>`;
  $$("#ragCaseBox [data-system]").forEach((btn) => btn.addEventListener("click", () => {
    state.ragSystem = btn.dataset.system;
    renderRagCase();
  }));
  $("#ragEnglishToggle").addEventListener("click", () => {
    state.ragEnglish = !state.ragEnglish;
    renderRagCase();
  });
  $$("#ragCaseBox [data-expand]").forEach((btn) => btn.addEventListener("click", () => {
    const text = btn.closest(".evidence-card").querySelector(".evidence-text");
    text.classList.toggle("open");
    btn.textContent = text.classList.contains("open") ? "收起" : "展开";
  }));
}

// ---------------------------------------------------------------------------
// About
// ---------------------------------------------------------------------------
async function renderAbout() {
  $("#view").innerHTML = `<div class="fade-in">
    <div class="about-hero">
      <p class="section-kicker">ABOUT KSCV-TRUST</p>
      <h2>把“可信”拆成四件可验证的事</h2>
      <p>KSCV-Trust 是一个面向资源受限场景的可信知识增强推理平台。它把课程前期五组实验组织成 Knowledge、Search & Reasoning、Calibration、Verification 四层能力，用一个本地 Web 工作台统一呈现。系统默认使用内置实验结果回放，保证演示稳定；知识图谱问答、故障诊断与医疗混合推理为实时计算。</p>
      <div class="tag-row mt-12">${tag("K 知识表示", "blue")}${tag("S 搜索与推理", "teal")}${tag("C 表征校准", "amber")}${tag("V 检索与校验", "violet")}</div>
    </div>
    <div class="about-grid mt-18">
      <div class="panel"><div class="panel-head"><div><h2>系统组成</h2><p>五个模块，一条推理链路</p></div>${tag("v1.0", "gray")}</div>
        <ul class="check-list">
          <li><strong>K 层：</strong>自动驾驶感知故障诊断（规则 + 依赖图谱）。</li>
          <li><strong>S 层：</strong>医疗混合诊断（规则 / 贝叶斯 / D-S）、AI 学术图谱多跳问答（BFS / A* / MCTS / GA / LLM / 专家规则）。</li>
          <li><strong>C 层：</strong>小样本图像分类（ResNet12 + CalUnit + APU）。</li>
          <li><strong>V 层：</strong>低资源语言对比式 RAG（bge-m3 / 对比重排 / 事实校验）。</li>
        </ul>
        <div class="divider"></div>
        <dl class="kv">
          <dt>后端</dt><dd>Python 3.10+ 标准库 HTTP 服务；numpy 仅用于图谱搜索</dd>
          <dt>前端</dt><dd>原生 HTML / CSS / JavaScript，无构建步骤</dd>
          <dt>启动</dt><dd><span class="mono">python app.py</span>，打开 <span class="mono">http://127.0.0.1:8000</span></dd>
          <dt>作者</dt><dd>吴浩骏 · 202425310717 · 24 计算机科学与技术 7 班</dd>
          <dt>课程</dt><dd>2026 秋《人工智能》期末课程论文</dd>
        </dl>
        <div class="callout teal mt-12"><strong>GitHub：</strong><a href="${esc(GITHUB_URL)}" target="_blank" rel="noopener">${esc(GITHUB_URL)}</a></div>
      </div>
      <div class="panel"><div class="panel-head"><div><h2>数据与边界</h2><p>可复现，但不把演示说成生产系统</p></div>${tag("声明", "amber")}</div>
        <ul class="check-list">
          <li><strong>自动驾驶：</strong>课程自建半合成故障数据，33 条三元组、8 条规则。</li>
          <li><strong>医疗：</strong>模拟知识库与模拟生成数据，仅用于算法演示，不作为临床依据。</li>
          <li><strong>AI 图谱：</strong>147 个实体、369 条三元组、30 道 2–4 跳题，为半合成教学数据。</li>
          <li><strong>小样本：</strong>mini-ImageNet，使用已保存的实验结果与图表，不在前端重新训练。</li>
          <li><strong>低资源：</strong>Belebele Swahili / English，141 道测试题；当前为结果回放与证据诊断。</li>
        </ul>
        <div class="divider"></div>
        <div class="callout amber"><strong>可信性边界：</strong>系统把“准确率”拆成准确、可解释、可校准、可校验四个视角，但并不声称五个模块已经端到端联合训练。它更像一个“可信推理工作台”：把不同来源的证据、区间、路径和失效模式放在同一个界面里，便于比较与复核。</div>
      </div>
    </div>
  </div>`;
  setGithubLinks();
}

// ---------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------
async function router() {
  const { route, params } = parseHash();
  const actual = routeInfo[route] ? route : "overview";
  document.body.classList.toggle("screenshot", params.has("screenshot"));
  setPage(actual);
  const view = $("#view");
  view.innerHTML = loading();
  try {
    if (actual === "overview") await renderOverview();
    else if (actual === "auto") await renderAuto(params);
    else if (actual === "medical") await renderMedical(params);
    else if (actual === "kg") await renderKG(params);
    else if (actual === "fewshot") await renderFewshot();
    else if (actual === "rag") await renderRag(params);
    else if (actual === "about") await renderAbout();
  } catch (e) {
    view.innerHTML = `<div class="callout red"><strong>加载失败：</strong>${esc(e.message)}</div>`;
    toast(e.message, true);
  }
  setGithubLinks();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

window.addEventListener("hashchange", router);
window.addEventListener("DOMContentLoaded", () => {
  if (!location.hash) location.hash = "#/overview";
  router();
});
