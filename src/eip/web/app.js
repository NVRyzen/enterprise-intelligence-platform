/* Enterprise Intelligence — web chat client (no build step, no dependencies).
 * Security: every server-provided string is HTML-escaped before rendering; the JWT lives in
 * sessionStorage (cleared when the tab closes) and is sent only to this origin. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const state = { token: null, me: null, perms: new Set(), results: new Map(), selected: null, pollers: new Map() };

// ------------------------------------------------------------------ utils
function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}
function money(v) {
  const n = Number(v || 0);
  return n === 0 ? "$0" : n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(3)}`;
}
function toast(msg, ms = 3500) {
  const t = $("#toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), ms);
}
function storage(op, key, val) {
  try {
    if (op === "get") return sessionStorage.getItem(key);
    if (op === "set") sessionStorage.setItem(key, val);
    if (op === "del") sessionStorage.removeItem(key);
  } catch { /* storage unavailable: keep in memory only */ }
  return null;
}

async function api(path, { method = "GET", body, form, raw } = {}) {
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  let payload;
  if (form) payload = form;
  else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  const res = await fetch(path, { method, headers, body: payload });
  if (res.status === 401 && state.token) {
    logout("Your session expired — please sign in again.");
    throw new Error("unauthorized");
  }
  const data = raw ? res : await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data && data.detail;
    const msg = typeof d === "string" ? d : d?.message || `Request failed (${res.status})`;
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

// ------------------------------------------------------------------ auth
async function login(username, password) {
  const form = new URLSearchParams({ username, password });
  const res = await fetch("/auth/token", { method: "POST", body: form });
  if (!res.ok) throw new Error("Incorrect username or password");
  const { access_token } = await res.json();
  state.token = access_token;
  storage("set", "eip_token", access_token);
  await boot();
}

function logout(message) {
  state.token = null;
  state.me = null;
  state.results.clear();
  state.pollers.forEach((id) => clearInterval(id));
  state.pollers.clear();
  storage("del", "eip_token");
  $("#login-form").reset();
  for (const id of ["#approvals-list", "#docs-body", "#usage-body"]) $(id).replaceChildren();
  $("#upload-status").textContent = "";
  $("#approval-count").hidden = true;
  $("#messages").replaceChildren($("#chat-empty") || emptyState());
  $("#inspector").innerHTML = '<div class="muted small">Select an answer to see its sources, agents, verification and cost.</div>';
  $("#app-view").hidden = true;
  $("#login-view").hidden = false;
  if (message) $("#login-error").textContent = message;
}

function emptyState() {
  const d = document.createElement("div");
  d.className = "empty";
  d.id = "chat-empty";
  d.innerHTML = "<h2>Ask about your company's knowledge</h2>";
  return d;
}

async function boot() {
  const me = await api("/auth/me");
  state.me = me;
  state.perms = new Set(me.permissions);
  const health = await api("/health").catch(() => null);

  $("#user-label").textContent = `${me.tenant_id} · ${me.roles.join(", ")}`;
  $("#provider-label").textContent = health ? `${health.llm_provider}${health.web_search_enabled ? " · web" : ""}` : "";
  $$("[data-perm]").forEach((el) => (el.hidden = !state.perms.has(el.dataset.perm) && !state.perms.has("admin")));
  $("#login-view").hidden = true;
  $("#app-view").hidden = false;
  $("#login-error").textContent = "";
  selectTab("chat");
  refreshApprovalCount();
  $("#question").focus();
}

// ------------------------------------------------------------------ tabs
function selectTab(name) {
  $$(".tabs [role=tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === name)));
  $$(".tab-panel").forEach((p) => (p.hidden = p.id !== `tab-${name}`));
  if (name === "documents") loadDocuments();
  if (name === "approvals") loadApprovals();
  if (name === "usage") loadUsage();
}

// ------------------------------------------------------------------ chat
function renderAnswer(text, citations) {
  const markers = new Set((citations || []).map((c) => String(c.marker)));
  const inline = (line) =>
    esc(line)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/\[(\d+)\]/g, (m, n) => (markers.has(n) ? `<button class="cite" data-marker="${n}" title="Show source">${n}</button>` : m));
  const out = [];
  let list = null;
  for (const rawLine of String(text || "").split("\n")) {
    const line = rawLine.trimEnd();
    const item = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (item) {
      if (!list) { list = []; }
      list.push(`<li>${inline(item[1])}</li>`);
      continue;
    }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("");
}

function badgesFor(r) {
  const b = [];
  const status = r.status;
  const map = {
    answered: ["ok", "verified"],
    answered_human_approved: ["ok", "human approved"],
    answered_unverified: ["warn", "unverified"],
    withheld: ["bad", "withheld"],
    blocked: ["bad", "blocked by policy"],
    pending_approval: ["warn", "awaiting approval"],
  };
  if (map[status]) b.push(`<span class="badge ${map[status][0]}">${map[status][1]}</span>`);
  const v = r.verification;
  if (v && status !== "blocked") {
    const ca = v.citations?.accuracy, fa = v.faithfulness?.score;
    if (ca != null) b.push(`<span class="badge ${ca >= 0.95 ? "ok" : "warn"}">citations ${Math.round(ca * 100)}%</span>`);
    if (fa != null && v.faithfulness.method !== "abstained") b.push(`<span class="badge ${fa >= 0.9 ? "ok" : "warn"}">faithful ${Math.round(fa * 100)}%</span>`);
  }
  if (r.cached) b.push('<span class="badge ok">cache hit</span>');
  if (r.cost) b.push(`<span class="badge">${money(r.cost.total_cost_usd)}</span>`);
  if (r.route?.tier) b.push(`<span class="badge">${esc(r.route.tier)} model</span>`);
  return b.join("");
}

function addUserMessage(text) {
  $("#chat-empty")?.remove();
  const el = document.createElement("div");
  el.className = "msg user";
  el.textContent = text;
  $("#messages").append(el);
  return el;
}

function addPendingBot() {
  const el = document.createElement("div");
  el.className = "msg bot";
  el.innerHTML = '<div class="typing" aria-label="Thinking"><span></span><span></span><span></span></div> <span class="muted small">planning · retrieving · verifying…</span>';
  $("#messages").append(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

function fillBot(el, r) {
  state.results.set(r.request_id, r);
  el.dataset.rid = r.request_id;
  let body;
  if (r.status === "pending_approval") {
    body = `<div class="answer"><p>This request needs human approval before it can be answered
      (${esc(r.approval_type === "answer_review" ? "the draft answer failed automated verification" : "it accesses sensitive data")}).
      A reviewer has been notified — this message will update automatically.</p></div>`;
    startPolling(el, r.request_id);
  } else {
    body = `<div class="answer">${renderAnswer(r.answer, r.citations)}</div>`;
  }
  el.innerHTML = `${body}<div class="meta">${badgesFor(r)}</div>`;
  selectResult(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
}

function startPolling(el, rid) {
  if (state.pollers.has(rid)) return;
  const id = setInterval(async () => {
    try {
      const r = await api(`/query/${rid}`);
      if (r.status !== "pending_approval") {
        clearInterval(id);
        state.pollers.delete(rid);
        const prev = state.results.get(rid) || {};
        fillBot(el, { ...prev, ...r, cached: false });
        toast("A pending answer was reviewed.");
      }
    } catch { /* keep polling */ }
  }, 4000);
  state.pollers.set(rid, id);
}

async function ask(question) {
  addUserMessage(question);
  const el = addPendingBot();
  const btn = $("#ask-btn");
  btn.disabled = true;
  try {
    const r = await api("/query", { method: "POST", body: { query: question, use_cache: $("#use-cache").checked } });
    fillBot(el, r);
  } catch (e) {
    el.innerHTML = `<div class="answer"><p class="error">${esc(e.message)}</p></div>`;
  } finally {
    btn.disabled = false;
  }
}

function selectResult(el) {
  $$(".msg.bot.selected").forEach((m) => m.classList.remove("selected"));
  el.classList.add("selected");
  const r = state.results.get(el.dataset.rid);
  if (r) renderInspector(r);
}

function renderInspector(r) {
  const parts = [];
  const quoteBy = {};
  (r.citations || []).forEach((c) => ((quoteBy[c.source_id] ||= []).push(c)));

  if (r.status === "blocked") {
    parts.push(`<h3>Blocked</h3><dl class="kv"><dt>Reason</dt><dd>${esc(r.blocked?.reason)}</dd>
      <dt>Rules</dt><dd>${esc((r.blocked?.rules || []).join(", "))}</dd></dl>`);
  }

  if (r.sources?.length) {
    parts.push("<h3>Sources</h3>");
    for (const s of r.sources) {
      const quotes = (quoteBy[s.source_id] || []).map((c) => `<div class="quote">[${c.marker}] “${esc(c.quote)}”</div>`).join("");
      const link = s.url ? `<div class="small"><a href="${esc(s.url)}" target="_blank" rel="noopener noreferrer">${esc(s.url)}</a></div>` : "";
      const sql = s.sql ? `<pre class="sql">${esc(s.sql)}</pre>` : "";
      const note = s.excerpt === "model_summary" ? '<div class="small muted">Web source · excerpt is the model\'s summary</div>' : "";
      parts.push(`<div class="source" data-sid="${esc(s.source_id)}"><span class="sid">${esc(s.source_id)}</span>${esc(s.title)}
        <span class="badge">${esc(s.kind)}</span>${note}${link}${sql}${quotes}</div>`);
    }
  }

  const v = r.verification;
  if (v) {
    const issues = [...(v.citations?.issues || []).map((i) => `[${i.marker}] ${i.problem}`), ...(v.faithfulness?.unsupported || []).map((u) => `unsupported: ${u}`)];
    parts.push(`<h3>Verification</h3><dl class="kv">
      <dt>Passed</dt><dd>${v.passed ? "yes" : "no"}</dd>
      <dt>Citations</dt><dd>${v.citations?.valid ?? 0}/${v.citations?.total ?? 0} valid</dd>
      <dt>Faithfulness</dt><dd>${v.faithfulness?.score ?? "–"} (${esc(v.faithfulness?.method)}, ${v.faithfulness?.total_claims ?? 0} claims)</dd>
      </dl>${issues.length ? `<ul class="issues">${issues.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>` : ""}`);
  }

  if (r.agents?.length) {
    parts.push("<h3>Agents</h3>");
    for (const a of r.agents) {
      const d = a.data || {};
      const extra = [
        d.queries ? `queries: ${d.queries.length}` : "",
        d.row_count != null ? `rows: ${d.row_count}` : "",
        d.web_sources ? `web sources: ${d.web_sources}` : "",
        d.dropped_for_injection ? `dropped (injection): ${d.dropped_for_injection}` : "",
      ].filter(Boolean).join(" · ");
      parts.push(`<div class="agent"><strong>${esc(a.agent)}</strong> ${a.error ? `<span class="badge bad">error</span>` : ""}
        <div class="small muted">${esc(a.error || a.summary || "")}${extra ? ` · ${esc(extra)}` : ""}</div>
        ${d.sql ? `<pre class="sql">${esc(d.sql)}</pre>` : ""}</div>`);
    }
  }

  if (r.action_decisions?.length) {
    parts.push("<h3>Human review</h3>");
    for (const dcs of r.action_decisions) {
      parts.push(`<div class="small">${dcs.approved ? "Approved" : "Rejected"}${dcs.comment ? ` — “${esc(dcs.comment)}”` : ""}</div>`);
    }
  }

  if (r.cost) {
    const rows = Object.entries(r.cost.by_model || {})
      .map(([m, x]) => `<dt>${esc(m)}</dt><dd>${x.calls} call(s) · ${money(x.cost_usd)}</dd>`).join("");
    parts.push(`<h3>Cost</h3><dl class="kv"><dt>Total</dt><dd>${money(r.cost.total_cost_usd)}</dd>${rows}
      ${r.route ? `<dt>Routing</dt><dd>${esc(r.route.tier)} · ${esc(r.route.reason)}</dd>` : ""}</dl>`);
  }
  parts.push(`<h3>Request</h3><div class="small muted">${esc(r.request_id)}</div>`);
  $("#inspector").innerHTML = parts.join("");
}

function flashSource(marker, rid) {
  const r = state.results.get(rid);
  const c = (r?.citations || []).find((x) => String(x.marker) === String(marker));
  if (!c) return;
  const card = $(`#inspector .source[data-sid="${CSS.escape(c.source_id)}"]`);
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "center" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1400);
}

// ------------------------------------------------------------------ documents
async function loadDocuments() {
  const body = $("#docs-body");
  body.innerHTML = '<tr><td colspan="7" class="muted">Loading…</td></tr>';
  try {
    const docs = await api("/documents");
    if (!docs.length) { body.innerHTML = '<tr><td colspan="7" class="muted">No documents you can access.</td></tr>'; return; }
    const canWrite = state.perms.has("documents:write") || state.perms.has("admin");
    const canDelete = state.perms.has("documents:delete") || state.perms.has("admin");
    body.innerHTML = docs.map((d) => {
      const pii = Object.entries(d.pii_detected || {}).map(([k, n]) => `${k}×${n}`).join(", ");
      const actions = [
        canWrite && d.status === "active" ? `<button class="ghost small" data-act="archive" data-id="${esc(d.id)}">Archive</button>` : "",
        canWrite && d.status === "archived" ? `<button class="ghost small" data-act="restore" data-id="${esc(d.id)}">Restore</button>` : "",
        canDelete ? `<button class="ghost small" data-act="delete" data-id="${esc(d.id)}">Delete</button>` : "",
      ].join(" ");
      return `<tr><td title="${esc(d.source)}">${esc(d.title)}${d.version > 1 ? ` <span class="badge">v${d.version}</span>` : ""}</td>
        <td><span class="status ${esc(d.status)}">${esc(d.status)}</span>${d.error ? ` <span class="small muted">${esc(d.error)}</span>` : ""}</td>
        <td>${esc(d.classification)}</td><td>${esc(d.department || "—")}</td><td>${esc((d.tags || []).join(", ") || "—")}</td>
        <td>${pii ? `<span class="badge warn">${esc(pii)} (redacted)</span>` : "—"}</td><td>${actions}</td></tr>`;
    }).join("");
  } catch (e) {
    body.innerHTML = `<tr><td colspan="7" class="error">${esc(e.message)}</td></tr>`;
  }
}

async function docAction(act, id) {
  if (act === "delete" && !docAction.confirmed?.has(id)) {
    (docAction.confirmed ||= new Set()).add(id);
    toast("Click Delete again to permanently delete this document.");
    setTimeout(() => docAction.confirmed.delete(id), 5000);
    return;
  }
  try {
    if (act === "delete") await api(`/documents/${id}`, { method: "DELETE" });
    else await api(`/documents/${id}/${act}`, { method: "POST", body: {} });
    toast(`Document ${act}d.`);
    loadDocuments();
  } catch (e) { toast(e.message); }
}

async function upload(formEl) {
  const status = $("#upload-status");
  const fd = new FormData(formEl);
  for (const k of ["title", "department", "tags"]) if (!fd.get(k)) fd.delete(k);
  status.textContent = "Uploading…";
  try {
    const r = await api("/documents", { method: "POST", form: fd });
    status.textContent = "Ingesting (chunking, PII scan, embedding)…";
    formEl.reset();
    for (let i = 0; i < 60; i++) {
      await new Promise((res) => setTimeout(res, 1000));
      const d = await api(`/documents/${r.document_id}`);
      if (d.status === "active" || d.status === "failed") {
        status.textContent = d.status === "active" ? "Ready — it's now searchable." : `Failed: ${d.error}`;
        break;
      }
    }
    loadDocuments();
  } catch (e) { status.textContent = e.message; }
}

// ------------------------------------------------------------------ approvals
async function refreshApprovalCount() {
  if (!(state.perms.has("approvals:review") || state.perms.has("admin"))) return;
  try {
    const items = await api("/approvals");
    const pill = $("#approval-count");
    pill.textContent = items.length;
    pill.hidden = items.length === 0;
  } catch { /* ignore */ }
}

async function loadApprovals() {
  const list = $("#approvals-list");
  list.innerHTML = '<p class="muted">Loading…</p>';
  try {
    const items = await api("/approvals");
    refreshApprovalCount();
    if (!items.length) { list.innerHTML = '<p class="muted">Nothing waiting for review.</p>'; return; }
    list.innerHTML = items.map((a) => {
      const p = a.payload || {};
      let detail = "";
      if (a.type === "action_approval") {
        detail = (p.actions || []).map((x) => `<div class="small muted">Sensitive tables: ${esc((x.sensitive_tables || []).join(", "))}</div>
          <pre class="sql">${esc(x.sql)}</pre><div class="small">${esc(x.explanation || "")}</div>`).join("");
      } else {
        const v = p.verification || {};
        const issues = [...(v.citations?.issues || []).map((i) => `[${i.marker}] ${i.problem}`), ...(v.faithfulness?.unsupported || []).map((u) => `unsupported: ${u}`)];
        detail = `<div class="small muted">Draft answer (failed verification):</div>
          <div class="answer">${renderAnswer(p.draft?.answer, [])}</div>
          ${issues.length ? `<ul class="issues">${issues.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>` : ""}`;
      }
      const own = a.requested_by === state.me.user_id;
      return `<div class="approval card" data-id="${esc(a.id)}">
        <header><strong>${a.type === "action_approval" ? "Sensitive data access" : "Answer review"}</strong>
          <span class="small muted">${esc(new Date(a.created_at).toLocaleString())}</span></header>
        <div><span class="muted">Question:</span> ${esc(p.query)}</div>
        ${detail}
        <div class="actions">
          <input placeholder="Comment (optional)" aria-label="Comment" />
          <button class="primary" data-decide="approve" ${own ? "disabled title=\"You can't approve your own request\"" : ""}>Approve</button>
          <button class="danger" data-decide="reject" ${own ? "disabled" : ""}>Reject</button>
        </div>
        ${own ? '<div class="small muted">You raised this request — another reviewer must decide (separation of duties).</div>' : ""}
      </div>`;
    }).join("");
  } catch (e) {
    list.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
}

async function decide(card, approved) {
  const comment = $("input", card).value || null;
  $$("button, input", card).forEach((b) => (b.disabled = true));
  const note = document.createElement("div");
  note.className = "small muted";
  note.innerHTML = `<span class="typing"><span></span><span></span><span></span></span> ${approved ? "Approved — the agents are finishing the answer (this can take up to a minute)…" : "Rejecting…"}`;
  card.append(note);
  try {
    const r = await api(`/approvals/${card.dataset.id}/decision`, { method: "POST", body: { approved, comment } });
    toast(`${approved ? "Approved" : "Rejected"} — result: ${r.status}`);
    loadApprovals();
  } catch (e) {
    note.remove();
    toast(e.message);
    $$("button, input", card).forEach((b) => (b.disabled = false));
  }
}

// ------------------------------------------------------------------ usage
async function loadUsage() {
  const el = $("#usage-body");
  el.innerHTML = '<p class="muted">Loading…</p>';
  try {
    const u = await api("/admin/usage");
    const total = (u.by_model || []).reduce((s, m) => s + m.cost_usd, 0);
    const c = u.semantic_cache || {};
    el.innerHTML = `
      <div class="stats">
        <div class="stat card"><div class="muted small">Requests</div><div class="v">${u.requests}</div></div>
        <div class="stat card"><div class="muted small">Total spend</div><div class="v">${money(total)}</div></div>
        <div class="stat card"><div class="muted small">Avg / request</div><div class="v">${money(u.requests ? total / u.requests : 0)}</div></div>
        <div class="stat card"><div class="muted small">Semantic cache hits</div><div class="v">${u.semantic_cache_hits}</div></div>
        <div class="stat card"><div class="muted small">Cache hit rate (this process)</div><div class="v">${Math.round((c.hit_rate || 0) * 100)}%</div></div>
      </div>
      <h3>By model</h3>
      <div class="table-wrap"><table class="table"><thead><tr><th>Model</th><th class="num">Calls</th><th class="num">Input tokens</th>
        <th class="num">Cached input</th><th class="num">Output tokens</th><th class="num">Cost</th></tr></thead><tbody>
        ${(u.by_model || []).map((m) => `<tr><td>${esc(m.model)}</td><td class="num">${m.calls}</td><td class="num">${m.input_tokens.toLocaleString()}</td>
          <td class="num">${m.cache_read_tokens.toLocaleString()}</td><td class="num">${m.output_tokens.toLocaleString()}</td><td class="num">${money(m.cost_usd)}</td></tr>`).join("")}
      </tbody></table></div>
      <h3>By purpose</h3>
      <div class="table-wrap"><table class="table"><thead><tr><th>Purpose</th><th class="num">Calls</th><th class="num">Cost</th></tr></thead><tbody>
        ${(u.by_purpose || []).sort((a, b) => b.cost_usd - a.cost_usd).map((p) => `<tr><td>${esc(p.purpose)}</td><td class="num">${p.calls}</td><td class="num">${money(p.cost_usd)}</td></tr>`).join("")}
      </tbody></table></div>`;
  } catch (e) {
    el.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  }
}

// ------------------------------------------------------------------ wiring
function wire() {
  $("#login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = new FormData(e.target);
    $("#login-error").textContent = "";
    try { await login(f.get("username"), f.get("password")); }
    catch (err) { $("#login-error").textContent = err.message; }
  });
  $$(".demo-users button").forEach((b) => b.addEventListener("click", () => {
    $("#login-form [name=username]").value = b.dataset.user;
    $("#login-form [name=password]").value = "ChangeMe!123";
    $("#login-form").requestSubmit();
  }));
  $("#logout").addEventListener("click", () => logout());
  $$(".tabs [role=tab]").forEach((b) => b.addEventListener("click", () => selectTab(b.dataset.tab)));

  const q = $("#question");
  q.addEventListener("input", () => { q.style.height = "auto"; q.style.height = `${Math.min(q.scrollHeight, 180)}px`; });
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); }
  });
  $("#ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = q.value.trim();
    if (!text || $("#ask-btn").disabled) return;
    q.value = "";
    q.style.height = "auto";
    ask(text);
  });
  $("#messages").addEventListener("click", (e) => {
    const sug = e.target.closest(".suggestions button");
    if (sug) { ask(sug.textContent.trim()); return; }
    const bot = e.target.closest(".msg.bot");
    if (bot?.dataset.rid) {
      selectResult(bot);
      const cite = e.target.closest(".cite");
      if (cite) flashSource(cite.dataset.marker, bot.dataset.rid);
    }
  });

  $("#refresh-docs").addEventListener("click", loadDocuments);
  $("#docs-body").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-act]");
    if (b) docAction(b.dataset.act, b.dataset.id);
  });
  $("#upload-form").addEventListener("submit", (e) => { e.preventDefault(); upload(e.target); });

  $("#refresh-approvals").addEventListener("click", loadApprovals);
  $("#approvals-list").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-decide]");
    if (b) decide(b.closest(".approval"), b.dataset.decide === "approve");
  });
  $("#refresh-usage").addEventListener("click", loadUsage);
  setInterval(refreshApprovalCount, 15000);
}

(async function init() {
  wire();
  state.token = storage("get", "eip_token");
  if (state.token) {
    try { await boot(); return; } catch { state.token = null; storage("del", "eip_token"); }
  }
  $("#login-view").hidden = false;
})();
