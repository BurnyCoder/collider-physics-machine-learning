"use strict";
// Local training monitor. Read measurements in event order, even after a rollback.
const el = id => document.getElementById(id);
const has = Number.isFinite;
const fmt = (v, n = 2) => has(v) ? v.toFixed(n) : "—";
const pct = v => has(v) ? fmt(100 * v) + "%" : "—";
const put = (id, value) => { el(id).textContent = value; };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Explicit ranges make the zoom visible. Do not join backwards over a restart.
function plot(id, rows, series) {
  const width = el(id).clientWidth < 470 ? 360 : 560;
  const right = width - 27;
  el(id).setAttribute("viewBox", "0 0 " + width + " 220");
  el(id).style.aspectRatio = width + " / 220";
  const groups = series.map(([key, color]) => ({
    color, points: rows.filter(r => has(r[key]) && has(r.step)).map(r => [r.step, r[key]])
  }));
  const points = groups.flatMap(s => s.points);
  if (!points.length) {
    el(id).innerHTML = '<text x="50%" y="112" fill="#93a7cb" font-size="16" text-anchor="middle">No points yet</text>';
    return;
  }
  const steps = points.map(p => p[0]), values = points.map(p => p[1]);
  const a = Math.min(...steps), b = Math.max(...steps);
  const low = Math.min(...values), high = Math.max(...values);
  const margin = Math.max((high - low) * 0.05, 0.00001);
  const min = Math.max(0, low - margin);
  const max = id === "metricChart" ? Math.min(1, high + margin) : high + margin;
  const sx = x => a === b ? width / 2 : 82 + (right - 82) * (x - a) / (b - a);
  const sy = y => 182 - 166 * (y - min) / (max - min);
  const label = (x, y, text, anchor) =>
    `<text x="${x}" y="${y}" fill="#b7c9e8" font-size="13" text-anchor="${anchor}">${text}</text>`;
  let markup = "";
  const prec = Math.min(7, Math.max(3, 1 + Math.ceil(-Math.log10(max - min))));
  for (let i = 0; i <= 4; i++) {
    const value = min + i * (max - min) / 4;
    const y = sy(value);
    markup += `<path d="M82 ${y} H${right}" stroke="#253356"/>`;
    markup += label(72, y + 4, fmt(value, prec), "end");
  }
  markup += label(sx(a), 205, `Step ${a}`, a === b ? "middle" : "start");
  if (a !== b) markup += label(sx(b), 205, `Step ${b}`, "end");
  for (const {color, points: pts} of groups) {
    const d = pts.map(([x, y], i) => {
      const start = i === 0 || pts[i - 1][0] >= x;
      return `${start ? "M" : "L"}${sx(x)} ${sy(y)}`;
    }).join(" ");
    if (d) markup += `<path d="${d}" fill="none" stroke="${color}" stroke-width="2"/>`;
    if (pts.length <= 60) for (const [x, y] of pts) {
      markup += `<circle cx="${sx(x)}" cy="${sy(y)}" r="3" fill="${color}"><title>Step ${x} · ${y}</title></circle>`;
    }
  }
  el(id).innerHTML = markup;
}

// Use a common scale, equal angular units and the actual stored constituents.
// https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/preserveAspectRatio
function jet(sample, limit) {
  const ok = sample.pred_label === sample.true_label;
  const color = sample.true_label === 1 ? "#38bdf8" : "#fbbf24";
  const particles = sample.constituents || [];
  // The axis endpoints and the particle positions must use the same angular scale.
  const cx = 120, cy = 93, half = 74;
  const dots = particles.map(c => {
    const x = cx + half * (c.deta / limit), y = cy - half * (c.dphi / limit);
    const radius = Math.max(1.6, Math.min(8, 1.5 * Math.log1p(c.pt)));
    return `<circle cx="${x}" cy="${y}" r="${radius}" fill="${color}" fill-opacity="0.7">
      <title>Δη ${fmt(c.deta, 3)} · Δφ ${fmt(c.dphi, 3)} · pT ${fmt(c.pt)} GeV</title></circle>`;
  }).join("");
  return `<article class="jet-card">
    <div class="jet-header"><span>Jet #${esc(sample.index)} · True <b>${esc(sample.true_name)}</b></span>
    <span class="${ok ? "tag-ok" : "tag-bad"}">${ok ? "Correct" : "Miss"}</span></div>
    <svg viewBox="0 0 240 186" role="img" aria-label="${particles.length} constituents relative to the jet axis">
      <path d="M${cx-half} ${cy} H${cx+half} M${cx} ${cy-half} V${cy+half}" stroke="#35436a"/>
      <g fill="#b7c9e8" font-size="12"><text x="211" y="97">Δη</text><text x="130" y="14">Δφ</text></g>
      ${dots}
    </svg>
    <div class="jet-header">Predicted ${esc(sample.pred_name)} <b>${pct(sample.pred_prob)}</b></div>
    <p class="jet-meta">Mass ${fmt(sample.jet_mass, 1)} GeV · pT ${fmt(sample.jet_pt, 1)} GeV<br>
      ${particles.length} of ${esc(sample.multiplicity)} particles shown</p>
  </article>`;
}

function render(data) {
  const rows = data.records || [], last = rows.at(-1) || {};
  const train = data.latest_train || {}, val = data.latest_validation || {};
  const status = data.final_result ? "Result on file" : rows.length ? "Recorded telemetry" : "No measurements";
  put("statusBadge", status);
  el("statusBadge").toggleAttribute("data-warning", Boolean(data.invalid_rows));
  put("runInfo", data.run_id ? `${data.run_id} · Last entry ${last.timestamp ?? "pending"} · ${last.gpu_name || "No GPU recorded"}`
    : "No runs in the configured logs directory. The monitor will check again.");
  put("kStep", `${last.step ?? "—"} / ${last.epoch ?? "—"}`);
  put("kPhase", `Train step ${train.step ?? "—"} · Val step ${val.step ?? "—"}`);
  put("kLoss", `${fmt(train.loss_total, 4)} / ${fmt(val.val_loss, 4)}`);
  put("kLr", `Logged learning rate ${has(train.lr) ? train.lr.toExponential(2) : "—"}`);
  put("kAuc", fmt(val.val_roc_auc, 6));
  put("kAcc", `Accuracy ${pct(val.val_accuracy)} · ${val.auc_definition ?? "ROC"}${val.val_n ? " · n = " + val.val_n : ""}`);
  put("kRej", `${fmt(val.val_r50)} / ${fmt(val.val_r30)}`);
  put("kVram", last.gpu_name ? `${fmt(last.vram_peak_gb, 3)} GiB` : "—");
  // The driver samples all processes. Keep these fields separate from the
  // allocator and do not invent readings for historical or unsupported runs.
  const activity = has(last.gpu_percent) && has(last.device_used_gib)
    ? ` · Whole GPU ${fmt(last.gpu_percent, 0)}% busy, ${fmt(last.device_used_gib)} GiB used` : "";
  put("kRam", `GPU reserved ${last.gpu_name ? fmt(last.vram_reserved_gb) : "—"} GiB · System RAM ${fmt(last.ram_used_gb)} GiB${activity}`);
  // Older logs store 1.0 when neither gradient block existed. Suppress this sentinel.
  put("kRatio", train.sigma_s_median > 0 ? fmt(train.irrep_spectral_ratio, 3) : "—");
  plot("lossChart", rows, [["loss_total", "#38bdf8"], ["val_loss", "#fbbf24"]]);
  plot("metricChart", rows, [["val_roc_auc", "#34d399"]]);
  put("chartInfo", `Showing ${rows.length} of ${data.total_records ?? 0} rows · ${data.invalid_rows || 0} incomplete or invalid. ` +
    "Axes fit the recorded ranges. Each training point covers one optimizer update. Validation uses a configured subset. " +
    "The latest logged step can exceed the last saved checkpoint. Log timestamps alone cannot establish that a job is running.");
  const samples = data.samples || [];
  const extents = samples.flatMap(s => (s.constituents || []).map(c => Math.max(Math.abs(c.deta), Math.abs(c.dphi))));
  const limit = Math.max(1, Math.ceil(Math.max(0, ...extents) * 10) / 10);
  put("sampleInfo", samples.length ? `Examples by class, up to 40 particles per jet. Each axis spans ±${limit} relative to the jet. ` +
    "Δη is the pseudorapidity offset and Δφ is the wrapped azimuthal offset in radians. Radius grows with log(1 + pT/GeV), clipped for visibility." : "");
  el("samplesGrid").innerHTML = samples.map(s => jet(s, limit)).join("") || "No validation examples recorded.";
  const logs = data.log_tail || [], box = el("logBox");
  put("logCount", `${logs.length} lines`);
  const content = logs.join("\n") || "No log lines yet.";
  if (box.textContent !== content) {
    box.textContent = content;
    box.scrollTop = box.scrollHeight;
  }
}

// Serialize polls and discard an older response after a selection change.
// https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch
let ticket = 0, timer;
const select = el("runSelect");
async function fetchJSON(url) {
  const res = await fetch(url, {cache: "no-store"});
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
async function refresh() {
  clearTimeout(timer);
  const version = ++ticket;
  try {
    const {runs} = await fetchJSON("/api/runs");
    if (version !== ticket) return;
    const ids = runs.map(r => r.run_id);
    const previous = select.value;
    if (ids.join(",") !== Array.from(select.options, o => o.value).join(",")) {
      select.replaceChildren(...ids.map(id => new Option(id, id)));
      if (ids.includes(previous)) select.value = previous;
    }
    const id = select.value;
    if (!id) return render({});
    const data = await fetchJSON(`/api/runs/${encodeURIComponent(id)}`);
    if (version === ticket && data.run_id === select.value) render(data);
  } catch (error) {
    if (version !== ticket) return;
    render({});
    put("statusBadge", "Read failed");
    el("statusBadge").toggleAttribute("data-warning", true);
    put("runInfo", `Could not read the selected log (${error.message}). Retrying…`);
  } finally {
    if (version === ticket) timer = setTimeout(refresh, 2000);
  }
}
select.onchange = () => {
  render({});
  put("runInfo", "Loading selected run…");
  refresh();
};
el("refresh").onclick = refresh;
refresh();
