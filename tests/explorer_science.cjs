// Run with node tests/explorer_science.cjs. Exercise the chart functions on the
// archived numbers without a browser, network access or model initialization.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const path = require("node:path");
const read = file => fs.readFileSync(path.join(__dirname, "..", "site", file), "utf8");
const archive = JSON.parse(read("data.json"));
const nodes = {};
const get = id => nodes[id] ??= {clientWidth: 700, hidden: false};
const source = read("explorer.js").split('fetch($("rawResults").href')[0];
const scope = vm.createContext({document: {getElementById: get}, archive});
vm.runInContext(source + "\ndata=archive; runs=data.runs;", scope);
// The historical probability screen and new two-logit check have different rules.
scope.audit();
const review = get("audit-results").innerHTML;
assert.match(review, /Replay against original saved predictions/);
assert.match(review, /CPU sample of validation predictions/);
assert.doesNotMatch(review, /NaN|undefined|Infinity/);
const samples = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "results", "_validation_sample.json")));
for (const [name, row] of Object.entries({...samples.top.models, ...samples.qg_exp.models})) {
  const cells = [name, row.archived_logits.length, row.exact_rows,
    row.outside_tolerance.filter(Boolean).length, row.changed_decision.filter(Boolean).length];
  assert.ok(review.includes(cells.map(x=>`<td>${x}</td>`).join("")), name);
}
get("curveTask").value = "top";
const metric = get("curveMetric");
metric.value = "loss_total";
metric.selectedOptions = [{textContent: "Training loss"}];
function trace(id) {
  vm.runInContext(`visible=new Set(["${id}"]);curves()`, scope);
  return get("curve").innerHTML;
}
// M2v3 resumes at a larger step. M2v2 repeats logged steps on its second pass.
for (const id of ["M2v3", "M2v2", "M1"]) {
  const log = archive.logs[id];
  const svg = trace(id);
  assert.equal((svg.match(/<polyline/g) || []).length, 1 + log.resumed_at.length, id);
  assert.equal((svg.match(/<title>/g) || []).length, log.training.length, id);
  assert.ok(get("logTable").innerHTML.includes(log.last_log_step.toLocaleString("en-US")));
}
metric.value = "val_roc_auc";
metric.selectedOptions = [{textContent: "Validation AUC"}];
const val = trace("M2v2");
for (const row of archive.logs.M2v2.validation) assert.ok(val.includes(String(row.val_roc_auc)));
assert.equal((val.match(/<title>/g) || []).length, archive.logs.M2v2.validation.length);
assert.match(read("style.css"), /\.dash\s*\{[^}]*dashed/);
assert.match(read("index.html"), /50,000 negative-class/);

// Inspect every series and measure separately, including the fresh slim fit.
// Compare the order of tooltip values to the original, unsorted log.
const logs = {...archive.logs, slim: {...archive.qg.fit, training: archive.qg.fit.train}};
for (const [id, log] of Object.entries(logs)) {
  get("curveTask").value = ["M4a", "B5a", "slim"].includes(id) ? "qg_exp" : "top";
  for (const key of ["loss_total","val_loss","val_roc_auc","val_accuracy","val_r30","val_r50"]) {
    metric.value = key;
    metric.selectedOptions = [{textContent: key}];
    const svg = trace(id);
    const expected = key === "loss_total" ? log.training.map(([x,y])=>[x,y]) :
      log.validation.map(row=>[row.step,row[key]]);
    const values = Array.from(svg.matchAll(/· step ([\d,]+) · [^<]+ ([\d.e+-]+)<\/title>/g),
      ([,step,value])=>[Number(step.replaceAll(",","")),Number(value)]);
    assert.deepEqual(values,expected,id+" "+key);
    assert.doesNotMatch(svg,/NaN|undefined|Infinity/);
  }
}

for (const source of ["local","both","papers"]) {
  get("source").value = source;
  for (const panel of ["full","filtered","train_excluded"]) {
    get("panel").value = panel;
    for (const key of ["nll","nll_temp_scaled","roc_auc","accuracy","r30","r50"]) {
      get("metric").value = key;
      for (const task of ["top","qg_exp"]) {
        const html = scope.benchmark(task);
        assert.doesNotMatch(html,/NaN|undefined|Infinity/);
        if (key==="accuracy") assert.match(html,/Accuracy \(fraction\)/);
      }
    }
  }
}
