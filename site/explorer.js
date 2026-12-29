"use strict";

// All scores originate in data.json. Use the same render path for controls and primary models.
const $ = id => document.getElementById(id);
const root = "https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/";
const colors = { M2v3:"#007566", B2:"#205096", B1:"#a34310", M2v2:"#7747ad",
  C2:"#635132", C1a:"#ba3666", M1:"#476379", M4a:"#007566", B5a:"#205096", slim:"#a34310" };
const measures = { nll:"Raw log loss", roc_auc:"ROC AUC", r50:"Rejection at 50%", r30:"Rejection at 30%",
  accuracy:"Accuracy", nll_temp_scaled:"Scaled log loss", brier:"Brier score", ece_raw:"Binned calibration error",
  ece_temp_scaled:"Scaled calibration error" };
const runName = k => k==="slim" ? "L-GATr-slim (prior, fresh fit)" : `${k} (${data.attribution.roles[k]})`;
const tasks = { top:"Top vs QCD", qg_exp:"Quark vs gluon" };
const isNum = Number.isFinite;
const count = n => isNum(n) ? n.toLocaleString("en-US") : "—";
const fmt = (n,k=4) => isNum(n) ? n.toFixed(k).replace(/^-0\.0+$/,m=>m.slice(1)) : "—";
// Preserve tiny nonzero interval endpoints even when the default precision rounds to zero.
const signed = (n,k) => (n>0 ? "+" : "") +
  (isNum(n) && n!==0 && Number(n.toFixed(k))===0 ? n.toExponential(2) : fmt(n,k));
const digits = key => ["r50","r30"].includes(key) ? 2 : 6;
const esc = s => String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = n => isNum(n) ? fmt(100*n,3)+"%" : "—";
const options = entries => entries.map(([k,label])=>`<option value="${esc(k)}">${esc(label)}</option>`).join("");
const link = (url,name) => `<a href="${esc(url)}">${esc(name)}</a>`;
const evidence = run => root+"reports/experiments/"+encodeURIComponent(run.id)+"/experiment.md";
const noData = explanation => `<p class="note">${esc(explanation)}</p>`;
let data, runs, example = 0;
let visible = new Set(["M2v3","B2","B1","M2v2"]);

// All free-text cells are escaped at their source. Tables keep the same rounding on narrow screens.
function table(headers, rows, caption) {
  const head = headers.map(t=>`<th scope="col">${esc(t)}</th>`).join("");
  const body = rows.map(r=>`<tr>${r.map(t=>`<td>${t}</td>`).join("")}</tr>`).join("");
  return `<div class="scroll" tabindex="0" role="region" aria-label="${esc(caption)}">
    <table aria-label="${esc(caption)}"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

// A true zero is always in the displayed domain. Match scale across both panel rows.
function pairPlot(values, metric, left, right) {
  const lower = !["accuracy","roc_auc","r50","r30"].includes(metric), d = digits(metric);
  const a = values.full[metric], b = values.filtered[metric];
  const lo = Math.min(0,a.ci95_low,b.ci95_low,a.estimate,b.estimate);
  const hi = Math.max(0,a.ci95_high,b.ci95_high,a.estimate,b.estimate);
  const x = n => 10 + 380*(n-lo)/(hi-lo || 1);
  function row(c,name,color) {
    const panel = name.toLowerCase(), xs = [left,right].map(k=>runs[k][panel][metric]);
    const points = [left,right].map((k,i)=>{
      const better = xs[i]!==xs[1-i] && (xs[i]<xs[1-i])===lower;
      const tag = better?"strong":"span";
      return `<${tag}>${esc(runName(k))} ${fmt(xs[i],d)}</${tag}>`;
    }).join("");
    const more = c.larger?`<small>${count(data.direct.larger_size)} draws [${c.larger.map(n=>signed(n,d)).join(", ")}]</small>`:"";
    return `<div class="pair-row" style="color:${color}"><b>${name} Δ ${signed(c.estimate,d)}</b>
      <span>[${signed(c.ci95_low,d)}, ${signed(c.ci95_high,d)}]</span></div>
      <div class="pair-points">${points}</div>
      <svg viewBox="0 0 400 26" aria-hidden="true">
        <path d="M10 13H390" stroke="#d3dee6"/>
        <path d="M${x(0)} 1V25" stroke="#516877" stroke-dasharray="3 2" stroke-width="1.5"/>
        <path d="M${x(c.ci95_low)} 7v12m0 -6H${x(c.ci95_high)}v-6v12" fill="none" stroke="${color}" stroke-width="2"/>
        <circle cx="${x(c.estimate)}" cy="13" r="5.6" fill="${color}" stroke="#fff"/>
      </svg>${more}`;
  }
  return `<article class="pair"><div class="pair-heading"><h3>${measures[metric]}</h3>
    <small>${lower ? "← Lower" : "Higher →"} favors ${esc(left)}</small></div>
    ${row(a,"Full","#145197")}${row(b,"Filtered","#007566")}</article>`;
}

// Compare simulation precision on the same pair of checkpoints without changing the displayed interval.
function precision(base) {
  const box=$("mcIntervals"), r=data.precision;
  if (!r?.panels) {
    box.innerHTML=noData("This snapshot has no simulation check.");
    return;
  }
  const limits=pair=>`[${signed(pair[0],2)}, ${signed(pair[1],2)}]`;
  const rows=[];
  for(const sample of ["full","filtered"]) {
    for(const key of r.metrics) {
      const row=r.panels[sample][base][key], old=data.pairs[base][sample][key];
      rows.push([sample, key.toUpperCase(), limits([old.ci95_low,old.ci95_high]),
        limits(row.pooled), limits(row.mc[0]), `${row.lower_positive} / ${r.blocks}`]);
    }
  }
  box.innerHTML=`<p><b>${esc(runName("M2v3"))} minus ${esc(runName(base))}.</b> The same test rows were resampled in ${count(r.blocks)} independent blocks.
    More draws reduce numerical error in the reported endpoints. They do not add independent training runs.</p>
    ${table(["Panel","Metric",`${count(r.length)} draws`,`${count(r.blocks*r.length)} draws`,"MC interval for lower limit","Lower > 0"],rows,"Rejection interval precision")}
    <p>The draw columns show paired 95% jet intervals. MC gives a 95% Monte Carlo interval for the lower endpoint alone.
    The last column counts blocks with a positive lower bound. It has no p-value interpretation.</p>`;
}

function paired() {
  const left = $("candidate").value;
  $("baseline").querySelector('[value="M2v2"]').disabled = left==="M2v2";
  if ($("baseline").value===left) $("baseline").value="B2";
  const base = $("baseline").value, key = left+"-"+base;
  const pair = {full:data.direct.full[key],filtered:data.direct.filtered[key]};
  const more = left==="M2v3" && Boolean(data.pairs[base]);
  $("mcDetail").hidden = !more;
  if (more) precision(base);
  $("pairNote").textContent = `${runName(left)} minus ${runName(base)}. Underlines mark the better observed score. Dots show their differences. Lines show pointwise 95% paired ranges from ${count(data.direct.repeats)} resamples. Dashed lines mark zero. Each metric has its own scale.`;
  $("pairCards").innerHTML = Object.keys(measures).map(m=>pairPlot(pair,m,left,base)).join("");
  const main = runs[left], right = runs[base];
  const times = `Reported training time · ${runName(left)} ${fmt(main.seconds/3600,3)} h vs ${runName(base)} ${fmt(right.seconds/3600,3)} h.`;
  $("pairRead").textContent = `${times} Full test · ${count(main.full_n)} jets. Filtered · ${count(main.filtered_n)}. Accuracy uses fractions. Each interval concerns these fitted checkpoints, with one training seed. Binned calibration ranges are descriptive. A range including zero leaves direction unresolved. Larger simulations use the same test examples.`;
  $("tradeoffs").innerHTML = table(["Our model","Compared with","Better for ours","Worse for ours","Equal"],
    data.attribution.directions.map(r=>r.map(esc)), "Observed metric directions on the same test jets");
  const rows = [];
  for (const [ds,s] of Object.entries(data.splits)) {
    const m = s.rounded;
    for (const p of ["train","val","test"]) {
      rows.push([tasks[ds],p,count(s.splits[p].class_counts.reduce((a,b)=>a+b,0)),
        count(m[p+"_repeats"]),p==="train" ? "—":count(m["train_"+p]),
        p==="test"?count(m.val_test):"—",count(m[p+"_retained"])]);
    }
  }
  $("overlap").innerHTML = table(["Task","Split","Jets","Repeat rows","In train","In val","Retained"],rows,"Repeated inputs by split") +
    "<p>Exclusion categories overlap. Retained training counts illustrate unique inputs. The original training rows were not changed.</p>";
  sourceGroups();
}

// Keep cumulative stricter selections separate from the two main benchmark panels.
function sourceGroups() {
  const d=data.source_overlap, first=d.origins.test;
  const names={full:"Whole input",truth:"+ Signal truth",three:"+ Leading three",lead:"+ Leading one"};
  const rows=Object.entries(names).map(([k,label])=>{
    const r=d.panels[k], n=count(r.class_counts[0]+r.class_counts[1]);
    if(!r.values) return [label,n,"—","—","—","—","Insufficient observations"];
    const a=r.values.M2v3, b=r.values.B2, ci=r.paired.B2.ci95;
    return [label,n,fmt(a.roc_auc,6),fmt(b.roc_auc,6),fmt(a.nll,6),fmt(b.nll,6),
      signed(a.nll-b.nll,6)+" ["+ci.map(t=>signed(t,6)).join(", ")+"]"];
  });
  $("sourceGroups").innerHTML=`<p>After excluding whole-input repeats, ${count(d.additional.truth.test)} more test jets
    share a generator-level top four-momentum. First appearances were in training (${count(first.train)}),
    validation (${count(first.val)}) or test (${count(first.test)}). This suggests possible dependence.
    No classifier received these truth fields. Removing only signal jets also changes class balance.</p>`+
    table(["Added filter","Test jets",runName("M2v3")+" AUC ↑",runName("B2")+" AUC ↑",
      runName("M2v3")+" NLL ↓",runName("B2")+" NLL ↓","Loss difference, ours − prior [95%]"],
    rows,"Sensitivity to additional recorded momentum matches");
  const {test:t,validation:v}=data.overlap_loss;
  const panels=[["Training match","matched"],["No training match","other"],
    ["No match at original class mix","standardized"],["Full test","full"]];
  const group=v.groups, slope=s=>fmt(group[s].states.at(-1).estimate,6);
  $("matchLoss").innerHTML=table(["Test sample",...["M2v3","B2","B1"].map(k=>runName(k)+" NLL ↓"),
    "Ours − B2","Ours − B1"],panels.map(([name,s])=>[name,
      ...["M2v3","B2","B1"].map(k=>fmt(t.values[k].loss[s],7)),
      ...["B2","B1"].map(k=>fmt(t.paired[k].loss[s],7))]),
    "Raw log loss by training match status")+
    `<p>Original class mix weights unmatched signal and background by their full test proportions.
    Negative differences favor M2v3. This comparison still includes validation matches and within-test copies.</p>
    <p>Separate shuffled-label controls on validation panel A. After accounting for input and fit,
    the assigned-label slope was ${slope("used")} percentage points on ${group.used.n} consumed matches
    versus ${slope("unused")} on ${group.unused.n} unused ones. Each fit changes many labels together,
    which limits the interpretation.</p>`;
}

function interval(label,text,point,l,u,min,max,color,reference=0) {
  const x = n => 100*(n-min)/(max-min||1);
  const ci = isNum(l)&&isNum(u) ? `<i style="left:${x(l)}%;width:${x(u)-x(l)}%"></i>`:"";
  const guide = min<reference&&max>reference ? `<span class="dash" style="left:${x(reference)}%"></span>`:"";
  return `<div class="band"><strong>${label}</strong>
    <div class="interval" style="color:${color}" aria-hidden="true">${guide}${ci}<b class="dot" style="left:${x(point)}%"></b></div>
    <output>${text}</output></div>`;
}

// Reference rows stay on their original samples even when local filters are active.
function benchmark(ds) {
  const metric = $("metric").value, panel = $("panel").value, src = $("source").value;
  const rows = [], marks = [], d = digits(metric);
  const local = Object.entries(runs).filter(([,r])=>r.dataset===ds);
  if (src!=="papers") {
    for (const [key,r] of local) {
      const m = r[panel];
      const same = panel==="train_excluded" && data.splits[ds].rounded.train_test===0;
      const c = r[(same?"full":panel)+"_intervals"]?.[metric];
      const title = link(evidence(r),runName(key));
      rows.push([title,esc(r.label),count(r.params),pct(m.accuracy),fmt(m.roc_auc,6),fmt(m.r50,2),fmt(m.r30,2),fmt(m.nll,6),fmt(m.nll_temp_scaled,6)]);
      const text = fmt(m[metric],d) + (c? ` [${fmt(c.ci95_low,d)}, ${fmt(c.ci95_high,d)}]`:"");
      if (isNum(m[metric])) marks.push({title, text, n:m[metric], low:c?.ci95_low, high:c?.ci95_high, color:"#007566"});
    }
    if (ds==="qg_exp" && data.qg.comparison) {
      // The audited exclusion policy retains every test row on this task.
      const q=data.qg, m=q.comparison.slim;
      const title=link(root+"reports/reviews/qg-comparison.md","L-GATr-slim (prior)");
      rows.push([title,"Petitjean et al. · follow-up",count(q.fit.params),pct(m.accuracy),fmt(m.roc_auc,6),fmt(m.r50,2),fmt(m.r30,2),fmt(m.nll,6),fmt(m.nll_temp_scaled,6)]);
      // The follow-up used the original validation calibration for every retained row.
      const ci=q.transfer?.pythia?.slim?.intervals?.[metric] ?? q.comparison.slim_intervals?.[metric];
      marks.push({title, n:m[metric], color:"#007566", low:ci?.ci95_low, high:ci?.ci95_high,
        text:fmt(m[metric],d)+(ci ? ` [${fmt(ci.ci95_low,d)}, ${fmt(ci.ci95_high,d)}]` : "")});
    }
  }
  if (src!=="local") {
    for (const r of data.references.filter(r=>r.dataset===ds)) {
      const title = link("https://arxiv.org/pdf/"+r.arxiv,r.name+" · "+data.attribution.papers[r.name]);
      const n = r[metric], e = r[metric+"_err"];
      // Some reference rows combine scores and parameter counts from different papers.
      // Preserve every source table from results/_literature.json, including both PFN supplements.
      const tables = r.size_or_other_source.split(" ").filter(Boolean).map(source=>{
        const [paper,number]=source.split("#");
        return link("https://arxiv.org/pdf/"+paper,paper+" Table "+number);
      });
      rows.push([title,[esc(r.training)+" · Table "+esc(r.table),...tables].join("<br>"),
        esc(r.size),pct(r.accuracy),fmt(r.roc_auc,6),fmt(r.r50,2),fmt(r.r30,2),"—","—"]);
      if (isNum(n)) marks.push({title, n, low:isNum(e)?n-e:null, high:isNum(e)?n+e:null,
        text:fmt(n,d)+(isNum(e)?" ± "+fmt(e,d):""), color:"#254f9b"});
    }
  }
  const max = ["accuracy","roc_auc"].includes(metric)?1:1.04*Math.max(1,...marks.map(m=>m.high??m.n));
  const graph = marks.map(m=>interval(m.title,m.text,m.n,m.low,m.high,0,max,m.color)).join("");
  const unit = metric==="accuracy" ? " (fraction)" : metric.includes("nll") ? " (nats per jet)" : "";
  const scale = `<div class="axis">${measures[metric]}${unit} &nbsp; · &nbsp; 0 to ${fmt(max,2)} &nbsp; · &nbsp; ${metric.includes("nll")?"lower":"higher"} is better</div>`;
  const plot = graph ? graph+scale : noData("No paper row supplies the selected loss. The available measurements are listed below.");
  const sampleSize = panel==="full" ? local[0][1].full_n : panel==="filtered" ? local[0][1].filtered_n :
    local[0][1].full_n-data.splits[ds].rounded.train_test;
  const summary = ds==="top" ?
    "Our controls shuffled training labels (C1a) or mismatched jets and labels (C1b). C2 adapts Komiske et al.’s PFN." :
    "We trained M4a with particle ID and charge on a local file split. The earlier baseline B5a is paused. The QG filters retain every jet. See Simulations for the new comparison." +
    (panel==="filtered" ? " Only M4a refits temperature on the same validation rows here. Slim keeps its original calibration. Use Full test for the original paired comparison." : "");
  return `<article class="task"><h3>${tasks[ds]}</h3>
    ${src==="papers"?"":`<p>Local test · ${count(sampleSize)} jets. ${summary}</p>`}
    ${plot}${table(["Model","Description","Parameters","Accuracy","AUC","R50","R30","NLL","NLL(T)"],rows,tasks[ds]+" results")}</article>`;
}

function benchmarks() {
  const source = $("source").value, ds = $("dataset").value;
  $("panel").disabled = ["papers","track2"].includes(source) || ds==="jetclass";
  let html;
  if (ds==="jetclass") html = noData("No local JetClass evaluation. Published reference rows are in the linked benchmark review.");
  else if (source==="track2") html = noData("No local pretrained evaluation. Our proposed adaptation of Bhimji et al.’s OmniLearned and our fusion proposal have no test scores.");
  else {
    const legend = source==="papers"?"": "Green points are local estimates. Brackets show 95% test-jet intervals where computed. ";
    const ref = source==="local"?"":"Blue points are published on their original samples. Reported ± spreads have different meanings. ";
    html = `<p>${legend}${ref}Points without lines have no supplied uncertainty here. Select a model name to read its source.</p>`
      + (ds==="all"?Object.keys(tasks):[ds]).map(benchmark).join("");
  }
  $("benchmarks").innerHTML = html;
}

// Equal angular scales, a common domain for a dataset, and circle area proportional to pT.
function jet(s, kind, panel=runs[kind].samples) {
  const edge = Math.max(1,...panel.flatMap(x=>x.constituents.map(v=>Math.max(Math.abs(v.deta),Math.abs(v.dphi)))));
  const extent = Math.ceil(10*edge)/10;
  const scale = 134/extent, cx=189, cy=166;
  const circles = [...s.constituents].sort((a,b)=>b.pt-a.pt).map(v=>
    `<circle cx="${cx+scale*v.deta}" cy="${cy-scale*v.dphi}" r="${Math.sqrt(v.pt)*1.44}" fill="#64edd4" fill-opacity=".72" stroke="#e0fff8" stroke-width=".75">
       <title>pT ${fmt(v.pt,3)} GeV · Δη ${fmt(v.deta)} · Δφ ${fmt(v.dphi)}</title>
     </circle>`).join("");
  const grid = [-1,-.5,0,.5,1].map(t=>{
    const x = cx+t*scale,y = cy-t*scale;
    return `<path d="M${x} 32V300 M55 ${y}H323" stroke="${t===0?"#7094af":"#2c506a"}" fill="none" stroke-dasharray="${t===0?"0":"3 4"}"/>
      <text x="${x}" y="320">${t}</text><text x="36" y="${y+4}">${t}</text>`;
  }).join("");
  return `<svg viewBox="0 0 370 350" role="img" aria-label="Jet ${s.index}, offsets in pseudorapidity and azimuth">
    <g fill="#b9cee1" text-anchor="middle" font-size="12">${grid}
    <text x="47" y="18">Δφ (rad)</text><text x="189" y="339">Δη</text></g>${circles}</svg>`;
}

function events() {
  const key = $("exampleSet").value, set = runs[key], s = set.samples[example];
  const shuffled = key==="C1b", qg = key==="M4a";
  const arms = key==="M2v3"?["M2v3","B2","B1","M2v2","C2","C1a"]:[key];
  $("eventButtons").innerHTML = set.samples.map((v,i)=>
    `<button type="button" aria-pressed="${example===i}" data-index="${i}">#${v.index} · ${esc(v.true_name)}</button>`).join("");
  $("eventPlot").innerHTML = jet(s,key);
  const rows = arms.map(k=>{
    const row = runs[k].samples.find(v=>v.index===s.index);
    if (!row || row.true_label!==s.true_label) throw Error("Inconsistent sample identity");
    return [link(evidence(runs[k]),runName(k)),fmt(row.probabilities[1],5),esc(row.pred_name),row.pred_label===s.true_label?"Correct":"Miss"];
  });
  if (qg && data.qg.comparison) {
    const ref=data.qg.comparison.examples.find(row=>row.row===s.index);
    if (!ref || ref.label!==s.true_label) throw Error("Inconsistent QG example");
    const p=ref.quark.slim, outcome=Number(p>=.5);
    rows.push([link(root+"reports/reviews/qg-comparison.md","L-GATr-slim (prior)"),
      fmt(p,5),outcome?"quark":"gluon",outcome===s.true_label?"Correct":"Miss"]);
  }
  const title = shuffled?"Target label only":"Ground truth";
  const explanation = shuffled?noData("The entire jet has been permuted relative to the label. The target does not identify this jet’s physical class."):"";
  $("eventText").innerHTML = `<h3>${title} · ${esc(s.true_name)} &nbsp; / &nbsp; row ${s.index}</h3>
    ${explanation}<p>Mass ${fmt(s.jet_mass,2)} GeV · transverse momentum ${fmt(s.jet_pt,1)} GeV · pseudorapidity ${fmt(s.jet_eta,3)}</p>
    ${table(["Run",qg?"P(quark)":"P(top)","Prediction","vs label"],rows,"Raw model predictions")}
    <p>${s.constituents.length} of ${s.multiplicity} retained particles shown. Each circle’s area is proportional to transverse momentum. Hover for values. The axes show pseudorapidity and azimuth relative to the jet.</p>
    <p>Probabilities are rounded, before temperature scaling. These label-balanced illustrations cannot estimate accuracy.</p>`;
}

// Preserve nonzero estimates smaller than the fixed precision of the main readout table.
const probeNumber = n => n!==0 && Math.abs(n)<.00005 ? n.toExponential(2) : fmt(n);

// Keep negative test R² values. All intervals within a target share a scale.
function readout(id,names) {
  const record = data.probe_check?.records?.[id];
  const picker = $("readoutTarget");
  $("readoutStudy").hidden = !record;
  if (!record) {
    $("readoutResult").replaceChildren();
    return;
  }
  const old = picker.value || "tau32";
  picker.innerHTML = options(Object.entries(names));
  picker.value = old;
  const s = record.scores[old], kt = record.scores["kt_"+old];
  const groups = [[kt ? "Local" : "Retained",s]];
  if (kt) groups.push(["FastJet",kt]);
  const bands = groups.flatMap(([label,score]) =>
    [["fixed","Ridge","#007566"],["permuted","Permuted","#a34310"],["constant","Mean","#205096"]]
      .map(([k,name,color])=>[label+" · "+name,score[k],color]));
  const lo = Math.floor(100*Math.min(-0.02,...bands.flatMap(([,r])=>[r.estimate,r.ci95[0]])))/100;
  const plot = bands.map(([label,r,color]) =>
    interval(esc(label),probeNumber(r.estimate)+" ["+r.ci95.map(probeNumber).join(", ")+"]",
      r.estimate,...r.ci95,lo,1,color)).join("");
  const target = kt ? `FastJet uses exclusive kₜ axes and rapidity. The local routine uses iterative clustering and pseudorapidity. The target variance can change.` : "";
  $("readoutResult").innerHTML =
    `<p><b>${esc(id)} · ${esc(names[old])}</b> On the original prefixes, test R² was ${fmt(record.replay[old].r2)} with a cross-validated penalty and ${fmt(s.full)} with penalty one. Both use the same standardization.</p>
     <p>Retained rows · ${count(s.n_val)} validation and ${count(s.n_test)} test jets. Each fit uses the retained validation rows for this property. ${target}</p>` +
    plot + `<div class="axis">Test R² · ${fmt(lo,2)} to 1 · pointwise 95% interval</div>
     <p>Ridge uses penalty one. Permuted shuffles the validation targets before the regression fit. Mean always predicts the validation mean. Negative R² indicates more squared error than predicting the test mean. Intervals use ${count(record.repeats)} test resamples with fixed weights and coefficients.</p>
     <p>${link(root+"reports/reviews/probe-sensitivity.md","All definitions and readouts ↗")} · ${link(root+"results/probes/"+encodeURIComponent(id)+".json","Source record ↗")}</p>`;
  const pairs=id==="M4a"?data.qg.comparison?.diagnostics?.readout_comparison?.pairs:data.paired_readouts?.pairs;
  const rows=[];
  for (const [name,items] of Object.entries(pairs||{})) {
    const [a,b]=name.split("-");
    if (id!==a && id!==b) continue;
    for (const key of kt?[old,"kt_"+old]:[old]) {
      const v=items[key];
      rows.push([key===old?(kt?"Local":"Retained"):"FastJet",esc(runName(a)),fmt(v.left,6),
        esc(runName(b)),fmt(v.right,6),signed(v.estimate,6),
        "["+signed(v.ci95_low,6)+", "+signed(v.ci95_high,6)+"]"]);
    }
  }
  if(rows.length) $("readoutResult").insertAdjacentHTML("beforeend",
    "<h3>Which representation gives the better readout?</h3>"+
    "<p>Higher R² is better for the same target. Positive differences favor the left model. " +
    "The intervals resample the same jets for both fitted regressions. They omit training variation.</p>"+
    table(["Target","Left","R² ↑","Right","R² ↑","Left − right","Paired 95%"],rows,"Paired readout comparisons")+
    link(root+"reports/reviews/paired-readouts.md","All matched targets ↗"));
  const shuffled = data.probe_check.randomization;
  if (shuffled) {
    const ref = shuffled.runs[id].scores;
    const columns = ["Definition","First shuffle","Median","Central 95%","Maximum","Above zero","≥ first"];
    const values = groups.map(([name,point],i)=>{
      const v = ref[(i?"kt_":"")+old];
      return [esc(name),probeNumber(point.permuted.estimate),probeNumber(v.q50),
        "["+probeNumber(v.q025)+", "+probeNumber(v.q975)+"]",probeNumber(v.max),count(v.positive),count(v.at_least_first)];
    });
    $("readoutResult").insertAdjacentHTML("beforeend",
      `<h3>How often does a shuffled fit score above zero?</h3>
       <p>${count(shuffled.repeats)} new validation-target shuffles. The last two columns count draws. The range describes variation across shuffles at fixed test targets. It is separate from the test-jet intervals above.</p>`+
       table(columns,values,"Shuffled validation target distributions"));
  }
}

function diagnostics() {
  const id = $("diagnostic").value, r = runs[id], p = r.probes;
  const m = r.mass, a = r.full;
  $("mass").innerHTML = table(["Run","Brier","T","ECE","ECE(T)","dCor ± SE","JSD","Window R50","Window R30"],[
    [link(evidence(r),id),fmt(a.brier,5),fmt(a.val_temperature,5),fmt(a.ece_raw,5),fmt(a.ece_temp_scaled,5),
      fmt(m.qcd_dcorr)+" ± "+fmt(m.qcd_dcorr_se),fmt(m.qcd_jsd_eps50),fmt(m.mass_window_r50,2),fmt(m.mass_window_r30,2)]
  ],"Calibration and mass diagnostics") + `<p>Brier is the mean squared probability error. ECE and ECE(T) are descriptive binned confidence gaps before and after validation temperature scaling. Lower is preferable. Distance correlation (dCor) uses a block jackknife for its standard error. Jensen–Shannon divergence (JSD, bits) compares passing and inclusive negative-class mass histograms at the median signal probability. Windowed rejection recomputes the ROC on ${count(m.mass_window_n_jets)} jets within ${m.mass_window_gev.join("–")} GeV.</p>` +
    (id==="C1b"?noData("Realigned masses refer to the permuted jets. The resulting label-zero mixture is not a QCD background sample."):"");
  const names = { jet_mass:"Mass",jet_eta:"Pseudorapidity",jet_pt:"Transverse momentum",multiplicity:"Multiplicity",
    tau1:"τ₁",tau2:"τ₂",tau3:"τ₃",tau21:"τ₂ / τ₁",tau32:"τ₃ / τ₂" };
  const lower = Math.min(0,...Object.values(p).map(v=>v.r2));
  $("probes").innerHTML = Object.keys(p).length ?
    Object.entries(p).map(([k,v])=>interval(esc(names[k]||k),fmt(v.r2)+" · n "+count(v.n_test),v.r2,null,null,lower,1,"#205096")).join("")+
      `<div class="axis">Test R² · ${fmt(lower,2)} to 1</div><p>Validation-fitted ridge regression. Higher values indicate better linear reconstruction. They cannot establish how the model uses that information. The τ observables use approximate axes.</p>` :
    noData("No archived linear probes for this run.");
  readout(id,names);
  const mode = $("frame").value;
  const repeated = data.replay?.[id]?.boosts?.[mode];
  const boosts = repeated?.gammas || r.boost[mode] || {};
  $("frame").disabled = !Object.keys(r.boost).length;
  $("boost").innerHTML = Object.keys(boosts).length ?
    table(["γ","Mean rel.","Max rel.","Mean |Δp|","Max |Δp|","Flips"],
      Object.entries(boosts).map(([g,b])=>[esc(g.replace("gamma_","")),small(b.rel_logit_err_mean),
        small(b.rel_logit_err_max),small(b.abs_prob_err_mean),small(b.abs_prob_err_max),count(b.decision_flips)]),"Boost errors") +
      (repeated ? `<p>${count(repeated.any_flips)} of ${count(repeated.n)} jets changed class at least once. Figures use ${mode==="joint_double" ? "double precision with promoted inputs and weights" : "single precision"} in the ${link(root+"reports/reviews/released-weights.md","weight replay")}.</p>` : "<p>Original test prefix. Counts of changed decisions were absent from the archived tables.</p>") +
      "<p>Relative logit errors divide by the absolute original logit plus 10⁻⁸. Small logits inflate this ratio. Δp is the change in positive probability. Only the joint transformation probes the stated symmetry.</p>" :
    noData(mode === "joint_double" && Object.keys(r.boost).length ? "No double-precision replay available." : "No archived boost sweep for this run.");
}

function small(value) {
  return !isNum(value) ? "—" : value === 0 ? "0" : Math.abs(value) < 0.0001 ? value.toExponential(2) : fmt(value,6);
}

// A model's axes always include zero. Identical structural controls stay in the table.
function ablation() {
  const {records,labels} = data.ablations;
  const key = $("ablationKey").value, record = records[key], s = record.scores;
  const edits = Object.keys(record.source.factors).filter(k=>k!=="intact");
  const values = edits.map(k=>s.states[k].difference);
  const left = Math.min(0,...values.map(v=>v.ci95[0]));
  const right = Math.max(0,...values.map(v=>v.ci95[1]));
  const margin = (right-left||1)*0.045;
  const num = n=>n===0?"0":Math.abs(n)<.0001?n.toExponential(3):fmt(n,6);
  const plot = edits.map((k,i)=>{
    const r=values[i], [a,b]=r.ci95;
    return interval(esc(labels[k]),num(r.estimate)+" ["+num(a)+", "+num(b)+"]",
      r.estimate,a,b,left-margin,right+margin,k.startsWith("half_")?"#7747ad":k.includes("+")?"#205096":"#007566");
  }).join("");
  $("ablationPlot").innerHTML =
    `<p><b>${esc(tasks[record.source.task])} · ${count(s.n)} retained of ${count(record.source.n_raw)} validation jets</b><br>
      Change in raw log loss from ${num(s.states.intact.nll)} nats per jet. Positive means worse. The two last-block control edits matched both logits on every original row.</p>`+
    plot+`<div class="axis">${num(left-margin)} to ${num(right+margin)} · axis depends on the selected classifier</div>
      <p>Pointwise 95% normal intervals use the differences on the same jets within each class. They hold class counts fixed and omit training variability. The dashed line marks zero.</p>`;
  const examples = Object.entries(s.examples);
  const rows = Object.entries(s.states).map(([k,x])=>[
    esc(labels[k]),num(x.nll),fmt(x.roc_auc,6),pct(x.accuracy),count(x.improved),count(x.harmed),
    num(x.mean_probability_error),...examples.map(([,e])=>num(e.probabilities[k])),
    ...["tn","fp","fn","tp","ties"].map(code=>count(record.decisions[k][code]))
  ]);
  $("ablationTable").innerHTML =
    `<p>Corrected and introduced count mistakes. The mean absolute change in class-one probability uses all retained validation jets. The two examples show class-one probabilities on the first retained validation row of each class.</p>`+
    table(["Edit","Loss","AUC","Accuracy","Corrected","Introduced","Mean |Δp|",
      ...examples.map(([c,e])=>"Truth "+c+" · #"+e.row),"TN","FP","FN","TP","Ties"],rows,"Changes under fixed validation interventions")+
    "<p>Additional check after M2v3. TN, FP, FN and TP are true negatives, false positives, false negatives and true positives at the same zero score cut. Ties predict class one. AUC compares ranks across cuts.</p>"+
    link(root+"results/ablations/"+encodeURIComponent(key)+".json","Source record ↗");
}

function audit() {
  const replays = Object.entries(data.replay || {});
  if (!replays.length) return;
  const rows = replays.flatMap(([k,r])=>["val","test"].map(split=>{
    const v=r[split];
    return [link(root+"results/replay/"+k+".json",k),split==="val" ? "Validation" : "Test",count(v.n),count(v.same_rows),
      count(v.changed_decisions),small(v.probability.max),count(v.inspect_rows.length)];
  }));
  $("audit-results").innerHTML = `<h3>Can released weights reproduce the archived outputs?</h3>
    <p>Each model receives the original input jets without class labels or row numbers. Exact means both logits matched. Flagged rows changed class or moved by more than 0.0001 in probability. The same jets can occur in several rows.</p>
    ${table(["Run","Split","Jets","Exact","Class changes","Max |Δp|","Flagged"],rows,"Replay against original saved predictions")}
    <p>${link(root+"reports/reviews/released-weights.md","All readouts, hardware and boost checks ↗")} ·
    ${link("https://huggingface.co/datasets/BurnyCoder/collider-ml-reproduction","Reproduction data ↗")}</p>`;
  const checks = data.verification;
  if (checks) {
    const t = checks.totals;
    const values = checks.models.map(r => [esc(r.model), r.n, r.exact, r.flagged, r.changed,
      small(r.logit), small(r.probability)]);
    $("audit-results").innerHTML += `<h3>Do the scores agree on CPU?</h3>
      <p>In a separate validation sample, ${t.flagged} of ${t.n} model–jet pairs exceeded the
      <a href="${root}reports/reviews/validation-sample-plan.md">fixed raw score tolerance</a>.
      Class decisions changed in ${t.changed} pairs. The same jets recur across models.
      The two tables use different thresholds and samples.</p>
      ${table(["Model","Pairs","Exact","Outside tolerance","Class changes","Max |Δ logit|","Max |Δp|"],
              values,"CPU sample of validation predictions")}
      <p>${link(root+"reports/reviews/independent-2026-12-29.md","Independent review and limits ↗")}</p>`;
  }
}

// Keep both sets of unsmoothed learning curves on the same drawing code.
function tracePlot(node, entries, name, palette) {
  const pts=entries.flatMap(e=>e.segment);
  // Adapt the viewBox to keep labels legible without sideways page scrolling.
  const w=Math.min(1050,Math.max(282,node.clientWidth)), h=w<550?250:330;
  const xmax=Math.max(...pts.map(v=>v[0])), ys=pts.map(v=>v[1]);
  const min=Math.min(...ys), max=Math.max(...ys);
  const pad=Math.max((max-min)*.09,.00001);
  const x = v=>63+(w-85)*v/xmax, y = v=>h-42-(h-62)*(v-min+pad)/(max-min+2*pad);
  const digitsY = max-min>20?0:max-min<.01?5:3;
  let svg="";
  for(let i=0;i<5;i++){
    const ny=min+(max-min)*i/4;
    if (max===min && i>0) break;
    svg+=`<path d="M63 ${y(ny)}H${w-22}" stroke="#d4dee8"/>
      <text x="55" y="${y(ny)+4}" text-anchor="end">${fmt(ny,digitsY)}</text>`;
  }
  const steps=w<550?2:5;
  for(let i=0;i<=steps;i++){
    const t=Math.round(xmax*i/steps);
    svg+=`<text x="${x(t)}" y="${h-21}" text-anchor="middle">${count(t)}</text>`;
  }
  for(const {id,label,segment} of entries) {
    const line=segment.map(([a,b])=>x(a)+","+y(b)).join(" ");
    svg+=`<polyline points="${line}" fill="none" stroke="${palette[id]}" stroke-width="2"/>`;
    // Dense curves still expose each logged value. SVG title must come first.
    // https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Element/title
    const dense = segment.length>80 ? ' class="trace-sample"' : "";
    svg+=segment.map(([a,b])=>
      `<circle${dense} cx="${x(a)}" cy="${y(b)}" r="3" fill="${palette[id]}"><title>${esc(label||id)} · step ${count(a)} · ${esc(name)} ${b}</title></circle>`).join("");
  }
  node.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(name)} by optimizer step" font-size="11" fill="#435875">
     ${svg}<text x="${w/2}" y="${h-3}" text-anchor="middle">Optimizer step</text></svg>`;
}

// Use the schedule for block and arm order, even while the latest block has missing cells.
function earlyComparison() {
  const d=data.early;
  if (!d) return;
  const n=Number($("earlyBlock").value);
  const rows=d.records.filter(r=>r.block===n);
  const arms=["11","00","10","01"], byArm=new Map(rows.map(r=>[r.arm,r]));
  const labels=arms.map(k=>d.labels[k]);
  const base=byArm.get("00")?.values.nll;
  const check=d.sensitivity,x=check.exposure,sample=x.seeds[n-1];
  const subset=new Map(check.cells.filter(r=>r.seed===sample.seed).map(r=>[r.arm,r.retained]));
  const difference=(key,loss,reference)=>!isNum(loss)?"—":key==="00"?"Reference":
    isNum(reference)?signed(loss-reference,6):"Pending";
  const endpoints=arms.map((k,i)=>{
    const r=byArm.get(k);
    if (!r) return [esc(labels[i]),"Pending","—","Pending","—","—","—","—","—"];
    const v=r.values;
    return [link(evidence(r),labels[i]),fmt(v.nll,6),difference(k,v.nll,base),
      fmt(subset.get(k),6),difference(k,subset.get(k),subset.get("00")),
      pct(v.accuracy),fmt(v.roc_auc,6),fmt(v.r50,2),fmt(v.r30,2)];
  });
  $("earlySummary").innerHTML=table(
    ["Enabled","Raw loss ↓","vs 00","Stricter loss ↓","vs 00","Accuracy ↑","AUC ↑","R50 ↑","R30 ↑"],endpoints,"Validation at the fixed early endpoint"
  );
  $("earlySubset").textContent=`Stricter loss uses the same ${count(x.kept[0]+x.kept[1])} jets for all seeds. We exclude signal momenta seen earlier in training or validation. For this seed, ${count(sample.shared)} original panel jets match the sampled order, which itself contains ${count(sample.train_repeats)} extra copies of signal momenta. Other metrics use the original panel.`;
  $("earlyReplay").hidden=!rows.length||!d.replay;
  if (!$("earlyReplay").hidden) {
    const checks=rows.map(r=>{
      const x=d.replay.runs[r.id];
      return [esc(d.labels[r.arm]),fmt(x.saved_auc,6),fmt(x.replayed_auc,6),
        count(x.same_rows)+" / "+count(x.n),count(x.changed_decisions),count(x.inspect_rows.length)];
    });
    $("earlyReplay").innerHTML=table(
      ["Enabled","Saved AUC","Restored AUC","Both logits exact","Flips","Flagged"],checks,"Release verification"
    )+noData("Same jets and weights. Flags cover changed decisions or absolute probability changes above 0.0001.");
  }
  $("earlyTraces").hidden=!rows.length;
  if (!rows.length) {
    for (const id of ["earlyCurve","earlyCases","earlyKey"]) $(id).replaceChildren();
    return;
  }
  const palette={"11":colors.M2v3,"00":colors.M2v2,"10":colors.B1,"01":colors.B2};
  $("earlyKey").innerHTML=arms.filter(k=>byArm.has(k)).map(k=>
    `<span class="series"><span class="chip" style="background:${palette[k]}"></span>${esc(d.labels[k])}</span>`
  ).join("");
  tracePlot($("earlyCurve"),rows.map(r=>({
    id:r.arm, label:d.labels[r.arm], segment:r.log.map(p=>[p.step,p.loss_total])
  })),"Training loss in nats per jet",palette);
  const cases=rows[0].examples.map((e,i)=>[
    count(e.row),e.label?"Top":"QCD",count(e.n),fmt(e.mass,1),
    ...arms.map(k=>fmt(byArm.get(k)?.examples[i].p,5))
  ]);
  $("earlyCases").innerHTML=`<p>First examples in each class, interleaved by source order within class.
    The last four columns show the uncalibrated probability of a top jet. Dashes mark missing fits.</p>`+
    table(["Source row","Label","Particles","Mass (GeV)",...labels],cases,"Matched validation examples and P(top)");
}

function earlyResults() {
  const d=data.early;
  if (!d) return;
  $("earlyLink").hidden=$("early").hidden=false;
  const a=d.analysis, picker=$("earlyBlock");
  picker.innerHTML=options(d.seeds.map((s,i)=>[i+1,`Block ${i+1} · ${s}`]));
  picker.value=String(d.records.at(-1)?.block||1);
  picker.onchange=earlyComparison;
  $("earlyText").textContent=`${d.records.length}/${d.total} fits, ${a.complete_blocks} complete seed blocks. We measure raw log loss once at step ${count(d.steps)} on the same ${count(d.panel.source.size)} validation jets. Lower loss is better.`;
  if (data.verification && a.complete_blocks) {
    $("earlyText").textContent += ` Both additions together beat neither in ${data.verification.wins}/${a.complete_blocks} blocks. This comparison differs from the interaction below.`;
  }
  earlyComparison();
  const box=$("earlyEffects");
  if (!a.tests) {
    box.innerHTML=noData("Formal tests are withheld until all seed blocks are complete.");
    return;
  }
  const tests=["C","P","CP"].map(k=>{
    const t=a.tests[k], v=a.contrasts[k], sub=d.sensitivity.contrasts[k];
    return [esc(d.effects[k]),signed(v.mean,6),sub?signed(sub.retained_mean,6):"—",
      isNum(sub?.changes)?String(sub.changes):"—",fmt(v.sd,6),v.jet.ci95.map(x=>signed(x,6)).join(" to "),
      t.negative+"/"+t.nonzero,fmt(t.p_holm,6),esc(t.direction||"Unresolved")+(sub?.changed_mean?" · original panel only":"")];
  });
  box.innerHTML=`<h3>How consistent is the change in loss?</h3>
    <p>Main effects average the change from enabling one component with the other on and off. Negative favors enabling it. The interaction is the coupling effect with pair bias minus that without it.</p>`+
    table(["Effect","Mean","Stricter mean","Sign changes","Seed SD","Jet 95% interval","Negative / non-tied","Holm p","Direction"],tests,"Differences over training seeds")+
    noData("The stricter means and counts of changed seed signs are descriptive. All tests use the original panel. We test signs across seeds, adjusting for three comparisons. A direction also requires agreement with the mean. Intervals describe jet sampling for fixed fits. They omit seed uncertainty.");
}

// Keep short driver windows separate from allocator peaks in the optimizer logs.
function observations() {
  const u=data.resources;
  if (!u) { $("resourceDetails").hidden=true;return; }
  const names={"qg-interrupted":"QG interrupted · prior","qg-start":"QG first quarter · prior",
    "qg-fit":"QG training · prior","qg-eval":"QG assessment · prior","qg-m4a":"M4a transfer · ours",
    "qg-slim":"Slim transfer · prior","top-replay":"Early validation replay · all released Top fits"};
  for (const r of data.early?.records||[]) {
    names["early-"+String(r.cell).padStart(2,"0")]="Top "+r.seed+" · "+data.early.labels[r.arm];
  }
  const rows=Object.entries(u.traces).map(([k,r])=>[
    esc(names[k]||k),count(r.count),fmt(r.span/60,1),fmt(r.gpu.mean,1),fmt(r.used_gib.mean,2),fmt(r.used_gib.max,2),
    fmt(r.process_cpu.mean,1),fmt(r.host_cpu.mean,1),fmt(r.rss_gib.mean,2),fmt(r.host_ram_gib.mean,2)]);
  $("resourceTable").innerHTML=`<p>First ${count(u.through)} updates of the fresh QG baseline · median GPU activity
    ${fmt(u.regular.gpu.median,1)}% at regular readings vs ${fmt(u.logged.median,1)}% at training logs.
    The sampling schedules cover different parts of the workload. Table entries are sample means unless labeled.
    GPU readings include other applications. Memory is in GiB. CPU is a share of all logical CPUs.
    ${u.traces["qg-eval"] ? "Pythia assessment monitoring began partway through validation. Evaluation windows include statistical calculations." : ""}</p>`+
    table(["Observed run","Samples","Span (min)","GPU %","VRAM","VRAM max","Process CPU %","Host CPU %","Process RAM","Host RAM"],
      rows,"Independent hardware observations");
}

// The first update after a resume can repeat a step or advance monotonically.
// In results/_provenance.json the last occurrence of that next logged step
// belongs to the resumed run. Keep both visits when earlier work was repeated.
function loggedSegments(points, resumes) {
  const breaks = new Set();
  for (const step of resumes || []) {
    const next = points.find(([x])=>x>step);
    if (next) breaks.add(points.findLastIndex(([x])=>x===next[0]));
  }
  const segments = [];
  for (const [i,[x,y]] of points.entries()) {
    if (!isNum(y)) continue;
    if (!segments.length || breaks.has(i) || x<=segments.at(-1).at(-1)[0]) segments.push([]);
    segments.at(-1).push([x,y]);
  }
  return segments;
}

// Use every logged point. Do not extrapolate paused runs.
function curves() {
  const task = $("curveTask").value, metric = $("curveMetric").value;
  const logs = {...data.logs}, f=data.qg.fit, u=data.resources;
  if (u) logs.slim = {training:f?.train||u.train, validation:f?.validation||u.rows,
    best_step:f?.best_step,latest_step:f?.total_steps,last_log_step:f?.train.at(-1)?.[0],peak_allocated_gib:f?.peaks?.vram_peak_gb,
    max_sampled_system_ram_gib:f?.peaks?.ram_used_gb};
  const keys = Object.keys(logs).filter(k=>(["M4a","B5a","slim"].includes(k)?"qg_exp":"top")===task);
  $("curveKeys").innerHTML = keys.map(k=>`<button type="button" data-key="${k}" aria-pressed="${visible.has(k)}">
    <span class="chip" style="background:${colors[k]}"></span>${esc(runName(k))}${k==="M1"?" · paused":""}</button>`).join("");
  const ids = keys.filter(k=>visible.has(k)), entries = [];
  for (const id of ids) {
    const log = logs[id];
    const points = metric==="loss_total"?log.training:log.validation.map(e=>[e.step,e[metric]]);
    const segments = loggedSegments(points,log.resumed_at);
    segments.forEach((segment,i)=>entries.push({id,segment,
      label:runName(id)+(segments.length>1 ? " · segment "+(i+1) : "")}));
  }
  const pts=entries.flatMap(e=>e.segment);
  if (!pts.length) {
    $("curve").innerHTML = noData("Select a recorded series to plot.");
    $("curveNote").textContent = "";
    $("logTable").replaceChildren();
    return;
  }
  const unit = metric.includes("loss") ? " (nats per jet)" : metric==="val_accuracy" ? " (fraction)" : "";
  const name = $("curveMetric").selectedOptions[0].textContent + unit;
  tracePlot($("curve"),entries,name,colors);
  $("curveNote").textContent = `${name} · unsmoothed logged values, vertical axis zoomed. Prefix sizes and recipes differ. Historical losses are sampled optimizer steps. M1 and B5a are paused. C1b reused M2v2.`;
  if (entries.length>ids.length) $("curveNote").textContent+=" Lines break at recorded restarts. Repeated steps appear in both segments.";
  if (ids.some(k=>logs[k].last_log_step>logs[k].latest_step)) $("curveNote").textContent+=" The training logs extend beyond the last saved checkpoint for some runs.";
  if (ids.includes("M2v3")) {
    const [step]=data.logs.M2v3.resumed_at;
    const {M2v3:a,B2:b}=data.exposure;
    const visits=a.visits.length-1;
    $("curveNote").textContent+=` M2v3 (ours) reshuffled after step ${count(step)}. At selection our reconstruction gives ${count(a.visits[visits])} rows seen ${visits} times versus ${count(b.visits[visits]??0)} for B2 (prior, widened here). The original row order was not logged.`;
  }
  if (ids.includes("slim") && !f) $("curveNote").textContent+=` The new prior baseline is a saved snapshot through update ${count(u.through)} of ${count(u.steps)}. No test result yet.`;
  $("logTable").innerHTML = table(["Run","Validation jets","Best step","Latest saved","Last logged step","Peak alloc. GiB","System RAM max GiB","Mean system CPU %"],
    ids.map(k=>{const l=logs[k];return [esc(runName(k)),count(runs[k]?.prefix??l.validation[0]?.val_n),count(l.best_step),count(l.latest_step),count(l.last_log_step),fmt(l.peak_allocated_gib,2),
      fmt(l.max_sampled_system_ram_gib,2),fmt(l.mean_sampled_cpu_percent,1)];}),"Training history") +
    table(["Run","Step","Val. loss","Accuracy","AUC","R50","R30"],ids.flatMap(k=>logs[k].validation.map(e=>
      [esc(runName(k)),count(e.step),fmt(e.val_loss,5),pct(e.val_accuracy),fmt(e.val_roc_auc,6),fmt(e.val_r50,2),fmt(e.val_r30,2)])),"Validation checkpoints");
}

// A changes checkpoint choice. The primary panel B estimate always uses the last step.
function controls() {
  const c=data.controls;
  if (!c) { $("label-study").hidden=true; return; }
  const {schedule,records,steps,inputs}=c;
  const done=records.filter(r=>r.assessment);
  $("controlCell").innerHTML=options(schedule.map(i=>[i.cell,`${i.cell} · ${i.seed} / ${i.perm} · ${i.status}`]));
  $("controlStatus").textContent=`${records.length} of ${schedule.length} fits frozen · ${done.length} assessed. A chooses between the trained states. B measures every state on ${count(inputs.size)} different validation jets after removing repeated inputs and training matches. The groups share cell 1. The original C1a failure stands.`;
  if (done.length) {
    const marks=done.map(r=>{
      const last=r.assessment[steps.at(-1)].bootstrap.roc_auc;
      return interval(`Cell ${r.cell} · ${r.config.seed} / ${r.config.data.control_seed}`,
        `${fmt(last.estimate)} [${fmt(last.ci95_low)}, ${fmt(last.ci95_high)}]`,
        last.estimate,last.ci95_low,last.ci95_high,0,1,colors.M2v3,0.5);
    }).join("");
    $("controlOverview").innerHTML=`<h3>Final B AUC · ${count(steps.at(-1))} steps</h3>
      <p>Scale 0 to 1. The dashed line marks AUC 0.5. The 95% intervals resample jets at fixed weights. Values outside ${c.band.join("–")} can go in either direction.</p>${marks}`;
  }
  $("controlCell").onchange=controlDetail;
  controlDetail();
}

// Compare all three states on the same panel. SD describes random reassignments of labels.
function rankReference(record) {
  const {steps,ranks}=data.controls;
  if (!ranks) return "";
  const group=ranks.groups.joint;
  const keys=steps.map(s=>[count(s)+" steps","cell"+record.cell+"_"+s]);
  keys.push(["Our control C1a","C1a"],["Our M2v3","M2v3"]);
  const rows=keys.map(([label,key])=>{
    const r=ranks.states[key];
    return [label,fmt(r.observed,6), ...["global","mass","count","joint"].map(k=>fmt(r[k].mean,6)),
      fmt(r.joint.sd,6),signed(r.joint.residual,6)];
  });
  return `<h3>Shuffle the evaluation labels · cell ${record.cell}</h3>
    <p>Keep scores fixed on B. Each reference mean preserves the class counts within its bins.
    Mass uses 10 GeV bins, count uses exact multiplicity and joint uses 10 GeV by 5 particles.
    Only ${count(group.exchangeable_rows)} jets can switch labels in the joint calculation.</p>
    ${table(["State","Observed AUC","Unrestricted","Mass","Count","Joint","Joint SD","Observed − joint"],
      rows,"Pooled AUC and permutation means")}
    <p>The SD describes possible label assignments at fixed scores. The last two rows reuse archived
    predictions. Our true-label M2v3 selection overlapped B. A remaining difference has several possible
    explanations and cannot establish or exclude leakage.
    ${link(root+"reports/reviews/control-ranking.md","All states, assumptions and checks ↗")}</p>`;
}

// Compare eager first-batch statistics with the log and count all prediction mismatches.
function controlReplay(r) {
  const x = data.controls.replay?.runs[r.run_id];
  if (!x) return "";
  const first = x.first;
  const checks = Object.values(x.panels).flatMap(s=>Object.values(s));
  const sumField = name=>count(checks.reduce((n,s)=>n+s[name],0));
  const rows=["assigned","original"].map(name=>{
    const f=first[name];
    return [name==="assigned"?"Training permutation":"Original labels",fmt(f.loss_ce,6),
      fmt(f.grad_norm,5),f.loss_error.toExponential(2),f.norm_error.toExponential(2),f.matches?"Yes":"No"];
  });
  return `<details><summary>Check the loss and released parameters</summary>
    <p>On the first ${count(first.n)} training jets the permutation changed ${count(first.different_targets)} labels.
    The log recorded loss ${fmt(first.logged.loss_ce,6)} and gradient norm ${fmt(first.logged.grad_norm,5)}
    before clipping. The same jets and initial parameters were used for both comparisons.</p>
    ${table(["Targets","Loss","Norm","Absolute loss error","Absolute norm error","Both within tolerance"],rows,"First update")}
    <p>Replaying A and B across the three states reproduced ${sumField("same_rows")}/${sumField("n")}
    predictions exactly, with ${sumField("changed_decisions")} class changes.
    This checks the first batch and released states. Other updates and historical targets cannot be inferred from this alone.
    ${link(root+"reports/reviews/validation-controls.md#which-targets-drove-the-first-update","Evidence and tolerances ↗")}</p></details>`;
}

function controlDetail() {
  const {steps,records}=data.controls;
  const r=records.find(d=>d.cell===Number($("controlCell").value));
  if (!r) {
    $("controlDetail").innerHTML=noData("This cell is in the fixed schedule. No fitted states have been published for it yet.");
    return;
  }
  const a=r.selection,b=r.assessment;
  const rows=steps.map(s=>{
    const m=b?.[s], ref=m?.permuted_auc.range95;
    return [count(s),fmt(a.states[s].roc_auc,6),fmt(a.states[s].filtered_auc,6),fmt(m?.roc_auc,6),
      fmt(m?.nll,6),fmt(m?.brier,6),fmt(m?.log_odds_sd,6),
      ref?`[${fmt(ref[0])}, ${fmt(ref[1])}]`:"—"];
  });
  const ex=r.assessment_examples||r.selection_examples;
  const diff=b?.selected_minus_final;
  const sample=ex[0][0];
  const label=b?"B":"A";
  const q=b?r.assessment_positive/data.controls.inputs.size:0;
  const entropy=q>0&&q<1?-q*Math.log(q)-(1-q)*Math.log1p(-q):0;
  const prevalence=b?`<p>Fixed step · ${fmt(b[steps.at(-1)].class_one_fraction*100,3)}% predicted top.
    A constant 50% prediction gives loss ${fmt(Math.LN2,7)}. Fitting a constant to the panel’s
    own ${fmt(q*100,4)}% top fraction gives ${fmt(entropy,7)}.
    The latter is a post hoc reference that uses B labels and played no role in the fit or selection.</p>`:"";
  $("controlDetail").innerHTML=`<p><b>Cell ${r.cell}</b> · A chose step ${count(a.selected)}. Filtered A chose ${count(a.filtered_selected)}.
    ${b?`Selected minus final B AUC was ${signed(diff.estimate,6)} [${fmt(diff.ci95_low,6)}, ${fmt(diff.ci95_high,6)}].`:"B assessment is pending."}</p>
    ${table(["Step","A AUC","Filtered A","B AUC","B loss","B Brier","B log-odds SD","Label reference"],rows,"Negative control by training step")}
    <p>The reference is the central 95% of AUCs after randomly reassigning B labels to fixed scores. Loss is raw negative log likelihood in nats. Small scores can still order jets.</p>
    ${prevalence}
    ${controlReplay(r)}
    ${rankReference(r)}
    <div class="two-col"><div class="jet">${jet(sample,null,ex[0])}</div><div>
    <h3>First ${label} jet · #${count(sample.index)}</h3>
    <p>True class ${esc(sample.true_name)} · ${fmt(sample.jet_mass,2)} GeV · ${count(sample.constituents.length)} of ${count(sample.multiplicity)} particles shown. Area follows transverse momentum.</p>
    ${table(["Step","P(top)","Decision"],steps.map(s=>[count(s),fmt(ex[s][0].probabilities[1],5),esc(ex[s][0].pred_name)]),"Control example probabilities")}
    <p>${link(root+"reports/experiments/"+encodeURIComponent(r.run_id)+"/experiment.md","Per-run evidence ↗")}</p></div></div>`;
}

// Compare the same eligible rows before and after case-weighting within strata.
// The source contains DeLong intervals and no estimates from a fresh training run.
function inputComparison() {
  const box = $("inputFindings"), detail = $("inputPhysics");
  const task = $("inputTask").value, bin = $("inputBins").value;
  const evidence = data.inputs?.conditional?.[task];
  const support = evidence?.[bin], domain = data.inputs?.physical?.[task];
  if (!support || !domain) {
    box.innerHTML = noData("No verified comparison for this panel.");
    detail.textContent = "";
    return;
  }
  const descriptors = {mass:"10 GeV mass bins",multiplicity:"the exact particle count",joint:"10 GeV mass bins and groups of five particles"};
  const labels = {mass:"Higher mass",proximity:"Closer to 172.5 GeV",count:"More particles",
    negative_mass:"Lower mass",negative_count:"Fewer particles",difference:"M2v3 (ours) − B2 (prior, widened)"};
  const [neg,pos] = support.included, [n0,n1] = evidence.class_counts;
  const [background,signal] = task==="top" ? ["QCD","top"] : ["gluon","quark"];
  const rows = Object.entries(support.adjusted).map(([key,v])=>{
    const prec = key==="difference"?signed:fmt;
    const ci = v.interval ? `[${prec(v.interval[0],6)}, ${prec(v.interval[1],6)}]` : "Zero estimated variance";
    return [esc(labels[key] || (data.attribution.roles[key]?runName(key):key)),prec(support.pooled[key].auc,6),prec(v.auc,6),ci,prec(evidence.full[key].auc,6)];
  });
  box.innerHTML = `<p class="note">With ${descriptors[bin]}, ${count(support.strata)} of ${count(support.total_strata)}
    bins have at least 50 jets per class. These bins retain ${count(neg)} of ${count(n0)} ${background} jets
    and ${count(pos)} of ${count(n1)} ${signal} jets.</p>`+
    table(["Ranking","Eligible pooled","Within bins","Within bins · 95% CI","All filtered"],rows,"ROC AUC by sample and weighting")+
    `<p>The final column includes jets outside eligible bins. Changing bin definitions changes the sample.
    Finer variation within bins can still be predictive. ${task==="top"?"C1a is the failed shuffled-label control.":"The simple rankings use no fit. See Simulations for the independent follow-up."}</p>`;
  const physical = Object.entries(domain).map(([name,v])=>[
    esc(name), count(v.jets), count(v.particles), count(v.spacelike_constituents), count(v.fallback),count(v.fallback_with_pairs)
  ]);
  const pairs = domain.test.pairs;
  const errors = Object.entries(pairs.absolute_log_errors).map(([key,v])=>[
    esc(key.replace("_"," ")),small(v.median),small(v.p99),small(v.max),small(v.max_no_spacelike)
  ]);
  detail.innerHTML = `<p>Some stored momenta have slightly negative squared mass. A jet without a valid rest frame uses the identity transform. Only a jet with two or more particles can contribute an off-diagonal pair.</p>`+
    table(["Split","Jets","Particles","Particles with p² < 0","Fallback jets","Fallbacks with pairs"],physical,"Physical domain")+
    `<p>On ${count(pairs.n)} pairs from the first ${count(pairs.jets)} test jets, compare the logarithm of the regularized pair mass squared with a direct calculation using the corresponding floor or offset. The final column is an extra check after observing the extremes.</p>`+
    table(["Feature","Median |error|","99th percentile","Maximum","Max if both p² ≥ 0"],errors,"Absolute log-mass feature differences");
}

// Use the full integer support and common axes, including both classes when choosing the range.
function simCounts() {
  const sources = data.qg.sources, label = $("simLabel").value;
  const keys = ["pythia","herwig"], names = ["Pythia","Herwig"];
  const all = keys.flatMap(k=>Object.values(sources[k].multiplicity));
  const top = Math.ceil(Math.max(...all.map(s=>100*Math.max(...s.histogram)/s.n)));
  const last = Math.ceil(Math.max(...all.map(s=>s.max))/20)*20;
  const x = n=>35+n*340/last, y = p=>167-144*p/top;
  $("simCounts").innerHTML = keys.map((k,i)=>{
    const r = sources[k], dist = r.multiplicity[label];
    const points = dist.histogram.map((n,j)=>x(j)+","+y(100*n/dist.n)).join(" ");
    const rows = Array.from({length:top+1},(_,v)=>`<line x1="35" y1="${y(v)}" x2="375" y2="${y(v)}" stroke="#d8e3ec"/>
      <text x="29" y="${y(v)+4}" text-anchor="end">${v}%</text>`).join("");
    const ticks = Array.from({length:last/20+1},(_,j)=>`<text x="${x(j*20)}" y="185" text-anchor="middle">${j*20}</text>`).join("");
    return `<div class="pair"><div class="pair-heading"><h3>${names[i]} · ${esc(label)}</h3>
      <small>${count(dist.n)} jets</small></div>
      <svg viewBox="0 0 400 212" role="img" aria-label="${names[i]} particle counts for ${esc(label)} jets, mean ${fmt(dist.mean,2)}, median ${fmt(dist.median,1)}">
        <g fill="#425879" font-size="12">${rows}${ticks}<text x="207" y="205" text-anchor="middle">Constituents per jet</text></g>
        <polyline points="${points}" fill="none" stroke="${i?colors.M2v2:colors.M4a}" stroke-width="2.2"/>
      </svg><div class="pair-row"><b>Mean ${fmt(dist.mean,2)} · Median ${fmt(dist.median,1)}</b><span>Above cap ${count(dist.above_cap)}</span></div>
      <p>Negative count AUC across both classes <b>${fmt(r.count_auc,6)}</b></p></div>`;
  }).join("");
}

const simNames = {m4a:"M4a (ours)", slim:"L-GATr-slim (prior)", paired:"M4a (ours) − slim (prior)", herwig:"Herwig", pythia:"Pythia"};
function simThreshold() {
  const t = data.qg.transfer, rate = $("simTarget").value;
  const rows = Object.entries(t.cuts).flatMap(([k,rates])=>{
    const cut = rates[rate];
    const cell = r=>`${count(r.pass)}/${count(r.n)} · ${pct(r.estimate)} [${r.ci95.map(pct).join(", ")}]`;
    return ["pythia","herwig"].map(g=>[simNames[k],simNames[g],fmt(cut.threshold,7),
      cell(cut[g].quark),cell(cut[g].gluon)]);
  });
  $("simCuts").innerHTML = table(["Model","Test","Cut","Quarks passing","Gluons passing"],rows,"Fixed validation cuts")+
    "<p>Use the score of the quark at the requested descending rank in Pythia validation. Include all ties. The score is the quark logit minus the gluon logit. Brackets give pointwise 95% Wilson intervals at this cut.</p>";
}

function simResults() {
  if (!data.qg) {
    $("generators").hidden = true;
    return;
  }
  $("simLabel").onchange = simCounts;
  simCounts();
  const {fit,comparison:c,transfer:t,recovery:r} = data.qg;
  const box = $("simModels");
  const replay = r ? `<p>An interruption before the first checkpoint required replay from initialization. All ${count(r.rows)} logged updates through step ${count(r.last)} matched at saved precision. <a href="https://github.com/BurnyCoder/collider-physics-machine-learning/blob/main/reports/reviews/qg-precheckpoint.md">Recovery evidence</a></p>` : "";
  if (!fit) {
    box.innerHTML = noData("B5a (prior) is paused. A fresh L-GATr-slim (prior) fit has begun. Validation selection and external evaluation are pending.") + replay;
    return;
  }
  box.innerHTML = `<h3>A new same-width baseline</h3>
    <p>Fresh slim training on Pythia used ${count(fit.total_steps)} updates. Validation AUC peaked at ${fmt(Math.max(...fit.validation_aucs),6)} on step ${count(fit.best_step)}. The older B5a fit stays paused.</p>` + replay;
  if (!c) {
    box.insertAdjacentHTML("beforeend",noData("Frozen test assessment pending."));
    return;
  }
  const metrics = Object.keys(measures), rows=[], cases=[];
  function append(domain, scores, examples) {
    for (const [k,v] of Object.entries(scores)) {
      rows.push([simNames[domain],simNames[k],...metrics.map(m=>fmt(v[m],digits(m)))]);
    }
    for (const e of examples) {
      cases.push([simNames[domain],count(e.row),e.label?"Quark":"Gluon",fmt(e.mass,2),fmt(e.quark.m4a,6),fmt(e.quark.slim,6)]);
    }
  }
  append("pythia",{m4a:c.m4a,slim:c.slim},c.examples);
  const gap = r=>signed(r.estimate,6)+" ["+fmt(r.ci95_low,6)+", "+fmt(r.ci95_high,6)+"]";
  const losses = [["Pythia",simNames.paired,gap(c.paired.nll)]];
  if (t) {
    append("herwig",Object.fromEntries(Object.keys(t.cuts).map(k=>[k,t.herwig[k].values])),t.examples);
    if (t.herwig.paired) losses.push(["Herwig",simNames.paired,gap(t.herwig.paired.intervals.nll)]);
    for (const [name,r] of Object.entries(t.changes)) losses.push(["Herwig − Pythia",simNames[name],gap(r.intervals.nll)]);
    $("simOperating").hidden = false;
    $("simTarget").innerHTML = options(Object.keys(t.cuts.m4a).sort((a,b)=>b-a).map(k=>[k,k+"%"]));
    $("simTarget").onchange = simThreshold;
    simThreshold();
  }
  $("simExamples").hidden = false;
  $("simCases").innerHTML = table(["Simulation","Row","Label","Mass (GeV)","M4a (ours) P(quark)","Slim (prior) P(quark)"],cases,"First four retained examples by class")+
    "<p>Rows identify the first four examples of each class within each test sample. A dash means pending. The analysis assumes independent samples across simulations.</p>";
  box.insertAdjacentHTML("beforeend",
    table(["Test","Model",...Object.values(measures)],rows,"QG model performance")+
    "<p>Loss is in nats per jet. Accuracy is a fraction. Raw and scaled binned calibration errors are descriptive. For scaled loss and calibration error each model keeps its own Pythia validation temperature. Rejection uses interpolated points on each test ROC curve.</p>"+
    table(["Sample or change","Model or difference","Raw loss change (nats) · pointwise 95%"],losses,"QG loss contrasts")+
    "<p>Negative M4a minus slim favors M4a. Positive Herwig minus Pythia means higher loss on Herwig for one model. For the gap, it means the comparison shifted toward slim. Resampling pairs jets within each simulation and holds fitted parameters fixed. One training seed cannot measure variation over fits.</p>"+
    (t?.herwig.slim?"":noData(t?"Slim assessment on Herwig pending.":"Herwig assessments pending.")));
}

function render() {
  const m = runs.M2v3;
  $("verdict").textContent = `M2v3 (ours) improved accuracy (${pct(m.full.accuracy)} vs ${pct(runs.B2.full.accuracy)}), ranking and log loss over B2 (prior, widened here). Training took longer and binned calibration error was higher. The larger bootstrap favors our model at R50. R30 and both rejection comparisons with B1 (prior) are unresolved. One benchmark training seed, repeated inputs and a failed shuffle control (AUC ${fmt(runs.C1a.full.roc_auc,6)} outside 0.49–0.51) limit the claim.`;
  const q = data.qg?.comparison;
  if (q) {
    const gap = q.paired.nll;
    $("verdict").textContent += " On Pythia quark–gluon jets, raw loss was " +
      fmt(q.m4a.nll,6)+" for M4a (ours) vs "+fmt(q.slim.nll,6)+" for the same-width L-GATr-slim (prior). " +
      "Lower is better. The paired 95% interval for our loss minus theirs was ["+
      fmt(gap.ci95_low,6)+", "+fmt(gap.ci95_high,6)+"] nats per jet.";
  }
  const s = m.samples[1];
  $("preview").innerHTML = jet(s,"M2v3");
  $("previewLabel").textContent = `Test jet #${s.index} · ${s.true_name} · P(top) ${runName("M2v3")} ${fmt(s.probabilities[1],5)} vs ${runName("B2")} ${fmt(runs.B2.samples[1].probabilities[1],5)} ↘`;
  $("diagnostic").innerHTML = options(Object.entries(runs).map(([k,r])=>[k,runName(k)+" · "+r.label]));
  $("screen").innerHTML = `<p>Early screens were validation-only. Individual raw histories are missing for most of them. ${link(root+"reports/experiments/t1_stage1_screening/experiment.md","View all ablations and learning rates ↗")}</p>`;
  $("content").hidden = false;
  $("status").hidden = true;
  paired(); benchmarks(); events(); diagnostics(); audit(); controls(); curves(); observations(); inputComparison();
  simResults(); earlyResults();
  const edits = Object.keys(data.ablations?.records||{});
  if (edits.length) {
    $("ablation").hidden = $("ablationLink").hidden = false;
    $("ablationKey").innerHTML = options(edits.map(k=>[k,runName(k)+" · "+runs[k].label]));
    $("ablationKey").onchange = ablation;
    ablation();
  }
  for (const id of ["inputTask","inputBins"]) $(id).onchange = inputComparison;
  $("candidate").onchange = $("baseline").onchange = paired;
  for (const id of ["dataset","source","panel","metric"]) $(id).onchange = benchmarks;
  for (const id of ["frame","diagnostic","readoutTarget"]) $(id).onchange = diagnostics;
  $("exampleSet").onchange = ()=>{example=0; events();};
  $("eventButtons").onclick = e=>{
    const button = e.target.closest("button");
    if (!button) return;
    example=Number(button.dataset.index); events();
    $("eventButtons").children[example].focus({preventScroll:true});
  };
  $("preview").parentElement.onclick = ()=>{$("exampleSet").value="M2v3";example=1;events();};
  $("curveKeys").onclick = e=>{
    const k=e.target.closest("button")?.dataset.key;
    if (!k) return;
    if (visible.has(k)) visible.delete(k); else visible.add(k);
    curves();
    $("curveKeys").querySelector(`[data-key="${k}"]`).focus({preventScroll:true});
  };
  $("curveTask").onchange = ()=>{
    visible = new Set($("curveTask").value==="top"?["M2v3","B2","B1","M2v2"]:["M4a","B5a","slim"]);
    curves();
  };
  $("curveMetric").onchange=curves;
  window.addEventListener("resize",()=>{curves();earlyComparison();});
}

// Revalidate the exact release linked in the footer. See https://developer.mozilla.org/en-US/docs/Web/API/Request/cache
fetch($("rawResults").href, {cache:"no-cache"}).then(res=>{
  if (!res.ok) throw Error("Missing results");
  return res.json();
}).then(d=>{data=d;runs=d.runs;render();}).catch(error=>{
  console.error(error);
  $("content").hidden = true;
  $("status").hidden = false;
  $("status").textContent = "Results could not be loaded. Serve this folder over HTTP with its matching data.json or read the linked paper.";
});
