// Trang "Results": đọc /api/results và /api/history, vẽ benchmark, kết quả test, đường train, ảnh sai.
import { categoryAxis, draw, legend, referenceLine, tooltipRows, valueAxis } from "./charts.js";
import { el, emptyState, getJSON, imageURL, int, num, numbers, pct, segmented, stem, table } from "./util.js";

const SCORES = {
  acc: { label: "Accuracy", fmt: (v) => pct(v, 0), tip: (v) => pct(v, 1) },
  bacc: { label: "Balanced accuracy", fmt: (v) => pct(v, 0), tip: (v) => pct(v, 1) },
  auc: { label: "ROC AUC", fmt: (v) => num(v, 2), tip: (v) => num(v, 3) },
};
const BENCH_COMMAND = 'python -m src.benchmark --models "models/*.keras" "models/*.pt" --test';
const TEST_COMMAND = "python -m src.evaluate --model models/best_model.keras --split test";

let loaded = false;

export async function renderResults() {
  if (loaded) return;
  const body = document.getElementById("results-body");
  body.replaceChildren(el("p", { class: "loading" }, "Loading results…"));
  let r;
  try {
    r = await getJSON("/api/results");
  } catch (err) {
    body.replaceChildren(emptyState(`Cannot load results: ${err.message}`));
    return;
  }
  loaded = true;
  renderHead(r);

  const later = []; // biểu đồ chỉ vẽ được sau khi phần tử đã nằm trên trang
  body.replaceChildren(
    r.benchmark ? compareBlock(r, later) : section("Every model we trained", emptyState("No benchmark yet.", BENCH_COMMAND)),
    r.test ? decideBlock(r.test, later) : section("How the chosen model decides", emptyState("No test results yet.", TEST_COMMAND)),
    trainingBlock(r, later),
    r.test ? mistakesBlock(r.test) : "",
  );
  later.forEach((fn) => fn());
}

// ---------------- phần đầu trang ----------------
function renderHead(r) {
  const t = r.test;
  document.getElementById("results-title").textContent = t
    ? `Right on ${t.correct} of ${t.n} photos it had never seen`
    : "Results";
  const chosen = r.chosen ? `${r.chosen.name} (${r.chosen.file})` : "best_model";
  document.getElementById("results-lede").textContent =
    `The chosen model is ${chosen}. The test photos were set aside before training: ` +
    "they were not used to fit the model, to pick it, or to tune its threshold.";
  const stats = document.getElementById("results-stats");
  if (!t) return stats.replaceChildren();
  const items = [
    ["Accuracy", pct(t.accuracy)],
    ["Balanced accuracy", pct(t.balanced_accuracy)],
    ["ROC AUC", num(t.roc_auc)],
    ["Macro F1", num(t.macro_f1)],
    ["Threshold", num(t.threshold, 2)],
  ];
  stats.replaceChildren(...items.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v))));
}

function section(title, ...children) {
  return el("section", { class: "block" }, el("div", { class: "block-head" }, el("div", {}, el("h2", {}, title))), ...children);
}

function panel(title, sub, ...children) {
  return el("figure", { class: "panel" }, el("div", { class: "panel-head" }, el("div", {}, el("h3", {}, title), sub ? el("p", { class: "sub" }, sub) : null)), ...children);
}

// ---------------- so sánh các model ----------------
function compareBlock(r, later) {
  const rows = r.benchmark;
  const hasTest = r.has_test_scores;
  const names = rows.map((m) => (m.rank === 1 ? `${m.name}, chosen` : m.name));

  const scoresNode = el("div", { class: "chart" });
  const speedNode = el("div", { class: "chart" });
  let metric = "acc";

  const drawScores = () => {
    const s = SCORES[metric];
    const series = [["Validation", `val_${metric}`, "muted"], ...(hasTest ? [["Test", `test_${metric}`, "ink"]] : [])];
    const values = series.flatMap(([, col]) => rows.map((m) => m[col]));
    const min = Math.floor((Math.min(...values) - 0.01) * 20) / 20;
    const best = rows.reduce((a, b) => (b[series.at(-1)[1]] > a[series.at(-1)[1]] ? b : a));
    draw(scoresNode, `${s.label} of each model on validation${hasTest ? " and test" : ""} photos; ${best.name} is highest on ${series.at(-1)[0].toLowerCase()}`, (t) => ({
      legend: legend(t, { icon: "circle" }),
      grid: { left: 8, right: 24, top: 40, bottom: 8, containLabel: true },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow", shadowStyle: { color: t.grid, opacity: 0.6 } },
        formatter: (ps) => tooltipRows(ps[0].name, ps.map((p) => ({ color: p.color, value: s.tip(p.value[0] ?? p.value), name: p.seriesName }))),
      },
      xAxis: valueAxis(t, { min, max: 1, interval: 0.05, axisLabel: { formatter: s.fmt } }),
      yAxis: categoryAxis(t, { data: names, inverse: true, axisLine: { show: false } }),
      series: series.map(([name, col, color]) => ({
        type: "scatter",
        name,
        data: rows.map((m) => m[col]),
        symbolSize: 13,
        itemStyle: { color: t[color], borderColor: t.surface, borderWidth: 2, opacity: 1 },
        emphasis: { scale: 1.3 },
      })),
    }));
  };

  later.push(drawScores, () => {
    const fastest = rows.reduce((a, b) => (b.ms_per_image < a.ms_per_image ? b : a));
    draw(speedNode, `Milliseconds per photo for each model; ${fastest.name} is the fastest`, (t) => ({
      grid: { left: 8, right: 56, top: 8, bottom: 8, containLabel: true },
      tooltip: {
        trigger: "item",
        formatter: (p) => tooltipRows(p.name, [{ color: t.ink, value: `${Math.round(p.value)} ms`, name: "per photo" }]),
      },
      xAxis: valueAxis(t, { splitNumber: 3, axisLabel: { formatter: (v) => `${v} ms` } }),
      yAxis: categoryAxis(t, { data: names, inverse: true, axisLine: { show: false } }),
      series: [{
        type: "bar",
        data: rows.map((m) => m.ms_per_image),
        barMaxWidth: 20,
        itemStyle: { color: t.ink, borderRadius: [0, 4, 4, 0] },
        label: { show: true, position: "right", color: t.ink2, formatter: (p) => `${Math.round(p.value)} ms` },
      }],
    }));
  });

  const picker = segmented(
    "Score shown",
    Object.entries(SCORES).map(([value, s]) => ({ value, label: s.label })),
    metric,
    (v) => { metric = v; drawScores(); },
  );

  const columns = [
    { key: "rank", label: "Rank", num: true },
    { key: "name", label: "Model", format: (v, m) => (m.rank === 1 ? `${v}, chosen` : v) },
    { key: "framework", label: "Framework" },
    { key: "params_M", label: "Parameters", num: true, format: (v) => `${num(v, 1)} M` },
    { key: "size_mb", label: "File size", num: true, format: (v) => `${Math.round(v)} MB` },
    { key: "threshold", label: "Threshold", num: true, format: (v) => num(v, 2) },
    { key: "val_acc", label: "Val accuracy", num: true, format: (v) => pct(v) },
    { key: "val_auc", label: "Val AUC", num: true, format: (v) => num(v) },
    ...(hasTest ? [
      { key: "test_acc", label: "Test accuracy", num: true, format: (v) => pct(v) },
      { key: "test_auc", label: "Test AUC", num: true, format: (v) => num(v) },
    ] : []),
    { key: "ms_per_image", label: "Time per photo", num: true, format: (v) => `${Math.round(v)} ms` },
  ];

  return el(
    "section",
    { class: "block", "aria-labelledby": "compare-title" },
    el(
      "div",
      { class: "block-head" },
      el("div", {},
        el("h2", { id: "compare-title" }, `${rows.length} models compared`),
        el("p", {}, "Ranked by AUC on the validation photos, then by balanced accuracy. The top model becomes best_model, the one the Try page uses."),
      ),
      picker,
    ),
    el(
      "div",
      { class: "grid-3-2" },
      panel("Score on validation and test photos", hasTest ? "Each set has about 110 photos. The dot further right is better." : "Validation photos only. Run the benchmark with --test to add the test scores.", scoresNode),
      panel("Time per photo", "On a laptop CPU, one photo at a time", speedNode),
    ),
    el("div", { class: "bench table-wrap" }, table(columns, rows, { caption: "All trained models", rowClass: (m) => (m.rank === 1 ? "chosen" : null) })),
    el("p", { class: "footnote" },
      "The ranking first used balanced accuracy, which picked ResNet18 by 0.001. It was switched to AUC after ResNet18's test score had been seen, so the choice is not fully independent of the test set. The README explains this.",
    ),
  );
}

// ---------------- cách model quyết định ----------------
function decideBlock(test, later) {
  const histNode = el("div", { class: "chart tall" });
  const rocNode = el("div", { class: "chart tall" });
  const thr = num(test.threshold, 2);

  later.push(() => {
    const bins = test.histogram.map((h) => h.bin);
    draw(histNode, "Most bald photos get P(bald) near 1 and most not-bald photos near 0; few fall near the threshold", (t) => ({
      legend: legend(t, { icon: "roundRect" }),
      grid: { left: 8, right: 16, top: 40, bottom: 28, containLabel: true },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow", shadowStyle: { color: t.grid, opacity: 0.6 } },
        formatter: (ps) => tooltipRows(`P(bald) ${ps[0].name} to ${num(Number(ps[0].name) + 0.05, 2)}`, ps.map((p) => ({ color: p.color, value: `${p.value} photos`, name: `labelled ${p.seriesName}` }))),
      },
      xAxis: categoryAxis(t, { data: bins, name: "P(bald)", nameLocation: "middle", nameGap: 30, axisLabel: { interval: 3 } }),
      yAxis: valueAxis(t, { minInterval: 1 }),
      series: [
        { name: "Bald", color: t.bald },
        { name: "Not bald", color: t.notbald },
      ].map((s, i) => ({
        type: "bar",
        name: s.name,
        stack: "photos",
        data: test.histogram.map((h) => h[s.name]),
        barMaxWidth: 24,
        itemStyle: { color: s.color, borderColor: t.surface, borderWidth: 1 },
        ...(i === 0 ? { markLine: referenceLine(t, [{ xAxis: test.threshold_bin }], `Threshold ${thr}`) } : {}),
      })),
    }));

    draw(rocNode, `ROC curve bends close to the top-left corner; area under the curve ${num(test.roc_auc)}`, (t) => ({
      grid: { left: 36, right: 24, top: 16, bottom: 28, containLabel: true },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "line", lineStyle: { color: t.axis } },
        formatter: (ps) => tooltipRows(`${pct(ps[0].value[0], 0)} of not-bald photos called bald`, [{ color: t.ink, value: pct(ps[0].value[1], 0), name: "of bald photos found" }]),
      },
      xAxis: valueAxis(t, { min: 0, max: 1, name: "Not-bald photos wrongly called bald", nameLocation: "middle", nameGap: 30, axisLabel: { formatter: (v) => pct(v, 0) } }),
      yAxis: valueAxis(t, { min: 0, max: 1, name: "Bald photos found", nameLocation: "middle", nameGap: 40, axisLabel: { formatter: (v) => pct(v, 0) } }),
      series: [{
        type: "line",
        name: "Model",
        data: test.roc.map((p) => [p.fpr, p.tpr]),
        showSymbol: false,
        lineStyle: { width: 2, color: t.ink },
        itemStyle: { color: t.ink },
        areaStyle: { color: t.ink, opacity: 0.08 },
        markLine: { ...referenceLine(t, [[{ coord: [0, 0] }, { coord: [1, 1] }]], "Random guess"), label: { color: t.ink2, formatter: "Random guess", position: "middle" } },
      }],
    }));
  });

  return el(
    "section",
    { class: "block", "aria-labelledby": "decide-title" },
    el("div", { class: "block-head" }, el("div", {},
      el("h2", { id: "decide-title" }, "How the chosen model decides"),
      el("p", {}, `On the ${test.n} test photos. The model gives each photo a probability P(bald); at ${thr} or above the answer is Bald.`),
    )),
    el(
      "div",
      { class: "grid-3" },
      panel(
        "Right and wrong answers",
        "Rows: label in the dataset. Columns: the model's answer.",
        confusion(test),
        el("div", { class: "table-wrap" }, table(
          [
            { key: "class", label: "Class" },
            { key: "precision", label: "Precision", num: true, format: (v) => pct(v) },
            { key: "recall", label: "Recall", num: true, format: (v) => pct(v) },
            { key: "f1", label: "F1", num: true, format: (v) => num(v) },
            { key: "support", label: "Photos", num: true },
          ],
          test.per_class,
          { caption: "Precision, recall and F1 for each class" },
        )),
      ),
      panel(
        "Predicted P(bald)",
        "Bars count test photos. Color is the label in the dataset.",
        histNode,
        numbers(
          [{ key: "bin", label: "P(bald) from", num: true }, { key: "Bald", label: "Bald", num: true }, { key: "Not bald", label: "Not bald", num: true }],
          test.histogram,
          "Test photos by predicted probability",
        ),
      ),
      panel(
        "ROC curve",
        `Every possible threshold at once. Area under the curve: ${num(test.roc_auc)}.`,
        rocNode,
        numbers(
          [{ key: "fpr", label: "Not bald called bald", num: true, format: (v) => pct(v) }, { key: "tpr", label: "Bald found", num: true, format: (v) => pct(v) }],
          test.roc,
          "Points on the ROC curve",
        ),
      ),
    ),
  );
}

function confusion(test) {
  const [names, m] = [test.confusion.classes, test.confusion.matrix];
  const max = Math.max(...m.flat());
  const cells = [el("div", { class: "corner" }, "")];
  names.forEach((n) => cells.push(el("div", { class: "axis-label" }, `Answered ${n}`)));
  m.forEach((row, i) => {
    cells.push(el("div", { class: "axis-label" }, `Labelled ${names[i]}`));
    row.forEach((count, j) => {
      const step = Math.max(1, Math.ceil((count / max) * 5));
      cells.push(el(
        "div",
        {
          class: "cell",
          style: { background: `var(--seq-${step})`, color: step >= 3 ? "#ffffff" : "#0b1b2e" },
          title: `Labelled ${names[i]}, answered ${names[j]}: ${count} photos`,
        },
        String(count),
        el("small", {}, i === j ? "right" : "wrong"),
      ));
    });
  });
  return el("div", { class: "cm", role: "table", "aria-label": `Confusion matrix: ${test.correct} of ${test.n} right` }, cells);
}

// ---------------- quá trình train ----------------
function trainingBlock(r, later) {
  const children = [];
  if (r.trained.length) {
    const node = el("div", { class: "chart" });
    const info = el("p", { class: "sub" });
    const table = el("div");
    const select = el("select", { "aria-label": "Model" }, r.trained.map((m) => el("option", { value: m.model }, m.name)));
    const show = async () => {
      let h;
      try {
        h = await getJSON(`/api/history/${encodeURIComponent(select.value)}`);
      } catch (err) {
        info.textContent = err.message;
        return;
      }
      const ft = h.rows.filter((x) => x.phase === "finetune").map((x) => x.epoch);
      const best = Math.max(...h.rows.map((x) => x.val_auc));
      info.textContent = `${h.rows.length} epochs in ${h.train_minutes ?? "?"} min on a laptop CPU. Best validation AUC ${num(best)}.`;
      table.replaceChildren(numbers(
        [{ key: "epoch", label: "Epoch", num: true }, { key: "phase", label: "Phase" }, { key: "auc", label: "Train AUC", num: true, format: (v) => num(v) }, { key: "val_auc", label: "Validation AUC", num: true, format: (v) => num(v) }],
        h.rows,
        `Training history of ${h.name}`,
      ));
      draw(node, `${h.name}: validation AUC rises to ${num(best)}; the last ${ft.length} epochs fine-tune the whole network`, (t) => ({
        legend: legend(t, { icon: "roundRect", itemHeight: 3 }),
        grid: { left: 8, right: 24, top: 40, bottom: 28, containLabel: true },
        tooltip: {
          trigger: "axis",
          axisPointer: { type: "line", lineStyle: { color: t.axis } },
          formatter: (ps) => tooltipRows(`Epoch ${ps[0].value[0]}`, ps.map((p) => ({ color: p.color, value: num(p.value[1]), name: p.seriesName }))),
        },
        xAxis: valueAxis(t, { min: 1, max: h.rows.length, minInterval: 1, name: "Epoch", nameLocation: "middle", nameGap: 30, splitLine: { show: false } }),
        yAxis: valueAxis(t, { scale: true, axisLabel: { formatter: (v) => num(v, 2) } }),
        series: [
          ["Train", "auc", t.muted],
          ["Validation", "val_auc", t.ink],
        ].map(([name, key, color], i) => ({
          type: "line",
          name,
          data: h.rows.map((x) => [x.epoch, x[key]]),
          showSymbol: false,
          lineStyle: { width: 2, color },
          itemStyle: { color },
          ...(i === 1 && ft.length ? {
            markArea: {
              silent: true,
              itemStyle: { color: t.grid, opacity: 0.7 },
              label: { position: "insideTop", color: t.ink2, formatter: "Fine-tuning" },
              data: [[{ xAxis: ft[0] }, { xAxis: ft.at(-1) }]],
            },
          } : {}),
        })),
      }));
    };
    select.addEventListener("change", show);
    later.push(show);
    const p = panel("Learning curves", "AUC after each epoch. First only the new last layer learns, then the whole network.", node, info, table);
    p.querySelector(".panel-head").append(select);
    children.push(p);
  }

  if (r.comparison) {
    const rows = r.comparison;
    const node = el("div", { class: "chart" });
    later.push(() => draw(node, `${rows[0].name} has the best cross-validated AUC, ${num(rows[0].cv_auc)}`, (t) => ({
      grid: { left: 16, right: 24, top: 16, bottom: 28, containLabel: true },
      tooltip: {
        trigger: "item",
        formatter: (p) => tooltipRows(p.name, [{ color: t.ink, value: `${num(rows[p.dataIndex].cv_auc)} ± ${num(rows[p.dataIndex].cv_auc_std)}`, name: "AUC over 5 folds" }]),
      },
      xAxis: valueAxis(t, { scale: true, name: "Cross-validated AUC", nameLocation: "middle", nameGap: 30, axisLabel: { formatter: (v) => num(v, 3) } }),
      yAxis: categoryAxis(t, { data: rows.map((x) => x.name), inverse: true, axisLine: { show: false } }),
      series: [{
        type: "scatter",
        data: rows.map((x) => x.cv_auc),
        symbolSize: 13,
        itemStyle: { color: t.ink, borderColor: t.surface, borderWidth: 2, opacity: 1 },
      }],
    })));
    children.push(panel(
      "Which pretrained network to start from",
      "Each network's frozen features with a simple classifier on top, 5-fold cross-validation on the training photos. The top three were fine-tuned and averaged into the ensemble.",
      node,
      numbers(
        [{ key: "name", label: "Network" }, { key: "params_M", label: "Parameters", num: true, format: (v) => `${num(v, 1)} M` }, { key: "cv_auc", label: "CV AUC", num: true, format: (v) => num(v) }, { key: "cv_auc_std", label: "Spread (SD)", num: true, format: (v) => num(v) }],
        rows,
        "Backbone comparison",
      ),
    ));
  }

  if (!children.length) return section("Training", emptyState("No training reports yet.", "python -m src.train --backbone mobilenet_v2"));
  return el(
    "section",
    { class: "block", "aria-labelledby": "train-title" },
    el("div", { class: "block-head" }, el("div", {}, el("h2", { id: "train-title" }, "Training"))),
    el("div", { class: "grid-2" }, children),
  );
}

// ---------------- ảnh đoán sai ----------------
function mistakesBlock(test) {
  const all = test.mistakes;
  const gallery = el("ul", { class: "gallery" });
  const fill = (kind) => {
    const shown = kind === "all" ? all : all.filter((m) => m.error === kind);
    gallery.replaceChildren(...shown.map((m) => {
      const label = m.label === "bald" ? "Bald" : "Not bald";
      const answer = m.pred === "bald" ? "Bald" : "Not bald";
      return el("li", {}, el("figure", {},
        el("img", { src: imageURL(m.filepath, 320), alt: `Test photo labelled ${label}, answered ${answer}`, loading: "lazy" }),
        el("figcaption", {},
          el("span", { class: "key", style: { background: m.label === "bald" ? "var(--bald)" : "var(--notbald)" } }),
          el("b", {}, `Labelled ${label}`), `, answered ${answer}`,
          el("br"), `P(bald) ${num(m.prob_bald, 2)}, ${stem(m.filepath)}`,
        ),
      ));
    }));
  };
  fill("all");
  const missed = all.filter((m) => m.error === "Missed bald").length;
  return el(
    "section",
    { class: "block", "aria-labelledby": "mistakes-title" },
    el(
      "div",
      { class: "block-head" },
      el("div", {},
        el("h2", { id: "mistakes-title" }, `The ${int(all.length)} test photos it got wrong`),
        el("p", {}, "Most confident mistakes first. Several are close-ups of thinning hair, and a few look mislabelled in the dataset."),
      ),
      segmented("Show mistakes", [
        { value: "all", label: `All ${all.length}` },
        { value: "Missed bald", label: `Missed bald (${missed})` },
        { value: "False bald", label: `False bald (${all.length - missed})` },
      ], "all", fill),
    ),
    gallery,
  );
}
