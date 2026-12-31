// Trang "Dataset": từ 1114 ảnh tải về đến 736 ảnh dùng được, chia train / val / test, ảnh mẫu.
import { categoryAxis, draw, legend, tooltipRows, valueAxis } from "./charts.js";
import { el, emptyState, getJSON, imageURL, int, numbers, pct, segmented, stem } from "./util.js";

const REASONS = {
  "Duplicate": "The same photo saved more than once: resized, re-encoded or watermarked. One copy of each group is kept.",
  "Label conflict": "Copies of one photo labelled both Bald and Not bald. The whole group is dropped because we cannot tell which label is right.",
  "Not a photo (CLIP)": "Drawings, infographics, collages and unrelated pictures, flagged by the CLIP image model.",
  "Unclear (checked by hand)": "Photos where we could not tell the answer by eye, such as a side view that hides the top of the head, or two people in one photo.",
};

let loaded = false;

export async function renderData() {
  if (loaded) return;
  const body = document.getElementById("data-body");
  body.replaceChildren(el("p", { class: "loading" }, "Loading the dataset summary…"));
  let d;
  try {
    d = await getJSON("/api/data");
  } catch (err) {
    body.replaceChildren(emptyState(err.message, err.status === 404 ? "python -m src.data.split" : null));
    return;
  }
  loaded = true;

  document.getElementById("data-title").textContent = `${int(d.raw)} photos downloaded, ${int(d.kept)} kept`;
  document.getElementById("data-lede").textContent =
    "Photos from the Kaggle hair-loss dataset, labelled Bald or Not bald. Many were copies of each other, " +
    "so copies are grouped first and each group lands in only one of the training, validation and test sets.";

  const later = [];
  body.replaceChildren(cleaningBlock(d), splitBlock(d, later), samplesBlock(), clipBlock(d));
  later.forEach((fn) => fn());
}

function cleaningBlock(d) {
  const parts = [{ name: "Kept", n: d.kept }, ...d.reasons.map((r) => ({ name: r.reason, n: r.images }))];
  const total = d.raw;
  const bar = el(
    "div",
    { class: "parts", role: "img", "aria-label": parts.map((p) => `${p.name}: ${p.n} photos (${pct(p.n / total, 0)})`).join(". ") },
    parts.map((p, i) => {
      const share = p.n / total;
      const dark = i === 0; // phần "Kept" màu đậm -> chữ trắng (đảo lại ở chế độ tối qua CSS biến)
      return el(
        "div",
        { style: { flex: `${p.n} 1 0`, background: `var(--part-${i + 1})`, color: dark ? "var(--page)" : "#0b1218" }, title: `${p.name}: ${p.n} photos` },
        share >= 0.12 ? pct(share, 0) : "",
      );
    }),
  );
  const key = el("ul", { class: "legend" }, parts.map((p, i) =>
    el("li", {}, el("span", { class: "swatch", style: { background: `var(--part-${i + 1})` } }), el("span", {}, el("b", {}, int(p.n)), ` ${p.name}`)),
  ));
  const reasons = el("dl", { class: "reasons" }, d.reasons.flatMap((r) => [
    el("dt", {}, `${r.reason}: ${int(r.images)} photos`),
    el("dd", {}, REASONS[r.reason] || ""),
  ]));
  return el(
    "section",
    { class: "block", "aria-labelledby": "clean-title" },
    el("div", { class: "block-head" }, el("div", {},
      el("h2", { id: "clean-title" }, "Cleaning"),
      el("p", {}, `${int(d.removed)} of ${int(total)} photos were removed before any training.` +
        (d.relabeled ? ` Another ${int(d.relabeled)} had the wrong label and were corrected by hand: Bald means the scalp shows through the hair.` : "")),
    )),
    el("div", { class: "panel" }, bar, key, reasons),
  );
}

function splitBlock(d, later) {
  const node = el("div", { class: "chart" });
  const rows = d.splits.map((s) => ({ ...s, Total: s.Bald + s["Not bald"] }));
  const names = { train: "Training", val: "Validation", test: "Test" };
  later.push(() => draw(node, "Training, validation and test sets each hold about the same share of bald photos", (t) => ({
    legend: legend(t, { icon: "roundRect" }),
    grid: { left: 8, right: 16, top: 40, bottom: 8, containLabel: true },
    tooltip: {
      trigger: "axis",
      axisPointer: { type: "shadow", shadowStyle: { color: t.grid, opacity: 0.6 } },
      formatter: (ps) => tooltipRows(`${ps[0].name} set`, ps.map((p) => ({ color: p.color, value: `${p.value} photos`, name: p.seriesName }))),
    },
    xAxis: categoryAxis(t, { data: rows.map((r) => names[r.split] || r.split) }),
    yAxis: valueAxis(t),
    series: [["Bald", t.bald], ["Not bald", t.notbald]].map(([name, color], i) => ({
      type: "bar",
      name,
      stack: "photos",
      data: rows.map((r) => r[name]),
      barMaxWidth: 24,
      itemStyle: { color, borderColor: t.surface, borderWidth: 1, borderRadius: i === 1 ? [4, 4, 0, 0] : 0 },
      label: i === 1 ? { show: true, position: "top", color: t.ink2, formatter: (p) => `${rows[p.dataIndex].Total}` } : undefined,
    })),
  })));
  return el(
    "section",
    { class: "block", "aria-labelledby": "split-title" },
    el("div", { class: "block-head" }, el("div", {},
      el("h2", { id: "split-title" }, "Training, validation and test sets"),
      el("p", {}, "70 / 15 / 15, with the same share of bald photos in each. Validation photos pick the model and threshold; test photos are only used once, for the final score."),
    )),
    el("figure", { class: "panel" },
      node,
      numbers(
        [{ key: "split", label: "Set", format: (v) => names[v] || v }, { key: "Bald", label: "Bald", num: true }, { key: "Not bald", label: "Not bald", num: true }, { key: "Total", label: "Total", num: true }],
        rows,
        "Photos in each set",
      ),
    ),
  );
}

function photoGrid(items) {
  return el("ul", { class: "gallery" }, items.map((p) =>
    el("li", {}, el("figure", {},
      el("img", { src: imageURL(p.filepath, 320), alt: p.alt, loading: "lazy" }),
      el("figcaption", {}, p.caption),
    )),
  ));
}

function samplesBlock() {
  const holder = el("div", {}, el("p", { class: "loading" }, "Loading photos…"));
  const show = async (label) => {
    try {
      const rows = await getJSON(`/api/samples?split=train&label=${label}&n=12&seed=0`);
      const name = label === "bald" ? "Bald" : "Not bald";
      holder.replaceChildren(photoGrid(rows.map((r) => ({ filepath: r.filepath, alt: `Training photo labelled ${name}`, caption: stem(r.filepath) }))));
    } catch (err) {
      holder.replaceChildren(emptyState(err.message));
    }
  };
  show("bald");
  return el(
    "section",
    { class: "block", "aria-labelledby": "samples-title" },
    el(
      "div",
      { class: "block-head" },
      el("div", {},
        el("h2", { id: "samples-title" }, "What the training photos look like"),
        el("p", {}, "Twelve random training photos. Close-ups of thinning hair sit next to portraits, which is part of what makes the task hard."),
      ),
      segmented("Label", [{ value: "bald", label: "Bald" }, { value: "notbald", label: "Not bald" }], "bald", show),
    ),
    holder,
  );
}

function clipBlock(d) {
  if (!d.not_photo.length) return "";
  return el(
    "section",
    { class: "block", "aria-labelledby": "clip-title" },
    el("div", { class: "block-head" }, el("div", {},
      el("h2", { id: "clip-title" }, `The ${d.not_photo.length} pictures that are not photos of hair`),
      el("p", {}, "Removed with the CLIP image model. The score is how likely CLIP thinks each one is a real photo of hair."),
    )),
    photoGrid(d.not_photo.map((r) => ({
      filepath: r.filepath,
      alt: `Removed picture labelled ${r.label === "bald" ? "Bald" : "Not bald"}`,
      caption: r.hair_photo_probability == null ? stem(r.filepath) : `${stem(r.filepath)}, photo score ${r.hair_photo_probability.toFixed(2)}`,
    }))),
  );
}
