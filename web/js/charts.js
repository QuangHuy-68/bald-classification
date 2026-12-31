// Biểu đồ ECharts dùng chung: màu lấy từ biến CSS, tự vẽ lại khi đổi sáng / tối hoặc đổi cỡ cửa sổ.
import { cssVar } from "./util.js";

const charts = new Map(); // phần tử -> { chart, build }

export function tokens() {
  return {
    surface: cssVar("--surface"),
    ink: cssVar("--ink"),
    ink2: cssVar("--ink-2"),
    grid: cssVar("--grid"),
    axis: cssVar("--axis"),
    bald: cssVar("--bald"),
    notbald: cssVar("--notbald"),
    muted: cssVar("--dot-muted"),
    font: cssVar("--font"),
  };
}

/**
 * Vẽ (hoặc vẽ lại) biểu đồ vào phần tử `node`.
 * build(t) trả về option ECharts, t = màu hiện tại. label = tên cho trình đọc màn hình.
 */
export function draw(node, label, build) {
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", label);
  let entry = charts.get(node);
  if (!entry) {
    entry = { chart: echarts.init(node, null, { renderer: "svg" }), build };
    charts.set(node, entry);
  }
  entry.build = build;
  entry.chart.setOption(withBase(build(tokens())), true);
  return entry.chart;
}

function withBase(option) {
  const t = tokens();
  const out = { animationDuration: 500, textStyle: { fontFamily: t.font, color: t.ink2, fontSize: 12 }, ...option };
  if (option.tooltip) {
    out.tooltip = {
      backgroundColor: t.surface,
      borderColor: t.axis,
      textStyle: { color: t.ink, fontFamily: t.font },
      extraCssText: "border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,.12);",
      ...option.tooltip,
    };
  }
  return out;
}

/** Trục giá trị: lưới mảnh nét liền, không có đường trục. */
export function valueAxis(t, { axisLabel, ...extra } = {}) {
  return {
    type: "value",
    axisLine: { show: false },
    axisTick: { show: false },
    splitLine: { lineStyle: { color: t.grid, width: 1 } },
    nameTextStyle: { color: t.ink2 },
    ...extra,
    axisLabel: { color: t.ink2, ...axisLabel },
  };
}

/** Trục category: đường trục mảnh, không có vạch chia. */
export function categoryAxis(t, { axisLabel, ...extra } = {}) {
  return {
    type: "category",
    axisLine: { lineStyle: { color: t.axis } },
    axisTick: { show: false },
    nameTextStyle: { color: t.ink2 },
    ...extra,
    axisLabel: { color: t.ink2, ...axisLabel },
  };
}

export function legend(t, extra = {}) {
  return { top: 0, left: 0, itemGap: 18, textStyle: { color: t.ink2 }, ...extra };
}

/** Đường tham chiếu (ngưỡng, đoán ngẫu nhiên): nét đứt 1.5px, màu chữ phụ, ghi tên + số. */
export function referenceLine(t, data, label) {
  return {
    symbol: "none",
    silent: true,
    lineStyle: { color: t.ink2, type: [6, 4], width: 1.5 },
    label: { color: t.ink2, formatter: label, fontFamily: t.font },
    data,
  };
}

/** Tooltip: giá trị in đậm trước, tên series sau, có vạch màu của series. */
export function tooltipRows(title, rows) {
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const lines = rows
    .map(
      (r) =>
        `<div style="display:flex;align-items:center;gap:8px;margin-top:4px">` +
        `<span style="display:inline-block;width:12px;height:3px;border-radius:2px;background:${r.color}"></span>` +
        `<b style="font-weight:600">${esc(r.value)}</b><span style="opacity:.7">${esc(r.name)}</span></div>`,
    )
    .join("");
  return `<div style="font-weight:500">${esc(title)}</div>${lines}`;
}

export function resizeAll() {
  for (const { chart } of charts.values()) chart.resize();
}

function redrawAll() {
  for (const entry of charts.values()) entry.chart.setOption(withBase(entry.build(tokens())), true);
}

window.addEventListener("resize", () => resizeAll());
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => redrawAll());
