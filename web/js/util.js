// Tiện ích dùng chung: gọi API, tạo phần tử DOM an toàn (textContent), định dạng số.

export async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new ApiError(res.status, await detail(res));
  return res.json();
}

export async function postForm(url, form) {
  const res = await fetch(url, { method: "POST", body: form });
  if (!res.ok) throw new ApiError(res.status, await detail(res));
  return res.json();
}

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function detail(res) {
  try {
    const body = await res.json();
    return body.detail || res.statusText;
  } catch {
    return res.statusText || `Request failed (${res.status})`;
  }
}

/** Tạo phần tử: el("p", {class: "x"}, "text", child). Chuỗi luôn đi qua textContent. */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export const pct = (x, digits = 1) => `${(x * 100).toFixed(digits)}%`;
export const num = (x, digits = 3) => Number(x).toFixed(digits);
export const int = (x) => Number(x).toLocaleString("en-US");
export const stem = (filepath) => filepath.split("/").pop().replace(/\.[^.]+$/, "");
// size: 160, 320 hoặc 640. Local: src/api.py tạo ảnh thu nhỏ; Vercel: file tĩnh có sẵn.
export const imageURL = (filepath, size = 320) =>
  `/thumbs/${size}/${filepath.split("/").map(encodeURIComponent).join("/")}`;

/** Đọc biến CSS (màu) đang dùng, để biểu đồ theo đúng chế độ sáng / tối. */
export function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** Nhóm nút chọn 1 trong nhiều (aria-pressed). onChange(value) khi đổi. */
export function segmented(label, options, value, onChange) {
  const group = el("div", { class: "segmented", role: "group", "aria-label": label });
  for (const opt of options) {
    const btn = el("button", { type: "button", "aria-pressed": String(opt.value === value) }, opt.label);
    btn.addEventListener("click", () => {
      for (const b of group.children) b.setAttribute("aria-pressed", String(b === btn));
      onChange(opt.value);
    });
    group.append(btn);
  }
  return group;
}

/** Bảng số: columns = [{key, label, format?, num?}], rows = list object. */
export function table(columns, rows, { caption, rowClass } = {}) {
  return el(
    "table",
    {},
    caption ? el("caption", { class: "visually-hidden" }, caption) : null,
    el("thead", {}, el("tr", {}, columns.map((c) => el("th", { class: c.num ? "num" : null, scope: "col" }, c.label)))),
    el(
      "tbody",
      {},
      rows.map((r) =>
        el(
          "tr",
          { class: rowClass ? rowClass(r) : null },
          columns.map((c) => {
            const v = r[c.key];
            return el("td", { class: c.num ? "num" : null }, v === null || v === undefined ? "–" : c.format ? c.format(v, r) : v);
          }),
        ),
      ),
    ),
  );
}

/** Khối "Show numbers" chứa bảng số của 1 biểu đồ. */
export function numbers(columns, rows, caption) {
  return el(
    "details",
    { class: "numbers" },
    el("summary", {}, "Show numbers"),
    el("div", { class: "table-wrap" }, table(columns, rows, { caption })),
  );
}

/** Thông báo khi thiếu file kết quả, kèm lệnh tạo. */
export function emptyState(message, command) {
  return el("div", { class: "empty-state" }, el("p", {}, message), command ? el("p", {}, "Run: ", el("code", {}, command)) : null);
}
