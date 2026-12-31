// Trang "Try a photo": tải ảnh lên hoặc chọn ảnh test, gọi /api/predict, vẽ vòng P(bald).
import { el, getJSON, imageURL, postForm } from "./util.js";

const CIRCUMFERENCE = 2 * Math.PI * 188; // khớp r=188 trong index.html
const UNSURE_MARGIN = 0.15;
const $ = (id) => document.getElementById(id);

const state = {
  models: [],
  pBald: null,
  blob: null,
  fileName: null,
  trueLabel: null,
  busy: false,
};

export async function initTry() {
  const lens = $("lens");
  const input = $("file-input");
  const slider = $("threshold");

  $("lens-button").addEventListener("click", () => input.click());
  $("choose").addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    if (input.files[0]) run(input.files[0], input.files[0].name, null);
    input.value = "";
  });

  // kéo thả ảnh vào vòng tròn
  lens.addEventListener("dragover", (e) => {
    e.preventDefault();
    if (lens.dataset.state !== "loading") lens.dataset.prev ??= lens.dataset.state;
    lens.dataset.state = "dragging";
  });
  lens.addEventListener("dragleave", () => restoreDrag(lens));
  lens.addEventListener("drop", (e) => {
    e.preventDefault();
    restoreDrag(lens);
    const file = e.dataTransfer.files[0];
    if (file) run(file, file.name, null);
  });

  slider.addEventListener("input", () => {
    $("thr-output").textContent = Number(slider.value).toFixed(2);
    render();
  });
  $("model").addEventListener("change", () => {
    resetThreshold();
    if (state.blob) run(state.blob, state.fileName, state.trueLabel);
  });

  await Promise.all([loadModels(), loadExamples()]);
  render();
}

function restoreDrag(lens) {
  if (lens.dataset.state === "dragging") lens.dataset.state = lens.dataset.prev || "empty";
  delete lens.dataset.prev;
}

async function loadModels() {
  const select = $("model");
  try {
    state.models = await getJSON("/api/models");
  } catch {
    state.models = [];
  }
  select.replaceChildren(...state.models.map((m) => el("option", { value: m.file }, m.file)));
  if (!state.models.length) {
    showError("No model file found in models/. Put best_model.keras there, then reload this page.");
    $("choose").disabled = true;
    return;
  }
  resetThreshold();
}

function resetThreshold() {
  const model = state.models.find((m) => m.file === $("model").value) || state.models[0];
  $("threshold").value = model.threshold;
  $("thr-output").textContent = model.threshold.toFixed(2);
}

async function loadExamples() {
  const list = $("examples");
  let photos = [];
  try {
    const [bald, notbald] = await Promise.all([
      getJSON("/api/samples?split=test&label=bald&n=5&seed=7"),
      getJSON("/api/samples?split=test&label=notbald&n=5&seed=7"),
    ]);
    photos = bald.flatMap((b, i) => [b, notbald[i]]).filter(Boolean);
  } catch {
    /* chưa chia dữ liệu: bỏ qua phần ảnh mẫu */
  }
  if (!photos.length) {
    list.closest(".examples").hidden = true;
    return;
  }
  list.replaceChildren(
    ...photos.map((p) => {
      const label = p.label === "bald" ? "Bald" : "Not bald";
      const btn = el(
        "button",
        { type: "button", "aria-pressed": "false", title: `Try this photo (labelled ${label})` },
        el("img", { src: imageURL(p.filepath, 160), alt: `Test photo labelled ${label}`, loading: "lazy" }),
      );
      btn.addEventListener("click", async () => {
        for (const b of list.querySelectorAll("button")) b.setAttribute("aria-pressed", String(b === btn));
        try {
          const res = await fetch(imageURL(p.filepath, 640));
          if (!res.ok) throw new Error("This photo is not on the server. Download the dataset into data/raw/.");
          run(await res.blob(), p.filepath.split("/").pop(), label);
        } catch (err) {
          showError(err.message);
        }
      });
      return el("li", {}, btn);
    }),
  );
}

// Vercel chỉ nhận request tối đa 4.5 MB, ảnh điện thoại thường lớn hơn. Model chỉ nhìn ảnh
// 224 x 224, nên thu nhỏ ảnh lớn về cạnh dài 1600 px trước khi gửi không làm đổi kết quả.
const SHRINK_ABOVE = 1.5 * 1024 * 1024;
const MAX_UPLOAD = 4.4 * 1024 * 1024;
const MAX_SIDE = 1600;

async function shrinkForUpload(blob) {
  if (blob.size <= SHRINK_ABOVE) return blob;
  try {
    const bitmap = await createImageBitmap(blob); // xoay đúng chiều theo EXIF
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width * scale);
    canvas.height = Math.round(bitmap.height * scale);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff"; // nền trong suốt -> trắng, giống open_rgb() ở server
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    return await new Promise((resolve) => canvas.toBlob((b) => resolve(b || blob), "image/jpeg", 0.9));
  } catch {
    return blob; // trình duyệt không đọc được (ví dụ HEIC trên Chrome): gửi nguyên ảnh
  }
}

async function run(blob, fileName, trueLabel) {
  if (state.busy) return;
  state.busy = true;
  Object.assign(state, { blob, fileName, trueLabel });
  const lens = $("lens");
  const photo = $("photo");
  showError(null);

  if (photo.dataset.url) URL.revokeObjectURL(photo.dataset.url);
  photo.dataset.url = URL.createObjectURL(blob);
  photo.src = photo.dataset.url; // HEIC: trình duyệt có thể không hiện được, nhưng vẫn dự đoán được
  photo.alt = trueLabel ? `Test photo labelled ${trueLabel}` : `Your photo: ${fileName}`;
  lens.dataset.state = "loading";

  try {
    const upload = await shrinkForUpload(blob);
    if (upload.size > MAX_UPLOAD) {
      throw new Error("This photo is larger than 4.5 MB and the browser cannot shrink it. Save it as JPG, then try again.");
    }
    const form = new FormData();
    form.append("file", upload, fileName || "photo.jpg");
    form.append("model", $("model").value);
    const out = await postForm("/api/predict", form);
    state.pBald = out.p_bald;
    lens.dataset.state = "result";
  } catch (err) {
    state.pBald = null;
    lens.dataset.state = "empty";
    photo.removeAttribute("src");
    showError(err.message);
  } finally {
    state.busy = false;
    render();
  }
}

function render() {
  const lens = $("lens");
  const word = $("verdict-word");
  const title = $("try-title");
  const threshold = Number($("threshold").value);
  const p = state.pBald;

  $("gauge-tick").style.transform = `rotate(${threshold * 360}deg)`;
  if (p === null) {
    word.textContent = "Is this head bald?";
    title.toggleAttribute("data-empty", true);
    $("readout").hidden = true;
    $("uncertain").hidden = true;
    $("gauge-legend").hidden = true;
    $("intro").hidden = false;
    $("gauge-arc").style.strokeDasharray = `0 ${CIRCUMFERENCE}`;
    return;
  }

  const bald = p >= threshold;
  word.textContent = bald ? "Bald" : "Not bald";
  title.toggleAttribute("data-empty", false);
  lens.dataset.verdict = bald ? "bald" : "notbald";
  $("gauge-arc").style.strokeDasharray = `${Math.max(p * CIRCUMFERENCE, 0.01)} ${CIRCUMFERENCE}`;

  const readout = $("readout");
  readout.hidden = false;
  $("p-bald").textContent = p.toFixed(2);
  readout.querySelector("[data-truth]")?.remove();
  if (state.trueLabel) {
    readout.append(el("div", { "data-truth": "" }, el("dt", {}, "Label in the dataset"), el("dd", {}, state.trueLabel)));
  }
  $("uncertain").hidden = Math.abs(p - threshold) >= UNSURE_MARGIN;
  $("gauge-legend").hidden = false;
  $("intro").hidden = true;
}

function showError(message) {
  const box = $("predict-error");
  box.hidden = !message;
  box.textContent = message || "";
}
