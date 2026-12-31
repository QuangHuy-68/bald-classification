// Điều hướng giữa 3 trang bằng #/try, #/results, #/data (không cần tải lại trang).
import { resizeAll } from "./charts.js";
import { renderData } from "./data.js";
import { renderResults } from "./results.js";
import { initTry } from "./try.js";

const TITLES = {
  try: "Try a photo",
  results: "Results",
  data: "Dataset",
};
const RENDER = { results: renderResults, data: renderData };

function route() {
  const name = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const view = TITLES[name] ? name : "try";
  for (const section of document.querySelectorAll("[data-view]")) section.hidden = section.dataset.view !== view;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.dataset.route === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = `${TITLES[view]}: Bald or not`;
  RENDER[view]?.().then(resizeAll);
  return view;
}

window.addEventListener("hashchange", () => {
  route();
  document.getElementById("main").focus({ preventScroll: true });
  window.scrollTo(0, 0);
});

route();
initTry();
