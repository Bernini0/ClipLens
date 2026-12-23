import { acceptDrops, openAddDialog, watchJobs } from "./add.js";
import { api } from "./api.js";
import { askView, footageView } from "./ask.js";
import { clipView } from "./clip.js";
import { h } from "./dom.js";
import { peopleView } from "./people.js";

const view = document.getElementById("view");

const routes = {
  "": { nav: "footage", title: "Footage", render: footageView },
  ask: { nav: "footage", title: "Answer", render: askView },
  clip: { nav: "footage", title: "Clip", render: clipView },
  people: { nav: "people", title: "People", render: peopleView },
};

let current = 0;
async function show() {
  const turn = ++current;
  const [name = "", argument = ""] = location.hash.replace(/^#\/?/, "").split("/");
  const route = routes[name] ?? routes[""];
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === route.nav) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = `${route.title} · ClipLens`;
  let content;
  try {
    content = await route.render(decodeURIComponent(argument));
  } catch (error) {
    content = h("div", { class: "empty" }, h("h1", {}, "Something went wrong"), h("p", {}, error.message));
  }
  if (turn !== current) return; // the user has moved on
  view.replaceChildren(content);
}

window.addEventListener("hashchange", () => {
  sessionStorage.setItem("visited", "1");
  scrollTo(0, 0);
  show();
});
window.addEventListener("cliplens:refresh", show);
// A finished video belongs on the footage list; other screens are left alone.
window.addEventListener("cliplens:clips-changed", () => {
  if (/^(#\/?)?$/.test(location.hash)) show();
});
document.getElementById("add").addEventListener("click", () => openAddDialog());
acceptDrops();
watchJobs();
show();

api
  .status()
  .then(({ problems }) =>
    document.getElementById("problems").replaceChildren(...problems.map((p) => h("div", {}, p))),
  )
  .catch(() => {});
