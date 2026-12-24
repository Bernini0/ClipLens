import { openAddDialog } from "./add.js";
import { api } from "./api.js";
import { clipDate, formatDay, formatMoment, formatTime, h, plural } from "./dom.js";
import { clipCard, footageList } from "./footage.js";
import { watchLine } from "./watch.js";

// Kept so that Back from a clip shows the answer again without asking the model twice.
let last = { query: "", result: null };

export const forgetAnswer = () => (last = { query: "", result: null });

// An answer from before a new clip may be out of date.
addEventListener("cliplens:clips-changed", forgetAnswer);

const askHash = (query) => `#/ask/${encodeURIComponent(query)}`;

function askForm(query) {
  const input = h("input", {
    type: "search",
    name: "q",
    value: query,
    placeholder: "Who came to the front door yesterday?",
    "aria-label": "Ask about your footage",
    autocomplete: "off",
    required: true,
  });
  const submit = (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    if (location.hash === askHash(text)) {
      forgetAnswer();
      window.dispatchEvent(new Event("cliplens:refresh"));
    } else location.hash = askHash(text);
  };
  return h("form", { class: "ask", role: "search", onsubmit: submit }, input, h("button", { class: "primary" }, "Ask"));
}

/** The answer with each [clip_id] turned into a link that shows when it happened. */
function answerText({ answer, hits }) {
  const byId = new Map(hits.map((clip) => [clip.clip_id, clip]));
  const link = (id) => {
    const clip = byId.get(id);
    const date = clipDate(clip);
    const label = date ? `${formatDay(date)} ${formatTime(date)}` : clip.title || id;
    return h("a", { class: "cite", href: `#/clip/${encodeURIComponent(id)}`, title: clip.title || clip.summary }, label);
  };
  const parts = answer.split(/\[([^\]]+)\]/).flatMap((part, i) => {
    if (i % 2 === 0) return [part];
    const ids = part.split(",").map((id) => id.trim());
    // Brackets that are not citations stay as text; made-up ids are dropped.
    const known = ids.filter((id) => byId.has(id));
    if (known.length) return known.flatMap((id, n) => (n ? [" ", link(id)] : [link(id)]));
    return /^\w+(_\d+)+$/.test(part) ? [] : [`[${part}]`];
  });
  return h("p", {}, parts);
}

function filterNote({ filters }) {
  const parts = [];
  if (filters.room) parts.push(filters.room.replaceAll("_", " "));
  if (filters.camera) parts.push(filters.camera);
  if (filters.after) parts.push(`from ${formatMoment(filters.after)}`);
  if (filters.before) parts.push(`until ${formatMoment(filters.before)}`);
  return parts.length ? h("p", { class: "muted" }, `Searched only: ${parts.join(" · ")}`) : null;
}

const group = (title, clips) =>
  clips.length > 0 &&
  h(
    "section",
    { class: "group" },
    h("h2", {}, title),
    h("div", { class: "grid" }, clips.map((clip) => clipCard(clip, { withDay: true }))),
  );

function results(result) {
  const cited = result.cited.map((id) => result.hits.find((clip) => clip.clip_id === id));
  const others = result.hits.filter((clip) => !result.cited.includes(clip.clip_id));
  return h(
    "div",
    {},
    h("div", { class: "answer" }, answerText(result), filterNote(result)),
    group(cited.length === 1 ? "The clip behind this answer" : `The ${plural(cited.length, "clip")} behind this answer`, cited),
    group(cited.length ? "Close, but not used" : "Closest clips", others),
  );
}

export async function footageView() {
  const draw = () =>
    footageList({
      emptyAction: h("button", { class: "primary", type: "button", onclick: () => openAddDialog() }, "Add your first video"),
    });
  const list = h("div", {}, await draw());
  // Only the list is redrawn when a video finishes, so a half-typed question survives.
  const update = async () => {
    if (!list.isConnected) return removeEventListener("cliplens:clips-changed", update);
    list.replaceChildren(await draw());
  };
  addEventListener("cliplens:clips-changed", update);
  return h("div", {}, askForm(""), watchLine(), list);
}

export async function askView(query) {
  if (!query) return footageView();
  const body = h("div");
  const page = h("div", {}, askForm(query), h("p", {}, h("a", { class: "back", href: "#/" }, "All footage")), body);
  if (last.query === query && last.result) {
    body.append(results(last.result));
    return page;
  }
  body.append(h("p", { class: "muted waiting", role: "status" }, "Looking through your clips"));
  api
    .search(query)
    .then((result) => {
      last = { query, result };
      body.replaceChildren(results(result));
    })
    .catch((error) => body.replaceChildren(h("p", { role: "alert" }, error.message)));
  return page;
}
