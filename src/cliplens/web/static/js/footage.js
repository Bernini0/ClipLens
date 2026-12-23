import { api } from "./api.js";
import { clipDate, formatDay, formatTime, h, people, place, plural } from "./dom.js";

const MAX_FILTERS = 14;
const activeTags = new Set();

export function clipCard(clip, { withDay = false } = {}) {
  const date = clipDate(clip);
  const when = date ? (withDay ? `${formatDay(date)}, ${formatTime(date)}` : formatTime(date)) : "Time unknown";
  const thumb = h("div", { class: "thumb" });
  const noPicture = () => thumb.replaceChildren(h("div", { class: "none" }, "No picture"));
  if (clip.media) thumb.append(h("img", { src: api.thumbnail(clip.clip_id), alt: "", loading: "lazy", onerror: noPicture }));
  else noPicture();
  return h(
    "a",
    { class: "card", href: `#/clip/${encodeURIComponent(clip.clip_id)}` },
    thumb,
    h("h3", {}, clip.title || clip.summary || clip.clip_id),
    h("p", { class: "meta" }, [when, place(clip)].filter(Boolean).join(" · ")),
    people(clip) && h("p", { class: "meta" }, people(clip)),
  );
}

function dayStrip(clips, cards) {
  const strip = h("div", { class: "strip" });
  for (const hour of [0, 6, 12, 18, 24]) {
    const label = h("span", { class: "hour", "aria-hidden": "true" }, `${String(hour).padStart(2, "0")}:00`);
    label.style.left = `${(hour / 24) * 100}%`;
    strip.append(label);
  }
  clips.forEach((clip, i) => {
    const date = clipDate(clip);
    const mark = h("a", {
      class: "mark",
      href: cards[i].getAttribute("href"),
      title: `${formatTime(date)} ${clip.title || clip.summary}`,
      // The cards below hold the same links.
      tabindex: "-1",
      "aria-hidden": "true",
    });
    mark.style.left = `${((date.getHours() * 60 + date.getMinutes()) / 1440) * 100}%`;
    for (const type of ["mouseenter", "focus"]) cards[i].addEventListener(type, () => mark.classList.add("lit"));
    for (const type of ["mouseleave", "blur"]) cards[i].addEventListener(type, () => mark.classList.remove("lit"));
    strip.append(mark);
  });
  return strip;
}

function daySection(name, clips, dated) {
  const cards = clips.map((clip) => clipCard(clip));
  return h(
    "section",
    { class: "day" },
    h("header", {}, h("h2", {}, name), h("span", { class: "muted" }, plural(clips.length, "clip"))),
    dated && dayStrip(clips, cards),
    h("div", { class: "grid" }, cards),
  );
}

function byDay(clips) {
  const sorted = [...clips].sort((a, b) => (clipDate(b) ?? 0) - (clipDate(a) ?? 0));
  const days = Map.groupBy
    ? Map.groupBy(sorted, (c) => clipDate(c)?.toDateString() ?? "")
    : sorted.reduce((m, c) => {
        const key = clipDate(c)?.toDateString() ?? "";
        return m.set(key, [...(m.get(key) ?? []), c]);
      }, new Map());
  return [...days].map(([key, list]) => daySection(key ? formatDay(new Date(key)) : "Time unknown", list, !!key));
}

function tagFilters(clips, onChange) {
  const counts = new Map();
  for (const tag of clips.flatMap((c) => c.tags)) counts.set(tag, (counts.get(tag) ?? 0) + 1);
  for (const tag of activeTags) if (!counts.has(tag)) activeTags.delete(tag);
  const top = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, MAX_FILTERS);
  const shown = [...new Set([...activeTags, ...top.map(([tag]) => tag)])];
  const chip = (tag) =>
    h(
      "button",
      {
        class: "chip",
        type: "button",
        "aria-pressed": String(activeTags.has(tag)),
        onclick: (event) => {
          if (!activeTags.delete(tag)) activeTags.add(tag);
          event.currentTarget.setAttribute("aria-pressed", String(activeTags.has(tag)));
          onChange();
        },
      },
      tag,
    );
  return h("div", { class: "filters", role: "group", "aria-label": "Show only clips tagged" }, shown.map(chip));
}

/** Every clip, newest day first. */
export async function footageList({ emptyAction } = {}) {
  const clips = await api.clips();
  if (!clips.length) {
    return h(
      "div",
      { class: "empty" },
      h("h1", {}, "No footage yet"),
      h("p", { class: "muted" }, "Add a video and ClipLens writes a summary, recognizes the people you have named, and lets you ask about it."),
      emptyAction,
    );
  }
  const list = h("div");
  const draw = () => {
    const matching = clips.filter((c) => [...activeTags].every((tag) => c.tags.includes(tag)));
    list.replaceChildren(
      ...(matching.length ? byDay(matching) : [h("p", { class: "muted" }, "No clip has all of these tags.")]),
    );
  };
  draw();
  return h("div", {}, tagFilters(clips, draw), list);
}
