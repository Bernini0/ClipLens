import { api } from "./api.js";
import { forgetAnswer } from "./ask.js";
import { busy, formatMoment, h, people, place, toast } from "./dom.js";

function screen(clip) {
  const src = api.media(clip.clip_id);
  const box = h("div", { class: "screen" });
  const fail = (text) => box.replaceChildren(h("p", {}, text));
  if (clip.media === "video") {
    box.append(
      h("video", {
        src,
        controls: true,
        preload: "metadata",
        onerror: () => fail("This browser cannot play the video."),
      }),
    );
  } else if (clip.media === "image") {
    box.append(h("img", { src, alt: clip.title, onerror: () => fail("The picture cannot be shown.") }));
  } else {
    fail("The video file is not available on this computer.");
  }
  return box;
}

export async function clipView(clipId) {
  const clip = (await api.clips()).find((c) => c.clip_id === clipId);
  if (!clip) {
    return h("div", { class: "empty" }, h("h1", {}, "This clip no longer exists"), h("a", { href: "#/" }, "See all footage"));
  }
  const remove = async (event) => {
    if (!confirm("Delete this clip and its summary? Videos you added here are deleted too.")) return;
    await busy(event.currentTarget, async () => {
      await api.deleteClip(clip.clip_id);
      forgetAnswer();
      toast("Clip deleted");
      location.hash = "#/";
    });
  };
  const facts = [
    ["Recorded", formatMoment(clip.timestamp_start)],
    ["Place", place(clip)],
    ["People", people(clip)],
    ["Tags", clip.tags.join(", ")],
    ["Clip ID", clip.clip_id],
  ].filter(([, value]) => value);
  return h(
    "article",
    {},
    h("a", { class: "back", href: "#/", onclick: goBack }, "Back"),
    h(
      "div",
      { class: "clip" },
      screen(clip),
      h(
        "div",
        {},
        h("h1", {}, clip.title || "Untitled clip"),
        h("p", {}, clip.summary),
        h("dl", { class: "facts" }, facts.flatMap(([name, value]) => [h("dt", {}, name), h("dd", {}, value)])),
        h("button", { class: "danger", type: "button", onclick: remove }, "Delete clip"),
      ),
    ),
  );
}

/** Return to the answer or list the user came from; the plain link covers direct visits. */
function goBack(event) {
  if (history.length > 1 && sessionStorage.getItem("visited")) {
    event.preventDefault();
    history.back();
  }
}
