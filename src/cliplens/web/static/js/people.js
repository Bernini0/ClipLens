import { api } from "./api.js";
import { forgetAnswer } from "./ask.js";
import { openCamera } from "./camera.js";
import { busy, formatMoment, h, plural, toast } from "./dom.js";

const enrolled = (result) => {
  const skipped = result.skipped.length ? ` No face found in ${result.skipped.join(", ")}.` : "";
  toast(`Added ${plural(result.added, "face")} for ${result.name}.${skipped}`);
  refresh();
};
const refresh = () => dispatchEvent(new Event("cliplens:refresh"));

function faceCard(face, clip) {
  const name = h("input", { list: "names", placeholder: "Name", "aria-label": "Name of this person", autocomplete: "off", required: true });
  const save = h("button", { class: "primary" }, "Save");
  const submit = (event) => {
    event.preventDefault();
    busy(save, async () => {
      const result = await api.nameFace(face.id, name.value);
      forgetAnswer();
      toast(`Saved ${result.name}. Updated ${plural(result.clip_ids.length, "clip")}.`);
      refresh();
    });
  };
  const remove = (event) =>
    busy(event.currentTarget, async () => {
      await api.deleteFace(face.id);
      refresh();
    });
  return h(
    "li",
    { class: "face" },
    h("img", { src: api.crop(face.id), alt: "Unnamed face" }),
    h(
      "div",
      {},
      clip
        ? h("a", { href: `#/clip/${encodeURIComponent(clip.clip_id)}` }, clip.title || clip.clip_id)
        : h("span", {}, "Clip no longer exists"),
      clip && h("p", { class: "muted" }, formatMoment(clip.timestamp_start)),
      h("form", { onsubmit: submit }, name, save, h("button", { type: "button", onclick: remove }, "Ignore")),
    ),
  );
}

function personCard(person) {
  const remove = (event) => {
    if (!confirm(`Stop recognizing ${person.name}? Clips that already name them stay as they are.`)) return;
    busy(event.currentTarget, async () => {
      await api.removePerson(person.name);
      refresh();
    });
  };
  return h(
    "li",
    { class: "person" },
    person.photo
      ? h("img", { src: api.personPhoto(person.name), alt: "" })
      : h("div", { class: "initial", "aria-hidden": "true" }, [...person.name][0]),
    h("div", {}, h("h3", {}, person.name), h("p", { class: "muted" }, plural(person.faces, "face"))),
    h("button", { type: "button", onclick: remove, "aria-label": `Remove ${person.name}` }, "Remove"),
  );
}

function enrollForm() {
  const save = h("button", { class: "primary" }, "Add person");
  const form = h(
    "form",
    {
      class: "enroll",
      onsubmit: (event) => {
        event.preventDefault();
        busy(save, async () => {
          enrolled(await api.enroll(new FormData(form)));
        });
      },
    },
    h("label", {}, "Name", h("input", { name: "name", list: "names", autocomplete: "off", required: true })),
    h("label", {}, "Photos", h("input", { type: "file", name: "photos", accept: "image/*", multiple: true, required: true })),
    save,
  );
  return form;
}

export async function peopleView() {
  const [people, faces, clips] = await Promise.all([api.people(), api.faces(), api.clips()]);
  const byId = new Map(clips.map((clip) => [clip.clip_id, clip]));
  return h(
    "div",
    { class: "people" },
    h("datalist", { id: "names" }, people.map((person) => h("option", { value: person.name }))),
    h(
      "section",
      { class: "group" },
      h("h2", {}, "Who is this?"),
      faces.length
        ? h("ul", { class: "faces" }, faces.map((face) => faceCard(face, byId.get(face.clip_id))))
        : h("p", { class: "muted" }, "No unnamed faces. New ones appear here when a video shows someone unknown."),
    ),
    h(
      "section",
      { class: "group" },
      h("h2", {}, "People ClipLens recognizes"),
      people.length
        ? h("ul", { class: "known" }, people.map(personCard))
        : h("p", { class: "muted" }, "Nobody yet. Name a face above, or add someone below."),
    ),
    h(
      "section",
      { class: "group" },
      h("h2", {}, "Add someone"),
      h(
        "div",
        { class: "shoot" },
        h("button", { class: "primary", type: "button", onclick: () => openCamera(enrolled) }, "Take photos"),
        h("span", { class: "muted" }, "Three photos with this computer's camera: straight, left and right."),
      ),
      h("p", { class: "muted or" }, "Or choose photos you already have:"),
      enrollForm(),
    ),
  );
}
