import { watchJobs } from "./add.js";
import { api } from "./api.js";
import { busy, h, plural, toast } from "./dom.js";

const REFRESH_MS = 5000;

/** One line that says which folder is watched and lets the user change it. */
export function watchLine() {
  const line = h("div", { class: "watch" });
  let shown = "";
  const draw = (watch) => {
    const state = JSON.stringify(watch);
    if (state === shown) return;
    shown = state;
    const choose = (label) => h("button", { type: "button", onclick: () => openFolderDialog(watch, draw) }, label);
    if (!watch.folder) {
      line.replaceChildren(h("span", { class: "muted" }, "New videos in a folder can be added automatically."), choose("Watch a folder"));
      return;
    }
    const stop = (event) =>
      busy(event.currentTarget, async () => {
        await api.stopWatching();
        draw(await api.watch());
      });
    line.replaceChildren(
      h("span", {}, "Watching ", h("b", {}, watch.folder), watch.error && h("span", { class: "problem", role: "alert" }, ` ${watch.error}`)),
      choose("Change"),
      h("button", { type: "button", onclick: stop }, "Stop"),
    );
  };
  const refresh = async () => {
    try {
      draw(await api.watch());
    } catch {
      // The job list already reports a server that does not answer.
    }
    setTimeout(() => line.isConnected && refresh(), REFRESH_MS);
  };
  refresh();
  return line;
}

function openFolderDialog(watch, onChange) {
  let current = null;
  const path = h("input", { "aria-label": "Folder", autocomplete: "off", spellcheck: "false" });
  const list = h("ul", { class: "folders" });
  const existing = h("input", { type: "checkbox" });
  const existingText = h("span");
  const existingRow = h("label", { class: "check", hidden: true }, existing, existingText);
  const room = h("input", { value: watch.room, placeholder: "front door" });
  const camera = h("input", { value: watch.camera, placeholder: "cam1" });
  const save = h("button", { class: "primary", disabled: true }, "Watch this folder");

  const open = async (target) => {
    try {
      current = await api.folders(target);
    } catch (error) {
      toast(error.message);
      return false;
    }
    path.value = current.path;
    const row = (label, to) => h("li", {}, h("button", { type: "button", onclick: () => open(to) }, label));
    list.replaceChildren(
      ...(current.parent ? [row("Up one folder", current.parent)] : []),
      ...current.folders.map((folder) => row(folder.name, folder.path)),
    );
    list.scrollTop = 0;
    existing.checked = false;
    existingRow.hidden = !current.videos;
    existingText.textContent = `Also add the ${plural(current.videos, "video")} already in it`;
    save.disabled = false;
    return true;
  };

  const form = h(
    "form",
    {
      onsubmit: (event) => {
        event.preventDefault();
        busy(save, async () => {
          // A typed path is opened first, so the user sees what is in it before confirming.
          if (path.value !== current?.path) return void (await open(path.value));
          onChange(
            await api.startWatching({
              folder: current.path,
              room: room.value,
              camera: camera.value,
              include_existing: existing.checked,
            }),
          );
          dialog.close();
          watchJobs();
        });
      },
    },
    h("h2", {}, "Watch a folder"),
    h("p", { class: "muted" }, "While ClipLens is running, videos that arrive in this folder are summarized automatically. They stay where they are."),
    path,
    list,
    existingRow,
    h("div", { class: "pair" }, h("label", {}, "Room (optional)", room), h("label", {}, "Camera (optional)", camera)),
    h("div", { class: "actions" }, h("button", { type: "button", onclick: () => dialog.close() }, "Cancel"), save),
  );
  const dialog = h("dialog", { "aria-label": "Watch a folder", onclose: () => dialog.remove() }, form);
  document.body.append(dialog);
  dialog.showModal();
  open(watch.folder).then((opened) => opened || open(""));
}
