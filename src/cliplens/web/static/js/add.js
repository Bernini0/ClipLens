import { api } from "./api.js";
import { busy, h, plural, toast } from "./dom.js";

const STAGES = {
  frames: "Picking frames",
  faces: "Looking for people",
  captions: "Describing frames",
  summary: "Writing the summary",
  tags: "Choosing tags",
  indexing: "Saving",
};
const POLL_MS = 1200;
// Videos can also arrive through the watched folder, so look now and then even when idle.
const IDLE_POLL_MS = 5000;
const MAX_WAITING_ROWS = 2;

const localTime = (ms) => {
  const date = new Date(ms);
  return new Date(ms - date.getTimezoneOffset() * 60000).toISOString().slice(0, 19);
};

const suggest = (list, values) =>
  list.replaceChildren(...[...new Set(values.filter(Boolean))].sort().map((value) => h("option", { value })));

export function openAddDialog(droppedFile) {
  const rooms = h("datalist", { id: "rooms" });
  const cameras = h("datalist", { id: "cameras" });
  let file = null;

  const picker = h("input", { type: "file", accept: "video/*,image/*,.mkv,.avi,.wmv", id: "file" });
  const fileLabel = h("label", { class: "drop", for: "file" }, "Drop a video here, or choose a file");
  const start = h("input", { type: "datetime-local", name: "start", step: "1", required: true });
  const submit = h("button", { class: "primary", disabled: true }, "Add video");

  const choose = (chosen) => {
    if (!chosen) return;
    file = chosen;
    fileLabel.textContent = file.name;
    // The file date is the best guess; cameras usually set it when recording ends.
    start.value = localTime(file.lastModified);
    submit.disabled = false;
  };
  picker.addEventListener("change", () => choose(picker.files[0]));

  const close = () => dialog.close();
  const form = h(
    "form",
    {
      onsubmit: (event) => {
        event.preventDefault();
        const data = new FormData(form);
        data.set("file", file);
        data.set("recognize_faces", String(form.elements.faces.checked));
        data.set("two_stage", String(form.elements.careful.checked));
        busy(submit, async () => {
          submit.textContent = "Adding…";
          try {
            await api.addVideo(data);
            close();
            watchJobs();
          } finally {
            submit.textContent = "Add video";
          }
        });
      },
    },
    h("h2", {}, "Add video"),
    h("div", { class: "file" }, picker, fileLabel),
    h("label", {}, "Recording start", start),
    h(
      "div",
      { class: "pair" },
      h("label", {}, "Room (optional)", h("input", { name: "room", list: "rooms", placeholder: "front door" })),
      h("label", {}, "Camera (optional)", h("input", { name: "camera", list: "cameras", placeholder: "cam1" })),
    ),
    rooms,
    cameras,
    h("label", { class: "check" }, h("input", { type: "checkbox", name: "faces", checked: true }), "Recognize people"),
    h(
      "label",
      { class: "check" },
      h("input", { type: "checkbox", name: "careful" }),
      "Describe frames one by one first (slower)",
    ),
    h("div", { class: "actions" }, h("button", { type: "button", onclick: close }, "Cancel"), submit),
  );
  const dialog = h("dialog", { "aria-label": "Add video", onclose: () => dialog.remove() }, form);
  document.body.append(dialog);
  dialog.showModal();
  choose(droppedFile);
  api
    .clips()
    .then((clips) => {
      suggest(rooms, clips.map((c) => c.room_id));
      suggest(cameras, clips.map((c) => c.camera_id));
    })
    .catch(() => {}); // only suggestions
}

/** Accept a file dropped anywhere on the page. */
export function acceptDrops() {
  const hasFiles = (event) => event.dataTransfer?.types.includes("Files");
  addEventListener("dragover", (event) => {
    if (hasFiles(event)) event.preventDefault();
  });
  addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    document.querySelector("dialog")?.close();
    if (file) openAddDialog(file);
  });
}

function jobRow(job) {
  const act = (label, action) =>
    h("button", { type: "button", onclick: (e) => busy(e.currentTarget, async () => (await action(), watchJobs())) }, label);
  const dismiss = () => act("Dismiss", () => api.dismissJob(job.id));
  if (job.status === "done") {
    const open = h("a", { href: `#/clip/${encodeURIComponent(job.clip_id)}` }, "Open clip");
    return h("li", {}, h("span", {}, h("b", {}, job.name), " is ready"), open, dismiss());
  }
  if (job.status === "failed") {
    return h(
      "li",
      { class: "failed" },
      h("span", {}, h("b", {}, job.name), ` could not be added. ${job.error}`),
      act("Try again", () => api.retryJob(job.id)),
      dismiss(),
    );
  }
  const text = job.status === "queued" ? "Waiting" : (STAGES[job.stage] ?? "Starting");
  return h("li", {}, h("span", {}, h("b", {}, job.name), " ", h("span", { class: "muted waiting" }, text)));
}

/** The jobs as rows, with a long queue shortened to a count. */
function jobRows(jobs) {
  const waiting = jobs.filter((job) => job.status === "queued");
  const hidden = new Set(waiting.slice(MAX_WAITING_ROWS));
  const rows = jobs.filter((job) => !hidden.has(job)).map(jobRow);
  if (hidden.size) rows.push(h("li", { class: "muted" }, `${plural(hidden.size, "more video")} waiting`));
  return rows;
}

let timer;
let shown = "";
let unfinished = new Set();
let offline = false;

/** Show progress, and keep looking for new jobs. */
export async function watchJobs() {
  clearTimeout(timer);
  let jobs;
  try {
    jobs = await api.jobs();
  } catch (error) {
    if (!offline) toast(error.message);
    offline = true;
    clearTimeout(timer);
    timer = setTimeout(watchJobs, IDLE_POLL_MS);
    return;
  }
  offline = false;
  const state = JSON.stringify(jobs);
  if (state !== shown) {
    // Redraw only on change, so focus and screen readers are not disturbed.
    shown = state;
    document.getElementById("jobs").replaceChildren(...jobRows(jobs));
  }
  const before = unfinished;
  unfinished = new Set(jobs.filter((job) => ["queued", "running"].includes(job.status)).map((job) => job.id));
  // Finished videos from the watched folder leave the list by themselves.
  const failed = new Set(jobs.filter((job) => job.status === "failed").map((job) => job.id));
  if ([...before].some((id) => !unfinished.has(id) && !failed.has(id))) {
    dispatchEvent(new Event("cliplens:clips-changed"));
  }
  clearTimeout(timer); // another call may have finished meanwhile
  timer = setTimeout(watchJobs, unfinished.size ? POLL_MS : IDLE_POLL_MS);
}
