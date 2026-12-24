import { api } from "./api.js";
import { busy, h } from "./dom.js";

const POSES = [
  { id: "straight", label: "Straight", guide: "Look straight at the camera" },
  { id: "left", label: "Left", guide: "Turn your head to your left" },
  { id: "right", label: "Right", guide: "Turn your head to your right" },
];

const CAMERA_ERRORS = {
  NotAllowedError: "Camera access is blocked. Allow it for this page in the browser, and for the browser in the system settings.",
  NotFoundError: "No camera found on this computer.",
  NotReadableError: "The camera is in use by another app.",
};

/** Take one photo per pose, then enroll them together. */
export function openCamera(onSaved) {
  const shots = new Map(); // pose id to { blob, url }
  let pose = POSES[0];
  let stream = null;
  let closed = false;

  const video = h("video", { autoplay: true, playsinline: true, "aria-label": "Camera preview" });
  video.muted = true;
  const guide = h("p", { class: "guide", role: "status" });
  const problem = h("p", { class: "problem", role: "alert" });
  const name = h("input", { list: "names", autocomplete: "off", required: true });
  const shoot = h("button", { class: "primary", type: "button", disabled: true, onclick: () => busy(shoot, takePhoto) }, "Take photo");
  const save = h("button", { class: "primary" }, "Save person");
  const slots = POSES.map((p) => h("button", { type: "button", class: "slot", onclick: () => retake(p) }));

  const draw = () => {
    const complete = shots.size === POSES.length;
    POSES.forEach((p, i) => {
      const shot = shots.get(p.id);
      slots[i].replaceChildren(shot ? h("img", { src: shot.url, alt: "" }) : h("span", { class: "none" }), h("span", {}, p.label));
      slots[i].setAttribute("aria-label", shot ? `${p.label}: taken. Take it again` : `${p.label}: not taken yet`);
      slots[i].toggleAttribute("data-current", !complete && p === pose);
    });
    if (complete) guide.textContent = "All three photos are good. Select one to take it again.";
    else guide.textContent = stream ? pose.guide : "Allow the camera if the browser asks";
    shoot.hidden = complete;
    save.hidden = save.disabled = !complete;
  };

  const discard = (p) => {
    const shot = shots.get(p.id);
    if (shot) URL.revokeObjectURL(shot.url);
    shots.delete(p.id);
  };

  const retake = (p) => {
    discard(p);
    pose = p;
    problem.textContent = "";
    draw();
  };

  async function takePhoto() {
    const taking = pose;
    problem.textContent = "";
    const canvas = h("canvas", { width: video.videoWidth, height: video.videoHeight });
    // Only the preview is mirrored. The photo is not, so left and right stay true.
    canvas.getContext("2d").drawImage(video, 0, 0);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    const data = new FormData();
    data.set("pose", taking.id);
    data.set("photo", blob, `${taking.id}.jpg`);
    const result = await api.checkPhoto(data);
    if (closed || taking !== pose) return;
    if (result.problem) {
      problem.textContent = result.problem;
      return;
    }
    discard(taking);
    shots.set(taking.id, { blob, url: URL.createObjectURL(blob) });
    pose = POSES.find((p) => !shots.has(p.id)) ?? pose;
    draw();
    if (shots.size === POSES.length) (name.value.trim() ? save : name).focus();
  }

  const submit = (event) => {
    event.preventDefault();
    if (shots.size < POSES.length) return;
    busy(save, async () => {
      const data = new FormData();
      data.set("name", name.value);
      for (const p of POSES) data.append("photos", shots.get(p.id).blob, `${p.id}.jpg`);
      const result = await api.enroll(data);
      dialog.close();
      onSaved(result);
    });
  };

  const stopCamera = () => stream?.getTracks().forEach((track) => track.stop());
  const close = () => {
    closed = true;
    stopCamera();
    POSES.forEach(discard);
    dialog.remove();
  };

  const dialog = h(
    "dialog",
    { "aria-label": "Take photos", class: "camera", onclose: close },
    h(
      "form",
      { onsubmit: submit },
      h("h2", {}, "Take photos"),
      h("div", { class: "preview" }, video),
      guide,
      problem,
      h("div", { class: "slots" }, slots),
      h("label", {}, "Name", name),
      h("div", { class: "actions" }, h("button", { type: "button", onclick: () => dialog.close() }, "Cancel"), shoot, save),
    ),
  );
  document.body.append(dialog);
  draw();
  dialog.showModal();

  startCamera();
  async function startCamera() {
    try {
      if (!navigator.mediaDevices) throw new Error("This browser cannot use the camera here. Open ClipLens at http://localhost.");
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      if (closed) return stopCamera(); // closed while the browser was asking for permission
      video.srcObject = stream;
      await video.play();
      shoot.disabled = false;
      draw();
      shoot.focus();
    } catch (error) {
      if (closed) return;
      guide.textContent = "The camera did not start";
      problem.textContent = CAMERA_ERRORS[error.name] ?? error.message;
    }
  }
}
