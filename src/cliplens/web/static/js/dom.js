/** Build an element. Strings become text nodes, so model output can never inject markup. */
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

let toastTimer;
export function toast(message) {
  const box = document.getElementById("toast");
  box.textContent = message;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (box.textContent = ""), 6000);
}

/** Run an action from a button: block double clicks and show failures. */
export async function busy(button, action) {
  button.disabled = true;
  try {
    return await action();
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
  }
}

export const plural = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

const parse = (value) => {
  const date = new Date(value || NaN);
  return Number.isNaN(date.getTime()) ? null : date;
};
export const clipDate = (clip) => parse(clip.timestamp_start);
export const formatTime = (date) =>
  date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
export const formatDay = (date) => {
  const days = Math.round((new Date().setHours(0, 0, 0, 0) - new Date(date).setHours(0, 0, 0, 0)) / 864e5);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  const year = date.getFullYear() === new Date().getFullYear() ? undefined : "numeric";
  return date.toLocaleDateString([], { weekday: "long", day: "numeric", month: "long", year });
};
export const formatMoment = (value) => {
  const date = parse(value);
  return date ? `${formatDay(date)}, ${formatTime(date)}` : "Time unknown";
};
export const place = (clip) => [clip.room_id, clip.camera_id].filter(Boolean).join(", ").replaceAll("_", " ");
export const people = (clip) => {
  const unknown = clip.unknown_person_count;
  return [...clip.known_persons, unknown && plural(unknown, "unidentified person", "unidentified people")]
    .filter(Boolean)
    .join(", ");
};
