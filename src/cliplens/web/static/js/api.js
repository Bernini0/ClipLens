async function request(method, path, body) {
  const options = { method };
  if (body instanceof FormData) options.body = body;
  else if (body) {
    options.body = JSON.stringify(body);
    options.headers = { "Content-Type": "application/json" };
  }
  let response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new Error("ClipLens is not responding. Check that `cliplens serve` is still running.");
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (${response.status})`);
  }
  return data;
}

const id = encodeURIComponent;

export const api = {
  status: () => request("GET", "/status"),
  clips: () => request("GET", "/clips"),
  deleteClip: (clip) => request("DELETE", `/clips/${id(clip)}`),
  search: (query) => request("POST", "/search", { query }),
  addVideo: (form) => request("POST", "/videos", form),
  watch: () => request("GET", "/watch"),
  startWatching: (options) => request("PUT", "/watch", options),
  stopWatching: () => request("DELETE", "/watch"),
  folders: (path) => request("GET", `/folders?path=${id(path)}`),
  jobs: () => request("GET", "/jobs"),
  retryJob: (job) => request("POST", `/jobs/${id(job)}/retry`),
  dismissJob: (job) => request("DELETE", `/jobs/${id(job)}`),
  people: () => request("GET", "/people"),
  enroll: (form) => request("POST", "/people", form),
  checkPhoto: (form) => request("POST", "/photo-check", form),
  removePerson: (name) => request("DELETE", `/people/${id(name)}`),
  personPhoto: (name) => `/api/people/${id(name)}/photo`,
  faces: () => request("GET", "/faces"),
  nameFace: (face, name) => request("POST", `/faces/${id(face)}/name`, { name }),
  deleteFace: (face) => request("DELETE", `/faces/${id(face)}`),
  crop: (face) => `/api/faces/${id(face)}/crop`,
  thumbnail: (clip) => `/api/clips/${id(clip)}/thumbnail`,
  media: (clip) => `/api/clips/${id(clip)}/media`,
};
