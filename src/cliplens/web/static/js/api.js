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
  jobs: () => request("GET", "/jobs"),
  retryJob: (job) => request("POST", `/jobs/${id(job)}/retry`),
  dismissJob: (job) => request("DELETE", `/jobs/${id(job)}`),
  thumbnail: (clip) => `/api/clips/${id(clip)}/thumbnail`,
  media: (clip) => `/api/clips/${id(clip)}/media`,
};
