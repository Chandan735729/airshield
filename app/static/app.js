"use strict";
const $ = (id) => document.getElementById(id);
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const ALERTS = {
  DRONE: "DRONE ALERT: drone detected",
  POSSIBLE_DRONE: "POSSIBLE DRONE: verify manually now",
  REVIEW: "UNCERTAIN: manual review required",
  CLEAR: "No drone detected",
};

function bars(id, scores) {
  const box = $(id);
  box.replaceChildren();
  if (!scores) { box.textContent = "No signal"; return; }
  for (const [name, value] of Object.entries(scores)) {
    const row = document.createElement("div");
    row.className = "bar";
    const label = document.createElement("span");
    label.textContent = name;
    const meter = document.createElement("meter");
    meter.min = 0; meter.max = 1; meter.value = value;
    const number = document.createElement("span");
    number.textContent = pct(value);
    row.append(label, meter, number);
    box.append(row);
  }
}

function show(r) {
  const d = r.decision, f = r.files, base = `/results/${r.id}/`;
  $("result").hidden = false;
  $("alert").className = `banner ${d.alert}`;
  $("alert").textContent = ALERTS[d.alert];
  const name = d.label === "none" ? "No aerial object" : d.label[0].toUpperCase() + d.label.slice(1);
  $("verdict").textContent = d.uncertain ? `Uncertain (best guess: ${name}, ${pct(d.confidence)})` : `${name}: ${pct(d.confidence)}`;
  $("meta").textContent = `${r.name} analysed in ${r.seconds} s`;
  $("reasons").replaceChildren(...[...d.reasons, ...r.notes].map((t) => {
    const li = document.createElement("li");
    li.textContent = t;
    return li;
  }));
  bars("bars-fused", d.probs);
  bars("bars-video", r.video && r.video.scores);
  bars("bars-audio", r.audio && r.audio.scores);

  $("visual").hidden = !r.video;
  $("annotated").hidden = !f.video;
  if (f.video) $("annotated").src = base + f.video; else $("annotated").removeAttribute("src");
  if (f.frame) $("frame").src = base + f.frame;
  $("fig-vcam").hidden = !f.video_cam;
  if (f.video_cam) {
    $("video-cam").src = base + f.video_cam;
    $("vcam-caption").textContent = `${f.video_cam_kind || "Grad-CAM"}: warm areas influenced the "${f.video_cam_class}" score`;
  }
  $("sound").hidden = !f.spectrogram;
  if (f.spectrogram) {
    $("spectrogram").src = base + f.spectrogram;
    $("audio-cam").src = base + f.audio_cam;
    $("acam-caption").textContent = `${f.audio_cam_kind || "Grad-CAM"}: warm areas influenced the audio decision`;
  }
}

async function getJSON(url, options) {
  const res = await fetch(url, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error || `Request failed (${res.status})`);
  return body;
}

async function loadHistory() {
  const items = await getJSON("/api/history");
  $("history").replaceChildren(...items.map((i) => {
    const tr = document.createElement("tr");
    for (const text of [new Date(i.created).toLocaleString(), i.name, `${i.label} (${pct(i.confidence)})`, i.alert.replace("_", " ")]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    }
    tr.onclick = async () => { show((await getJSON(`/api/jobs/${i.id}`)).result); $("result").scrollIntoView(); };
    return tr;
  }));
}

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.target.querySelector("button");
  button.disabled = true;
  $("result").hidden = true;
  $("status").textContent = "Uploading...";
  try {
    const { id } = await getJSON("/api/analyse", { method: "POST", body: new FormData(event.target) });
    for (;;) {
      const job = await getJSON(`/api/jobs/${id}`);
      if (job.status === "done") { show(job.result); break; }
      if (job.status === "error") throw new Error(job.error);
      $("status").textContent = job.status === "queued" ? "Waiting in queue..." : "Analysing...";
      await new Promise((resolve) => setTimeout(resolve, 800));
    }
    $("status").textContent = "";
    await loadHistory();
  } catch (error) {
    $("status").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

getJSON("/api/health").then((h) => {
  if (!h.ready) {
    $("health").hidden = false;
    $("health").textContent = `Models not ready: ${h.missing.join(", ")}`;
  }
});
loadHistory();

// Shareable link to a finished analysis: http://127.0.0.1:5000/#<job id>
const linked = location.hash.slice(1);
if (/^[0-9a-f]{32}$/.test(linked)) {
  getJSON(`/api/jobs/${linked}`).then((job) => job.result && show(job.result)).catch(() => {});
}
