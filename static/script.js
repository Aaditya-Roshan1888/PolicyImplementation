const form = document.getElementById("form");
const statusEl = document.getElementById("status");
const go = document.getElementById("go");

const NAMES = {
  text: "Text", image: "Image", meme: "Meme (text + image)", audio: "Audio", speech_text: "Speech (transcript)",
  video_text: "Video text", video_image: "Video frames", video_meme: "Video meme", video_audio: "Video audio",
};

// show chosen file names and an image preview
document.querySelectorAll(".drop").forEach((drop) => {
  const input = drop.querySelector("input");
  const label = drop.querySelector(".fname");
  const hint = label.textContent;
  const preview = drop.querySelector(".preview");
  input.addEventListener("change", () => {
    const f = input.files[0];
    drop.classList.toggle("has", !!f);
    label.textContent = f ? f.name : hint;
    if (preview) {
      preview.style.display = f ? "block" : "none";
      if (f) preview.src = URL.createObjectURL(f);
    }
  });
  ["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, () => drop.classList.add("over")));
  ["dragleave", "drop"].forEach((e) => drop.addEventListener(e, () => drop.classList.remove("over")));
});

document.getElementById("clear").addEventListener("click", () => {
  form.reset();
  form.querySelectorAll("input[type=file]").forEach((i) => i.dispatchEvent(new Event("change")));
  document.getElementById("result").hidden = true;
  statusEl.textContent = "";
});

const pct = (p) => `${(p * 100).toFixed(1)}%`;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function bar(name, r) {
  const unsure = String(r.label || "").startsWith("Uncertain");
  const hate = r.label === "Hate";
  const color = unsure ? "var(--review)" : hate ? "var(--hate)" : "var(--ok)";
  const tag = unsure ? `<span class="tag unsure">Uncertain</span>`
    : `<span class="tag ${hate ? "hate" : "ok"}">${hate ? "Hate" : "Not hate"}</span>`;
  return `<div class="mod">
    <div class="mod-head"><span class="mod-name">${esc(NAMES[name] || name)}</span>${tag}</div>
    <div class="mod-score" style="color:${color}">${pct(r.hate_probability)}</div>
    <div class="track"><div class="fill" style="width:${pct(r.hate_probability)};background:${color}"></div>
      <div class="tick" style="left:${pct(r.threshold ?? 0.5)}" title="decision threshold"></div></div>
  </div>`;
}

const VERDICT_TEXT = { Harmful: "Harmful content", Review: "Needs human review", Safe: "Safe content" };
const VERDICT_LINE = {
  Harmful: "The combined evidence is above the Harmful threshold.",
  Review: "The evidence is borderline, so a moderator should take a look.",
  Safe: "No modality shows enough evidence of hate.",
};
const VERDICT_COLOR = { Harmful: "#d9480f", Review: "#d98a06", Safe: "#2b8a3e" };

function gauge(p, verdict) {
  const r = 52, c = 2 * Math.PI * r, col = VERDICT_COLOR[verdict];
  return `<svg class="gauge" viewBox="0 0 130 130">
    <circle cx="65" cy="65" r="${r}" fill="none" stroke="#e3e7ef" stroke-width="12"/>
    <circle cx="65" cy="65" r="${r}" fill="none" stroke="${col}" stroke-width="12" stroke-linecap="round"
      stroke-dasharray="${(p * c).toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 65 65)"/>
    <text x="65" y="66" text-anchor="middle" style="font-size:26px;font-weight:700;fill:${col}">${Math.round(p * 100)}%</text>
    <text x="65" y="86" text-anchor="middle" style="font-size:11px;fill:#667085">hate score</text></svg>`;
}

function render(data) {
  const c = data.combined;
  const v = document.getElementById("verdict");
  if (c) {
    const verdict = c.verdict || (c.label === "Hate" ? "Harmful" : "Safe");
    v.className = `card verdict ${verdict}`;
    const parts = Object.entries(c.contributions || {}).sort((a, b) => b[1] - a[1])
      .map(([m, x]) => `<span>${esc(NAMES[m] || m)}: ${(x * 100).toFixed(0)} pts</span>`).join("");
    v.innerHTML = `${gauge(c.hate_probability, verdict)}
      <div><span class="pill ${verdict}">${verdict}</span>
        <div class="verdict-title">${VERDICT_TEXT[verdict]}</div>
        <p>${VERDICT_LINE[verdict]} Strongest signal: <b>${esc(NAMES[c.strongest_modality] || c.strongest_modality)}</b>.</p>
        <p class="small">Safe below 35% &middot; Review from 35% &middot; Harmful from 50%</p>
        ${parts && Object.keys(c.contributions).length > 1 ? `<div class="contrib">${parts}</div>` : ""}
      </div>`;
  }
  document.getElementById("bars").innerHTML =
    Object.entries(data.modalities).map(([k, r]) => bar(k, r)).join("");
  document.getElementById("audio-explain").innerHTML = data.audio_report ? audioPanel(data.audio_report) : "";

  const d = [];
  if (data.extracted_text !== undefined)
    d.push(`<div class="quote"><b>${data.text_from_ocr ? "Text read from the image" : "Caption"}</b>${esc(data.extracted_text || "(no text found)")}</div>`);
  if (data.video_transcript) d.push(`<div class="quote"><b>Speech in the video</b>${esc(data.video_transcript)}</div>`);
  if (data.video_on_screen_text) d.push(`<div class="quote"><b>On-screen text</b>${esc(data.video_on_screen_text)}</div>`);
  if (data.video_frames)
    d.push(`<p class="kv">${data.video_frames.length} video frames checked; highest frame score
      ${pct(Math.max(...data.video_frames.map((f) => f.image_hate_probability)))}.</p>`);
  document.getElementById("details").innerHTML = d.join("");
  document.getElementById("meta").textContent = `Analysed in ${data.seconds} s`;
  document.getElementById("result").hidden = false;
  document.getElementById("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- audio explanation
const shapColor = (v, max) => {
  const a = Math.min(1, Math.abs(v) / (max || 1));
  return v >= 0 ? `rgba(217,72,15,${0.15 + 0.7 * a})` : `rgba(59,91,219,${0.15 + 0.7 * a})`;
};

function waveform(seg) {
  const W = 760, H = 120, env = seg.envelope || [], dur = seg.segments[seg.segments.length - 1].end_s;
  const max = Math.max(...seg.segments.map((s) => Math.abs(s.shap)), 1e-6);
  const x = (t) => (t / dur) * W;
  let svg = `<svg viewBox="0 0 ${W} ${H + 34}" width="100%">`;
  for (const s of seg.segments) {
    svg += `<rect x="${x(s.start_s)}" y="0" width="${x(s.end_s) - x(s.start_s) - 1}" height="${H}"
      fill="${shapColor(s.shap, max)}"><title>${s.start_s}-${s.end_s} s: SHAP ${s.shap >= 0 ? "+" : ""}${s.shap.toFixed(3)}</title></rect>`;
    svg += `<text x="${(x(s.start_s) + x(s.end_s)) / 2}" y="${H + 14}" text-anchor="middle">${s.shap >= 0 ? "+" : ""}${(s.shap * 100).toFixed(0)}</text>`;
    svg += `<text x="${x(s.start_s) + 2}" y="${H + 30}" fill="#667085">${s.start_s}s</text>`;
  }
  const n = env.length, mid = H / 2;
  let path = "";
  env.forEach((e, i) => { const xx = (i / (n - 1)) * W, h = e * (H / 2 - 6); path += `M${xx.toFixed(1)},${(mid - h).toFixed(1)}L${xx.toFixed(1)},${(mid + h).toFixed(1)}`; });
  svg += `<path d="${path}" stroke="#1d2330" stroke-width="2" opacity=".7"/></svg>`;
  return svg;
}

function graphSvg(g) {
  const segs = g.nodes.filter((n) => n.type === "audio_segment");
  const others = g.nodes.filter((n) => n.type !== "audio_segment");
  const W = 760, step = W / Math.max(segs.length, 1), pos = {};
  segs.forEach((n, i) => (pos[n.id] = [step * i + step / 2, 40]));
  others.forEach((n, i) => (pos[n.id] = [(W / (others.length + 1)) * (i + 1), 150]));
  const max = Math.max(...segs.map((n) => Math.abs(n.attribution)), 1e-6);
  let svg = `<svg viewBox="0 0 ${W} 190" width="100%">
    <defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0L10,5L0,10z" fill="#667085"/></marker></defs>`;
  for (const e of g.edges) {
    const [x1, y1] = pos[e.source], [x2, y2] = pos[e.target];
    const temporal = e.relation === "temporal";
    svg += `<line x1="${x1 + (temporal ? 20 : 0)}" y1="${y1}" x2="${x2 - (temporal ? 22 : 0)}" y2="${y2 - (temporal ? 0 : 18)}"
      stroke="${temporal ? "#1d2330" : "#c5cad3"}" stroke-width="${temporal ? 2 : 1}" ${temporal ? 'marker-end="url(#ar)"' : 'stroke-dasharray="3 3"'}/>`;
  }
  for (const n of segs) {
    const [x, y] = pos[n.id];
    svg += `<circle cx="${x}" cy="${y}" r="18" fill="${shapColor(n.attribution, max)}" stroke="${n.harmful_signal ? "#d9480f" : "#c5cad3"}" stroke-width="2"/>
      <text x="${x}" y="${y + 4}" text-anchor="middle">${(n.attribution * 100).toFixed(0)}</text>
      <text x="${x}" y="${y - 24}" text-anchor="middle" fill="#667085">${esc(n.label)}</text>`;
  }
  for (const n of others) {
    const [x, y] = pos[n.id];
    const label = n.type === "acoustic_features" ? "Acoustic manner" : "Transcript";
    const score = n.score == null ? "not scored" : pct(n.score);
    svg += `<rect x="${x - 80}" y="${y - 18}" width="160" height="36" rx="8" fill="${n.harmful_signal ? "#fff0e6" : "#f6f7f9"}"
      stroke="${n.harmful_signal ? "#d9480f" : "#c5cad3"}"/>
      <text x="${x}" y="${y - 3}" text-anchor="middle">${label}</text>
      <text x="${x}" y="${y + 11}" text-anchor="middle" fill="#667085">${score}</text>`;
  }
  return svg + "</svg>";
}

function mannerTable(m) {
  const max = Math.max(...m.features.map((f) => Math.abs(f.shap)), 1e-6);
  const fmt = (v) => (Math.abs(v) < 1 ? v.toFixed(3) : v.toFixed(0));
  const rows = m.features.map((f) => `<tr><td>${esc(f.name)}</td><td>${fmt(f.value)}</td>
    <td>${fmt(f.typical_hate)}</td><td>${fmt(f.typical_non_hate)}</td>
    <td><span class="sbar" style="width:${(Math.abs(f.shap) / max) * 70}px;background:${shapColor(f.shap, max)}"></span>
      ${f.shap >= 0 ? "+" : ""}${(f.shap * 100).toFixed(1)}</td></tr>`).join("");
  return `<table class="feat"><tr><th>Feature</th><th>This clip</th><th>Typical hate</th><th>Typical non-hate</th><th>SHAP (points)</th></tr>${rows}</table>`;
}

function audioPanel(r) {
  const d = r.decision;
  let h = `<div class="panel"><h2>Why the audio got this score</h2>
    <p class="sub">Audio model: ${esc(r.content.model)}. Decision tier, policy clause, SHAP attributions and the content composition graph.</p>
    <p><span class="pill ${d.verdict}">${d.verdict}</span>
      ${d.policy_clause ? ` Policy clause <b>${esc(d.policy_clause.id)}</b> ${esc(d.policy_clause.name || "")}: ${esc(d.policy_clause.description || "")}` : ""}</p>
    <div class="summary">${esc(r.summary)}</div>`;
  if (r.segments) {
    h += `<h3>Which parts of the clip drove the score (SHAP over time)</h3>
      <p class="sub">Each block is about 1 second. Numbers are percentage points added to (red) or taken from (blue) the hate score,
      compared with ordinary neutral speech (${pct(r.segments.reference_probability)}). They add up to this clip's ${pct(r.segments.full_clip_probability)}.</p>
      ${waveform(r.segments)}
      <div class="legend"><span><i style="background:rgba(217,72,15,.75)"></i>pushes toward hate</span><span><i style="background:rgba(59,91,219,.6)"></i>pushes away from hate</span></div>`;
  }
  if (r.timeline) {
    h += `<p class="kv"><b>Over time:</b> ${r.timeline.windows.map((w) => `${w.start_s}-${w.end_s}s ${pct(w.hate_probability)}`).join(" | ")}
      (trend: ${r.timeline.trend})</p>`;
  }
  if (r.manner) {
    h += `<h3 style="margin-top:14px">How it sounds (acoustic manner, SHAP per feature)</h3>
      <p class="sub">A separate model on pitch, loudness, brightness and rhythm says ${pct(r.manner.hate_probability)}
      (average clip ${pct(r.manner.base_value)}). Red features push toward hate.</p>${mannerTable(r.manner)}`;
  }
  if (r.graph) {
    h += `<h3 style="margin-top:14px">Content composition graph</h3>
      <p class="sub">Segment nodes linked in time order (arrows), each tied to the clip's acoustic and transcript nodes. Node colour = SHAP; orange outline = harmful signal.</p>
      ${graphSvg(r.graph)}`;
  }
  if (r.transcript && r.transcript.text) {
    const t = r.transcript;
    h += `<div class="quote"><b>What was said (Whisper transcript)</b>${esc(t.text)}
      ${t.text_score ? `<div class="small muted">Text model on the transcript: ${pct(t.text_score.hate_probability)}</div>` : ""}</div>`;
  }
  for (const n of r.notes || []) h += `<p class="kv">Note: ${esc(n)}</p>`;
  h += `<p class="kv small">Speech check: ${r.speech_check.speech_detected ? "speech detected" : "no speech found"}.</p></div>`;
  return h;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const fd = new FormData(form);
  for (const [k, v] of [...fd.entries()]) if (v instanceof File && !v.name) fd.delete(k);
  if (!fd.has("explain")) fd.append("explain", "false");
  go.disabled = true;
  statusEl.className = "";
  statusEl.innerHTML = `<span class="spinner"></span> Analyzing${fd.get("explain") === "true" ? " and explaining" : ""}... the first request loads the models and can take a minute.`;
  try {
    const res = await fetch("/analyze", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    render(data);
    statusEl.innerHTML = "";
  } catch (err) {
    statusEl.className = "error";
    statusEl.textContent = "Something went wrong: " + err.message;
  } finally {
    go.disabled = false;
  }
});
