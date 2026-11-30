const PAGE_SIZE = 200;
const MODALITIES = ["img", "bm", "uv", "wc"];
const MODALITY_NAMES = { img: "IMG", bm: "BM", uv: "UV", wc: "WC" };
const state = {
  dataset: null,
  sets: [],
  samples: [],
  set: "",
  split: "seg_train",
  query: "",
  offset: 0,
  total: 0,
  selected: "",
  customImage: null,
  selectedModalities: {},
  searchTimer: null,
};

const $ = (selector) => document.querySelector(selector);

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const type = response.headers.get("content-type") || "";
  const data = type.includes("application/json") ? await response.json() : await response.blob();
  if (!response.ok) throw new Error(data?.error || `Request failed (${response.status})`);
  return data;
}

function splitLabel(value) {
  return value === "train" ? "training" : value === "validation" ? "validation" : "not configured";
}

function updateSplitNote() {
  const note = $("#splitNote");
  const part = state.split.endsWith("_train") ? "train" : "val";
  const config = state.dataset.splits.seg;
  const count = part === "train" ? config.training_count : config.validation_count;
  note.textContent = `${part === "train" ? "Training" : "Validation"} set · ${count.toLocaleString()} images · seed ${config.seed} · validation ${(config.validation_fraction * 100).toFixed(1)}%`;
}

async function loadStatus() {
  const [dataset, status] = await Promise.all([api("/api/sets"), api("/api/status")]);
  state.dataset = dataset;
  state.sets = dataset.sets;
  $("#deviceBadge").textContent = status.device;
  $("#sampleCount").textContent = `${dataset.total.toLocaleString()} images`;
  $("#setCount").textContent = `${dataset.sets.length} ${dataset.sets.length === 1 ? "set" : "sets"}`;
  const ready = [status.seg.available ? "Seg ready" : "Seg missing", status.rec.available ? "Rec ready" : "Rec missing"];
  $("#checkpointStatus").textContent = `${ready.join(" · ")} · ${status.device}`;
  $("#itersInput").max = String(status.rec_iters);
  $("#itersInput").value = String(status.rec_iters);
  $("#itersValue").textContent = String(status.rec_iters);
  const setSelect = $("#setSelect");
  setSelect.replaceChildren();
  for (const set of dataset.sets) {
    const option = document.createElement("option");
    option.value = set.name;
    option.textContent = set.name;
    setSelect.append(option);
  }
  state.set = dataset.sets[0]?.name || "";
  updateSplitNote();
}

function updateSamplePosition() {
  const index = state.samples.findIndex((sample) => sample.name === state.selected);
  $("#samplePosition").textContent = index < 0 ? `0 / ${state.total}` : `${state.offset + index + 1} / ${state.total}`;
  $("#prevSample").disabled = state.offset + Math.max(index, 0) <= 0;
  $("#nextSample").disabled = index < 0 || state.offset + index + 1 >= state.total;
}

function renderSampleList() {
  const list = $("#sampleList");
  list.replaceChildren();
  const first = state.total ? state.offset + 1 : 0;
  const last = state.offset + state.samples.length;
  $("#sampleListCount").textContent = state.total > state.samples.length
    ? `${first}–${last} of ${state.total}`
    : `${state.total} ${state.total === 1 ? "sample" : "samples"}`;

  if (!state.samples.length) {
    const empty = document.createElement("p");
    empty.className = "sample-list-empty";
    empty.textContent = "No matching samples";
    list.append(empty);
    return;
  }

  for (const sample of state.samples) {
    const option = document.createElement("button");
    option.type = "button";
    option.className = "sample-option";
    option.dataset.name = sample.name;
    option.textContent = sample.name;
    option.title = sample.name;
    option.setAttribute("aria-pressed", String(sample.name === state.selected));
    option.classList.toggle("active", sample.name === state.selected);
    option.addEventListener("click", () => selectSample(sample));
    list.append(option);
  }
}

async function loadSamples({ keepSelection = false } = {}) {
  clearCustomImage();
  if (!state.set) return;
  const params = new URLSearchParams({
    set: state.set,
    q: state.query,
    split: state.split,
    offset: String(state.offset),
    limit: String(PAGE_SIZE),
  });
  const result = await api(`/api/samples?${params}`);
  state.samples = result.samples;
  state.total = result.total;
  renderSampleList();
  if (!result.samples.length) {
    state.selected = "";
    state.selectedModalities = {};
    $("#sampleTitle").textContent = "No image selected";
    $("#sampleSplits").textContent = "";
    updateSamplePosition();
    clearPreviews();
    return;
  }
  const selected = keepSelection ? result.samples.find((sample) => sample.name === state.selected) : null;
  await selectSample(selected || result.samples[0]);
}

function clearPreviews() {
  for (const modality of document.querySelectorAll(".modality")) {
    const frame = modality.querySelector(".image-frame");
    frame.classList.add("missing");
    frame.dataset.message = "select an image";
    modality.querySelector("img").removeAttribute("src");
    const dimensions = modality.querySelector(".dimensions");
    if (dimensions) dimensions.textContent = "";
  }
  $("#resultsWrap").hidden = true;
}

function selectSample(sample) {
  if (!sample) return;
  clearCustomImage();
  $("#importStatus").textContent = "";
  state.selected = sample.name;
  state.selectedModalities = sample.modalities;
  document.querySelectorAll(".sample-option").forEach((option) => {
    const active = option.dataset.name === sample.name;
    option.classList.toggle("active", active);
    option.setAttribute("aria-pressed", String(active));
  });
  $("#sampleTitle").textContent = sample.name;
  $("#sampleTitle").title = sample.name;
  $("#sampleSplits").textContent = `Seg ${splitLabel(sample.splits.seg)} · Rec ${splitLabel(sample.splits.rec)}`;
  updateSamplePosition();

  const urlBase = `/api/preview?set=${encodeURIComponent(state.set)}&name=${encodeURIComponent(sample.name)}&kind=`;
  for (const modality of document.querySelectorAll(".modality")) {
    const kind = modality.dataset.kind;
    const frame = modality.querySelector(".image-frame");
    const image = modality.querySelector("img");
    const dimensions = modality.querySelector(".dimensions");
    if (dimensions) dimensions.textContent = "";
    frame.classList.remove("missing");
    frame.removeAttribute("data-message");
    if (!sample.modalities[kind]) {
      image.removeAttribute("src");
      frame.classList.add("missing");
      frame.dataset.message = `${MODALITY_NAMES[kind]} is not present`;
      continue;
    }
    image.onload = () => {
      if (dimensions) dimensions.textContent = `${image.naturalWidth} × ${image.naturalHeight}`;
    };
    image.onerror = () => {
      frame.classList.add("missing");
      frame.dataset.message = `${MODALITY_NAMES[kind]} preview unavailable`;
    };
    image.src = `${urlBase}${kind}&v=${Date.now()}`;
  }
  $("#resultsWrap").hidden = true;
  clearError();
}

function moveSample(direction) {
  const index = state.samples.findIndex((sample) => sample.name === state.selected);
  const next = index + direction;
  if (next >= 0 && next < state.samples.length) {
    selectSample(state.samples[next]);
  } else if (direction < 0 && state.offset > 0) {
    state.offset = Math.max(0, state.offset - PAGE_SIZE);
    loadSamples().then(() => selectSample(state.samples[state.samples.length - 1]));
  } else if (direction > 0 && state.offset + state.samples.length < state.total) {
    state.offset += PAGE_SIZE;
    loadSamples();
  }
}

function clearError() {
  $("#errorBox").hidden = true;
  $("#errorBox").textContent = "";
}

function showError(message) {
  $("#errorBox").textContent = message;
  $("#errorBox").hidden = false;
}

function updateRecSettings() {
  const active = $("#recCheck").checked;
  $("#iterSetting").classList.toggle("disabled", !active);
  const seg = $("#segCheck").checked;
  const summary = $("#maskSummary");
  if (!active) {
    summary.textContent = "";
  } else if (seg) {
    summary.textContent = "Rec uses the Seg prediction.";
  } else if (state.customImage) {
    summary.textContent = "Imported images have no WC mask; select Seg + Rec.";
  } else {
    summary.textContent = "Rec uses the ground-truth WC mask.";
  }
}

function clearCustomImage() {
  if (state.customImage?.objectUrl) URL.revokeObjectURL(state.customImage.objectUrl);
  state.customImage = null;
}

function showImportedImage(blob, name, source) {
  clearCustomImage();
  const objectUrl = URL.createObjectURL(blob);
  state.customImage = { blob, name, source, objectUrl };
  state.selected = name;
  state.selectedModalities = { img: true, bm: false, uv: false, wc: false };
  document.querySelectorAll(".sample-option").forEach((option) => {
    option.classList.remove("active");
    option.setAttribute("aria-pressed", "false");
  });
  $("#sampleTitle").textContent = name;
  $("#sampleTitle").title = name;
  $("#sampleSplits").textContent = `${source} image`;
  $("#samplePosition").textContent = "imported";
  $("#prevSample").disabled = true;
  $("#nextSample").disabled = true;

  for (const modality of document.querySelectorAll(".modality")) {
    const kind = modality.dataset.kind;
    const frame = modality.querySelector(".image-frame");
    const image = modality.querySelector("img");
    const dimensions = modality.querySelector(".dimensions");
    if (kind !== "img") {
      image.removeAttribute("src");
      if (dimensions) dimensions.textContent = "";
      frame.classList.add("missing");
      frame.dataset.message = `${MODALITY_NAMES[kind]} is not available for imported images`;
      continue;
    }
    frame.classList.remove("missing");
    frame.removeAttribute("data-message");
    image.onload = () => {
      if (dimensions) dimensions.textContent = `${image.naturalWidth} × ${image.naturalHeight}`;
    };
    image.onerror = () => {
      frame.classList.add("missing");
      frame.dataset.message = "Could not preview this image";
    };
    image.src = objectUrl;
  }
  $("#resultsWrap").hidden = true;
  $("#importStatus").textContent = `${source} image loaded · ${name}`;
  clearError();
  updateRecSettings();
}

async function loadLocalImage(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    $("#importStatus").textContent = "Choose a supported image file.";
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    $("#importStatus").textContent = "Image is too large (20 MB maximum).";
    return;
  }
  showImportedImage(file, file.name, "Local");
}

function openDialog(src, title) {
  $("#dialogImage").src = src;
  $("#dialogTitle").textContent = title;
  $("#imageDialog").showModal();
}

function renderResults(results, device) {
  const row = $("#resultsGrid");
  row.replaceChildren();
  results.forEach((result, index) => {
    if (index > 0) {
      const arrow = document.createElement("span");
      arrow.className = "result-arrow";
      arrow.setAttribute("aria-hidden", "true");
      arrow.textContent = "→";
      row.append(arrow);
    }
    const card = document.createElement("article");
    card.className = "result-card";
    const title = document.createElement("h3");
    title.textContent = result.title;
    const detail = document.createElement("p");
    detail.textContent = result.detail;
    if (result.image) {
      const image = document.createElement("img");
      image.src = `data:image/png;base64,${result.image}`;
      image.alt = result.title;
      image.addEventListener("click", () => openDialog(image.src, result.title));
      card.append(title, detail, image);
    } else {
      const unavailable = document.createElement("div");
      unavailable.className = "result-empty";
      unavailable.textContent = result.detail;
      card.append(title, unavailable);
    }
    row.append(card);
  });
  $("#resultDevice").textContent = device;
  $("#resultsWrap").hidden = false;
}

async function runSelected() {
  clearError();
  const seg = $("#segCheck").checked;
  const rec = $("#recCheck").checked;
  if (!seg && !rec) {
    showError("Select Seg, Rec, or both.");
    return;
  }
  if (!state.selected) {
    showError("Select an image first.");
    return;
  }
  if (state.customImage && rec && !seg) {
    showError("Rec-only needs the dataset WC mask. Select Seg + Rec for an imported image.");
    return;
  }
  const button = $("#runButton");
  button.disabled = true;
  button.textContent = "Running…";
  $("#runNote").textContent = "Inference running locally…";
  try {
    const result = state.customImage
      ? await api(`/api/run-image?seg=${seg}&rec=${rec}&iters=${Number($("#itersInput").value)}`, {
        method: "POST",
        headers: { "Content-Type": state.customImage.blob.type || "application/octet-stream" },
        body: state.customImage.blob,
      })
      : await api("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          set: state.set,
          name: state.selected,
          seg,
          rec,
          iters: Number($("#itersInput").value),
        }),
      });
    renderResults(result.results, result.device);
    $("#runNote").textContent = `${result.results.length} output${result.results.length === 1 ? "" : "s"} · no files written`;
  } catch (error) {
    showError(error.message);
    $("#runNote").textContent = "Run did not complete.";
  } finally {
    button.disabled = false;
    button.textContent = "Run ↗";
  }
}

async function start() {
  try {
    await loadStatus();
    await loadSamples();
  } catch (error) {
    $("#sampleTitle").textContent = "Could not load dataset";
    showError(error.message);
  }
}

$("#setSelect").addEventListener("change", (event) => {
  state.set = event.target.value;
  state.offset = 0;
  state.selected = "";
  loadSamples();
});
$("#splitSelect").addEventListener("change", (event) => {
  state.split = event.target.value;
  state.offset = 0;
  state.selected = "";
  updateSplitNote();
  loadSamples();
});
$("#searchInput").addEventListener("input", (event) => {
  state.query = event.target.value;
  state.offset = 0;
  clearTimeout(state.searchTimer);
  state.searchTimer = setTimeout(() => loadSamples(), 160);
});
$("#localImage").addEventListener("change", (event) => {
  loadLocalImage(event.target.files?.[0]);
  event.target.value = "";
});
$("#dropZone").addEventListener("dragover", (event) => {
  event.preventDefault();
  $("#dropZone").classList.add("dragging");
});
$("#dropZone").addEventListener("dragleave", () => $("#dropZone").classList.remove("dragging"));
$("#dropZone").addEventListener("drop", (event) => {
  event.preventDefault();
  $("#dropZone").classList.remove("dragging");
  loadLocalImage(event.dataTransfer.files?.[0]);
});
$("#urlForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  const url = $("#imageUrl").value.trim();
  if (!url) return;
  const button = $("#loadUrl");
  button.disabled = true;
  $("#importStatus").textContent = "Fetching image…";
  try {
    const blob = await api("/api/import-url", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    const parsed = new URL(url);
    const leaf = decodeURIComponent(parsed.pathname.split("/").filter(Boolean).pop() || "");
    showImportedImage(blob, leaf || parsed.hostname, "Online");
  } catch (error) {
    $("#importStatus").textContent = error.message;
  } finally {
    button.disabled = false;
  }
});
$("#prevSample").addEventListener("click", () => moveSample(-1));
$("#nextSample").addEventListener("click", () => moveSample(1));
$("#runButton").addEventListener("click", runSelected);
$("#recCheck").addEventListener("change", updateRecSettings);
$("#segCheck").addEventListener("change", updateRecSettings);
$("#itersInput").addEventListener("input", (event) => {
  $("#itersValue").textContent = event.target.value;
});
document.querySelectorAll(".expand-button").forEach((button) => {
  button.addEventListener("click", () => {
    const modality = button.closest(".modality");
    const image = modality.querySelector("img");
    if (image.getAttribute("src")) openDialog(image.src, `${modality.dataset.kind.toUpperCase()} · ${state.selected}`);
  });
});
$(".dialog-close").addEventListener("click", () => $("#imageDialog").close());
$("#imageDialog").addEventListener("click", (event) => {
  if (event.target === $("#imageDialog")) $("#imageDialog").close();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "/" && !["INPUT", "SELECT"].includes(document.activeElement.tagName)) {
    event.preventDefault();
    $("#searchInput").focus();
  } else if (event.key === "ArrowRight" && !["INPUT", "SELECT"].includes(document.activeElement.tagName)) {
    moveSample(1);
  } else if (event.key === "ArrowLeft" && !["INPUT", "SELECT"].includes(document.activeElement.tagName)) {
    moveSample(-1);
  }
});

start();
