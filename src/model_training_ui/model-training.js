"use strict";

const app = {
  token: localStorage.getItem("modelTrainingToken") || "", connected: false,
  captureInFlight: false, queueRefreshInFlight: false, products: [], session: null,
  workingSessions: [], exportedSessions: [], reviewSessionId: null,
  reviewMode: "working", readOnly: false, frames: [], frame: null, frameIndex: -1,
  image: null, imageVariant: null, imageRequest: 0, originalLoading: false,
  box: null, dragStart: null, dragOrigin: null, drawing: false,
  view: { zoom: 1, panX: 0, panY: 0, mode: "draw" },
  pointers: new Map(), gesture: null
};
const el = Object.fromEntries([...document.querySelectorAll("[id]")].map(node => [node.id, node]));

function authHeaders(json = false) {
  const headers = { Authorization: `Bearer ${app.token}` };
  if (json) headers["Content-Type"] = "application/json";
  return headers;
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try { detail = (await response.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return response.json();
}

function status(message, failed = false) {
  el.status.textContent = message;
  el.status.style.color = failed ? "#aa3d24" : "";
}

async function connect() {
  app.connected = false;
  app.token = el.token.value.trim();
  localStorage.setItem("modelTrainingToken", app.token);
  app.products = [];
  el["catalog-warning"].textContent = "";
  el["catalog-warning"].hidden = true;
  renderProducts();
  el.connect.disabled = true;
  el.connect.textContent = "Loading...";
  el.product.disabled = true;
  el["product-search"].disabled = true;
  el["start-session"].disabled = true;
  el["product-loading"].hidden = false;
  el.product.setAttribute("aria-busy", "true");
  status("Loading current products from aishopS...");
  try {
    const [products, cameras] = await Promise.all([
      api("/model-training/api/products", {cache: "no-store"}), api("/model-training/api/cameras")
    ]);
    app.products = products.products;
    el["catalog-warning"].textContent = products.warning || "";
    el["catalog-warning"].hidden = !products.warning;
    renderProducts();
    renderSessionProducts();
    document.getElementById("collection-warning").hidden = !cameras.cameras.some(item => item.collectionMode);
    renderOptions(el.camera, cameras.cameras, item => item.cameraIndex, item => `Camera ${item.cameraNumber} - ${item.status}`);
    el.camera.dataset.items = JSON.stringify(cameras.cameras);
    restoreCameraSelection();
    updateCamera();
    try { app.session = await api("/model-training/api/sessions/active"); } catch (_) { app.session = null; }
    renderSession();
    await refreshSessionLists(false);
    await loadQueue();
    app.connected = true;
    status(`Connected. Loaded ${products.products.length} current products.`);
  } catch (error) { status(error.message, true); }
  finally {
    el.connect.disabled = false;
    el.connect.textContent = "Connect";
    el.product.disabled = !app.connected;
    el["product-search"].disabled = !app.connected;
    el["start-session"].disabled = !app.connected;
    el["product-loading"].hidden = true;
    el.product.setAttribute("aria-busy", "false");
    renderSession();
    setReviewEnabled(Boolean(app.frame));
  }
}

function renderOptions(select, items, value, label) {
  select.replaceChildren(...items.map(item => {
    const option = document.createElement("option"); option.value = value(item); option.textContent = label(item); return option;
  }));
}

function intentLabel(intent) {
  return intent === "validation" ? "Validation" : intent === "gold_test" ? "Held-out test" : "Training";
}

function sessionLabel(session, exported = false) {
  const description = session.productCode ? `${session.productName} · ${sessionCameraLabel(session)} · ${session.scenario}` : `Walk ${new Date(session.startedAtUnixMilliseconds).toLocaleString()} · ${session.sessionId.slice(0, 8)}`;
  const base = `${intentLabel(session.datasetIntent)} · ${description}`;
  if (exported) return `${base} · ${session.exportedCount} frames · ${session.datasetVersions.join(", ")}`;
  return `${base} · ${session.pendingCount} pending · ${session.unexportedCount} ready`;
}

function renderSessionSelect(select, sessions, placeholder, exported = false) {
  const selected = select.value;
  const options = [document.createElement("option")];
  options[0].value = ""; options[0].textContent = sessions.length ? placeholder : `No ${placeholder.toLowerCase()}`;
  for (const session of sessions) {
    const option = document.createElement("option");
    option.value = session.sessionId;
    option.textContent = sessionLabel(session, exported);
    options.push(option);
  }
  select.replaceChildren(...options);
  if (sessions.some(session => session.sessionId === selected)) select.value = selected;
}

async function refreshSessionLists(preserveSelection = true) {
  const previousId = preserveSelection ? app.reviewSessionId : null;
  const [working, exported] = await Promise.all([
    api("/model-training/api/sessions?group=working"),
    api("/model-training/api/sessions?group=exported")
  ]);
  app.workingSessions = working.sessions;
  app.exportedSessions = exported.sessions;
  renderSessionSelect(el["working-session"], app.workingSessions, "Choose working session");
  renderSessionSelect(el["exported-session"], app.exportedSessions, "Choose exported session", true);

  const preserved = previousId && (
    (app.reviewMode === "working" && app.workingSessions.some(item => item.sessionId === previousId))
    || (app.reviewMode === "exported" && app.exportedSessions.some(item => item.sessionId === previousId))
  );
  if (preserved) {
    el[`${app.reviewMode}-session`].value = previousId;
    return;
  }
  const preferred = app.session && app.workingSessions.find(item => item.sessionId === app.session.sessionId);
  const first = preferred || app.workingSessions[0];
  app.reviewMode = "working";
  app.readOnly = false;
  app.reviewSessionId = first ? first.sessionId : null;
  el["working-session"].value = app.reviewSessionId || "";
  el["exported-session"].value = "";
}

async function selectReviewSession(mode) {
  const select = el[`${mode}-session`];
  app.reviewMode = mode;
  app.readOnly = mode === "exported";
  app.reviewSessionId = select.value || null;
  el[mode === "working" ? "exported-session" : "working-session"].value = "";
  await loadQueue();
}

function productSearchText(value) {
  return String(value ?? "").normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().trim();
}

function productMatchesSearch(item, query) {
  const normalized = productSearchText(query);
  return [item.name, item.code, item.barCode].some(value => productSearchText(value).includes(normalized));
}

function renderProducts() {
  const selected = el.product.value;
  const query = el["product-search"].value;
  const matches = app.products.filter(item => productMatchesSearch(item, query));
  renderOptions(el.product, matches, item => item.code, item => `${item.name} (${item.code})`);
  const placeholder = document.createElement("option");
  placeholder.value = ""; placeholder.textContent = "Select product while reviewing";
  el.product.prepend(placeholder);
  el.product.value = matches.some(item => item.code === selected) ? selected : "";
  el["product-match-count"].textContent = `${matches.length} of ${app.products.length} products`;
  
}

function updateCamera() {
  const cameras = JSON.parse(el.camera.dataset.items || "[]");
  const camera = cameras.find(item => String(item.cameraIndex) === el.camera.value);
  if (!camera) return;
  localStorage.setItem("modelTrainingCameraIndex", String(camera.cameraIndex));
  el.stream.src = `${camera.streamUrl}?t=${Date.now()}`;
  el["camera-state"].textContent = camera.status;
}

function restoreCameraSelection() {
  const storedCameraIndex = localStorage.getItem("modelTrainingCameraIndex");
  if (storedCameraIndex === null) return;
  const available = [...el.camera.options].some(option => option.value === storedCameraIndex);
  if (available) el.camera.value = storedCameraIndex;
}

function renderSessionProducts() {
  const selected = el["session-product"].value;
  const query = el["session-product-search"].value;
  const matches = app.products.filter(item => productMatchesSearch(item, query));
  renderOptions(el["session-product"], matches, item => item.code, item => item.name);
  const empty = document.createElement("option"); empty.value = ""; empty.textContent = "Select product";
  el["session-product"].prepend(empty);
  el["session-product"].value = matches.some(item => item.code === selected) ? selected : "";
}

function sessionCameraLabel(session) {
  return session.cameraNumber == null ? "Camera from each crop" : `Camera ${session.cameraNumber}`;
}

function selectedSessionConfig() {
  const config = {productCode: el["session-product"].value, datasetIntent: el["dataset-intent"].value, scenario: el["session-source"].value};
  if (!config.productCode) throw new Error("Select a product first.");
  if (config.scenario !== "assisted_crop") {
    if (el.camera.value === "") throw new Error("Select a camera first.");
    config.cameraIndex = Number(el.camera.value);
  }
  return config;
}

async function createSessionFromSelection() {
  app.session = await api("/model-training/api/sessions", {
    method: "POST",
    headers: authHeaders(true),
    body: JSON.stringify(selectedSessionConfig())
  });
  renderSession();
  app.reviewMode = "working";
  app.readOnly = false;
  app.reviewSessionId = app.session.sessionId;
  await refreshSessionLists();
  return app.session;
}

async function startSession() {
  try {
    await createSessionFromSelection();
    await loadQueue();
    status(`${intentLabel(app.session.datasetIntent)} session started. ${sessionCameraLabel(app.session)}.`);
  } catch (error) { status(error.message, true); }
}

function renderSession() {
  const active = app.session && app.session.status === "active";

  el.camera.disabled = Boolean(active && app.session.cameraIndex != null);
  el["session-source"].disabled = Boolean(active);
  if (active) el["session-source"].value = app.session.scenario === "assisted_crop" ? "assisted_crop" : "other";
  el["camera-label"].textContent = el["session-source"].value === "assisted_crop" ? "Preview camera (not required for frozen crops)" : "Session camera";
  const assisted = el["session-source"].value === "assisted_crop" && (!active || app.session.cameraIndex == null);
  el["hands-free"].hidden = !assisted;
  el["hands-free"].disabled = !app.connected || app.handsFreeBusy;
  el["hands-free-state"].hidden = !assisted || !active;
  if (!active || app.handsFreeSid !== app.session.sessionId) displayHandsFree(null);
  el["dataset-intent"].disabled = !app.connected || Boolean(active);
  if (active) {
    const intent = app.session.datasetIntent === "development" ? "training" : app.session.datasetIntent;
    if (![...el["dataset-intent"].options].some(option => option.value === intent)) {
      el["dataset-intent"].add(new Option(intentLabel(intent), intent));
    }
    el["dataset-intent"].value = intent;
  }
  el["session-product"].disabled = !app.connected || Boolean(active);
  el["session-product-search"].disabled = !app.connected || Boolean(active);
  el["start-session"].disabled = !app.connected || Boolean(active);
  if (active && app.session.productCode) {
    el["session-product-search"].value = "";
    renderSessionProducts();
    if (![...el["session-product"].options].some(option => option.value === app.session.productCode)) {
      el["session-product"].add(new Option(app.session.productName, app.session.productCode));
    }
    el["session-product"].value = app.session.productCode;
    if (app.session.cameraIndex != null && el.camera.value !== String(app.session.cameraIndex)) {
      el.camera.value = String(app.session.cameraIndex); updateCamera();
    }
  }
  el.capture.disabled = !active || !app.session.productCode || app.captureInFlight;
  if (active && app.session.scenario === "assisted_crop") el.capture.disabled = true;
  el["stop-session"].disabled = !active || app.captureInFlight;
  el["session-summary"].textContent = active
    ? `${intentLabel(app.session.datasetIntent)} / ${app.session.productName || "Legacy mixed session: stop and create a new session"} / ${sessionCameraLabel(app.session)} / ${app.session.frameCount} captures`
    : "No active session";
}

async function captureOne() {
  if (!app.session || app.captureInFlight) return;
  const session = app.session;
  app.captureInFlight = true;
  renderSession();
  try {
    status("Requesting native 4K still...");
    await api(`/model-training/api/sessions/${session.sessionId}/captures`, { method: "POST", headers: authHeaders(true), body: JSON.stringify({cameraIndex: session.cameraIndex}) });
    if (app.session?.sessionId === session.sessionId) {
      app.session.frameCount += 1;
      app.reviewMode = "working"; app.readOnly = false; app.reviewSessionId = session.sessionId;
    }
    status("Capture saved. Continue collecting or review later.");
  } catch (error) { status(error.message, true); }
  finally { app.captureInFlight = false; renderSession(); }
  // Session lists and image downloads must not keep the shutter disabled.
  void refreshQueueState();
}

async function loadQueue(preserveCurrent = false, pendingCount = null) {
  el["delete-selected-session"].disabled = !app.reviewSessionId;
  const currentFrameId = app.frame && app.frame.frameId;
  if (!app.reviewSessionId) { app.frames = []; clearFrame(); return; }
  const session = encodeURIComponent(app.reviewSessionId);
  const path = app.readOnly
    ? `/model-training/api/frames?sessionId=${session}&exportedOnly=true&limit=500`
    : `/model-training/api/frames?status=needs_review&sessionId=${session}&limit=500`;
  const result = await api(path);
  app.frames = result.frames;
  updatePendingCount(pendingCount === null ? app.frames.length : pendingCount);
  const currentFrame = currentFrameId && app.frames.find(item => item.frameId === currentFrameId);
  if (preserveCurrent && currentFrame) return;
  if (app.frames.length) await showFrame(app.frames[0]); else clearFrame();
}

function updatePendingCount(count) {
  el["review-count"].textContent = app.readOnly ? `${count} exported` : `${count} pending`;
}

async function refreshQueueState() {
  if (!app.connected || app.queueRefreshInFlight || document.visibilityState === "hidden") return;
  app.queueRefreshInFlight = true;
  try {
    const sid = app.session?.sessionId;
    if (sid && app.session.scenario === "assisted_crop" && !app.handsFreeBusy) {
      const state = await api(`/model-training/api/sessions/${sid}/hands-free`);
      if (app.session?.sessionId === sid && !app.handsFreeBusy) displayHandsFree(state);
    }
    const previousMode = app.reviewMode;
    const previousSessionId = app.reviewSessionId;
    await refreshSessionLists();
    if (previousMode !== app.reviewMode || previousSessionId !== app.reviewSessionId) {
      await loadQueue();
      return;
    }
    if (app.readOnly || !app.reviewSessionId) return;
    const state = await api(`/model-training/api/frames/review-state?sessionId=${encodeURIComponent(app.reviewSessionId)}&limit=500`);
    updatePendingCount(state.count);
    const localIds = app.frames.map(item => item.frameId);
    const changed = localIds.length !== state.frameIds.length
      || localIds.some((frameId, index) => frameId !== state.frameIds[index]);
    if (changed) await loadQueue(true, state.count);
  } catch (error) {
    console.warn("Could not refresh model-training review queue:", error);
  } finally {
    app.queueRefreshInFlight = false;
  }
}

async function showFrame(frame) {
  resetView();
  app.frame = frame; app.image = null; app.imageVariant = null; app.originalLoading = false;
  app.box = frame.annotations[0] || null;
  const proposals = [...(frame.proposals || [])].sort((a, b) => b.score - a.score);
  el["proposal-field"].hidden = !frame.proposals || app.readOnly;
  el.proposal.replaceChildren(new Option("Draw manually", ""));
  proposals.forEach((p,i) => el.proposal.add(new Option(p.label + " " + Math.round(p.score*100) + "%", String(i))));
  const selectProposal = () => {
    const p = el.proposal.value === "" ? null : proposals[Number(el.proposal.value)];
    const b = p?.boundingBoxInCrop;
    app.box = b ? {productCode:frame.productCode, x1:b.x1/frame.width, y1:b.y1/frame.height,
      x2:b.x2/frame.width, y2:b.y2/frame.height} : null;
    renderCanvas();
  };
  el.proposal.onchange = selectProposal;
  const matching = proposals.findIndex(p => p.label === frame.productCode);
  if (!app.box && proposals.length && !app.readOnly) {
    el.proposal.value = String(matching >= 0 ? matching : 0);
    selectProposal();
  }
  el["proposal-target"].textContent = "Accept saves the box as " + (frame.productName || frame.productCode || "the selected product") + ".";
  el["product-search"].value = "";
  renderProducts();
  el.product.value = app.box?.productCode || frame.productCode || "";
  el.scenario.value = frame.scenario === "other" ? "" : frame.scenario;
  app.frameIndex = app.frames.findIndex(item => item.frameId === frame.frameId);
  loadFrameImage("review");
  const position = app.frameIndex >= 0 ? ` / frame ${app.frameIndex + 1} of ${app.frames.length}` : "";
  const mode = app.readOnly ? " / exported read-only" : "";
  el["frame-caption"].textContent = `${intentLabel(frame.datasetIntent)} / ${frame.productName || "Unlabeled"} / camera ${frame.cameraNumber} / ${frame.scenario}${position}${mode}`;
  el["canvas-wrap"].classList.remove("empty"); el["empty-review"].hidden = true; el["review-canvas"].style.display = "block";
  setReviewEnabled(true);
}

function clearFrame() {
  el["proposal-field"].hidden = true;
  app.imageRequest += 1;
  app.frame = null; app.frameIndex = -1; app.image = null; app.imageVariant = null;
  app.originalLoading = false; app.box = null; resetView();
  el["canvas-wrap"].classList.add("empty"); el["empty-review"].hidden = false; el["review-canvas"].style.display = "none";
  setReviewEnabled(false); updatePendingCount(0);
}

function setReviewEnabled(enabled) {
  const reviewSession = [...app.workingSessions, ...app.exportedSessions].find(item => item.sessionId === app.frame?.sessionId);
  ["product", "product-search"].forEach(id => el[id].disabled = !enabled || app.readOnly || Boolean(reviewSession?.productCode));
  el.scenario.disabled = !enabled || app.readOnly;
  ["accept", "redraw", "not-visible", "uncertain", "reject"].forEach(id => el[id].disabled = !enabled || app.readOnly);
  ["draw-mode", "pan-mode", "zoom-in", "zoom-out", "zoom-reset"].forEach(id => el[id].disabled = !enabled);
  el["previous-frame"].disabled = !enabled || app.frameIndex <= 0;
  el["next-frame"].disabled = !enabled || app.frameIndex < 0 || app.frameIndex >= app.frames.length - 1;
}

async function moveFrame(offset) {
  const next = app.frameIndex + offset;
  if (next >= 0 && next < app.frames.length) await showFrame(app.frames[next]);
}
function resizeCanvas() { if (!app.image) return; el["review-canvas"].width = app.image.naturalWidth; el["review-canvas"].height = app.image.naturalHeight; }

function loadFrameImage(variant) {
  if (!app.frame) return;
  const frameId = app.frame.frameId;
  const request = ++app.imageRequest;
  const image = new Image();
  image.onload = () => {
    if (!app.frame || app.frame.frameId !== frameId || request !== app.imageRequest) return;
    app.image = image; app.imageVariant = variant; app.originalLoading = false;
    resizeCanvas(); applyView(); renderCanvas();
  };
  image.onerror = () => {
    if (request !== app.imageRequest) return;
    app.originalLoading = false;
    if (variant === "original") status("Could not load the 4K image; zooming the review proxy instead.", true);
    else status("Could not load the review image.", true);
  };
  image.src = `${app.frame.imageUrls[variant]}&t=${Date.now()}`;
}

function ensureOriginalImage() {
  if (!app.frame || app.imageVariant === "original" || app.originalLoading) return;
  app.originalLoading = true;
  loadFrameImage("original");
}

function resetView() {
  app.view = { zoom: 1, panX: 0, panY: 0, mode: "draw" };
  app.pointers.clear(); app.gesture = null; app.dragStart = null; app.dragOrigin = null; app.drawing = false;
  applyView();
}

function resetZoom() {
  app.view.zoom = 1; app.view.panX = 0; app.view.panY = 0;
  app.gesture = null; applyView();
}

function clampPan() {
  const canvas = el["review-canvas"], wrap = el["canvas-wrap"];
  const maxX = Math.max(0, (canvas.offsetWidth * app.view.zoom - wrap.clientWidth) / 2);
  const maxY = Math.max(0, (canvas.offsetHeight * app.view.zoom - wrap.clientHeight) / 2);
  app.view.panX = Math.max(-maxX, Math.min(maxX, app.view.panX));
  app.view.panY = Math.max(-maxY, Math.min(maxY, app.view.panY));
}

function applyView() {
  const canvas = el["review-canvas"];
  if (!canvas) return;
  clampPan();
  canvas.style.transform = `translate3d(${app.view.panX}px, ${app.view.panY}px, 0) scale(${app.view.zoom})`;
  canvas.classList.toggle("pan-mode", app.view.mode === "pan");
  el["draw-mode"]?.classList.toggle("active", app.view.mode === "draw");
  el["pan-mode"]?.classList.toggle("active", app.view.mode === "pan");
  if (el["zoom-level"]) {
    const source = app.originalLoading ? "loading 4K" : app.imageVariant === "original" ? "4K" : "proxy";
    el["zoom-level"].textContent = `${Math.round(app.view.zoom * 100)}% · ${source}`;
  }
}

function setMode(mode) {
  app.view.mode = mode; app.dragStart = null; app.dragOrigin = null;
  app.drawing = false; app.gesture = null;
  applyView();
}

function setZoom(value, focalX = null, focalY = null) {
  const previous = app.view.zoom;
  const next = Math.max(1, Math.min(8, value));
  if (Math.abs(next - previous) < .001) return;
  if (focalX !== null && focalY !== null) {
    const wrap = el["canvas-wrap"].getBoundingClientRect();
    const relativeX = focalX - (wrap.left + wrap.width / 2) - app.view.panX;
    const relativeY = focalY - (wrap.top + wrap.height / 2) - app.view.panY;
    app.view.panX += relativeX * (1 - next / previous);
    app.view.panY += relativeY * (1 - next / previous);
  }
  app.view.zoom = next;
  if (next === 1) { app.view.panX = 0; app.view.panY = 0; }
  if (next > 1) ensureOriginalImage();
  applyView();
}

function renderCanvas() {
  if (!app.image) return;
  const canvas = el["review-canvas"], ctx = canvas.getContext("2d");
  ctx.drawImage(app.image, 0, 0, canvas.width, canvas.height);
  if (!app.box) return;
  const x = app.box.x1 * canvas.width, y = app.box.y1 * canvas.height;
  const w = (app.box.x2 - app.box.x1) * canvas.width, h = (app.box.y2 - app.box.y1) * canvas.height;
  const renderedWidth = Math.max(1, canvas.getBoundingClientRect().width);
  const displayScale = canvas.width / renderedWidth;
  ctx.strokeStyle = "#d8f26a"; ctx.lineWidth = Math.max(2 * displayScale, canvas.width / 800); ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = "#d8f26a"; ctx.fillRect(x, Math.max(0, y - 30), Math.min(w, 260), 30);
  ctx.fillStyle = "#17211c"; ctx.font = "bold 20px sans-serif"; ctx.fillText(app.box.productCode || "Select product", x + 7, Math.max(21, y - 8));
  if (!app.readOnly) {
    const radius = 8 * displayScale;
    ctx.fillStyle = "#fffdf7"; ctx.strokeStyle = "#12634a"; ctx.lineWidth = 2 * displayScale;
    for (const handle of boxHandles(app.box)) {
      ctx.beginPath(); ctx.arc(handle.x * canvas.width, handle.y * canvas.height, radius, 0, Math.PI * 2);
      ctx.fill(); ctx.stroke();
    }
  }
}

function point(event) {
  const rect = el["review-canvas"].getBoundingClientRect();
  return { x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)) };
}

function boxHandles(box) {
  return [
    { name: "nw", x: box.x1, y: box.y1 }, { name: "ne", x: box.x2, y: box.y1 },
    { name: "sw", x: box.x1, y: box.y2 }, { name: "se", x: box.x2, y: box.y2 }
  ];
}

function boxHit(event) {
  if (!app.box) return null;
  const rect = el["review-canvas"].getBoundingClientRect();
  const current = point(event), handleRadius = 18;
  const handle = boxHandles(app.box).find(item =>
    Math.hypot((current.x - item.x) * rect.width, (current.y - item.y) * rect.height) <= handleRadius
  );
  if (handle) return { type: "resize", handle: handle.name };
  if (current.x >= app.box.x1 && current.x <= app.box.x2 && current.y >= app.box.y1 && current.y <= app.box.y2) {
    return { type: "move" };
  }
  return null;
}

function resizeBox(startBox, handle, current) {
  const minimum = .003, box = { ...startBox };
  if (handle.includes("w")) box.x1 = Math.max(0, Math.min(current.x, startBox.x2 - minimum));
  if (handle.includes("e")) box.x2 = Math.min(1, Math.max(current.x, startBox.x1 + minimum));
  if (handle.includes("n")) box.y1 = Math.max(0, Math.min(current.y, startBox.y2 - minimum));
  if (handle.includes("s")) box.y2 = Math.min(1, Math.max(current.y, startBox.y1 + minimum));
  return box;
}

function moveBox(startBox, startPoint, current) {
  const width = startBox.x2 - startBox.x1, height = startBox.y2 - startBox.y1;
  const x1 = Math.max(0, Math.min(1 - width, startBox.x1 + current.x - startPoint.x));
  const y1 = Math.max(0, Math.min(1 - height, startBox.y1 + current.y - startPoint.y));
  return { ...startBox, x1, y1, x2: x1 + width, y2: y1 + height };
}

function pointerDistance(first, second) { return Math.hypot(second.x - first.x, second.y - first.y); }
function pointerMidpoint(first, second) { return { x: (first.x + second.x) / 2, y: (first.y + second.y) / 2 }; }

el["review-canvas"].addEventListener("pointerdown", event => {
  event.preventDefault();
  el["review-canvas"].setPointerCapture(event.pointerId);
  app.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  if (app.pointers.size === 2) {
    const [first, second] = [...app.pointers.values()];
    app.gesture = { type: "pinch", distance: pointerDistance(first, second), midpoint: pointerMidpoint(first, second), zoom: app.view.zoom, panX: app.view.panX, panY: app.view.panY };
    app.dragStart = null; app.dragOrigin = null; app.drawing = false;
    return;
  }
  if (app.view.mode === "pan") {
    app.gesture = { type: "pan", pointerId: event.pointerId, x: event.clientX, y: event.clientY, panX: app.view.panX, panY: app.view.panY };
    el["review-canvas"].classList.add("panning");
  } else if (!app.readOnly) {
    const hit = boxHit(event);
    if (hit) {
      app.gesture = { ...hit, pointerId: event.pointerId, box: { ...app.box }, startPoint: point(event) };
      return;
    }
    app.dragStart = point(event); app.dragOrigin = { x: event.clientX, y: event.clientY };
    app.drawing = false;
  }
});
el["review-canvas"].addEventListener("pointermove", event => {
  if (!app.pointers.has(event.pointerId)) return;
  event.preventDefault();
  app.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
  if (app.gesture?.type === "pinch" && app.pointers.size >= 2) {
    const [first, second] = [...app.pointers.values()];
    const midpoint = pointerMidpoint(first, second);
    const nextZoom = Math.max(1, Math.min(8, app.gesture.zoom * pointerDistance(first, second) / Math.max(1, app.gesture.distance)));
    const wrap = el["canvas-wrap"].getBoundingClientRect();
    const centerX = wrap.left + wrap.width / 2, centerY = wrap.top + wrap.height / 2;
    app.view.zoom = nextZoom;
    app.view.panX = app.gesture.panX + (midpoint.x - app.gesture.midpoint.x) + (app.gesture.midpoint.x - centerX - app.gesture.panX) * (1 - nextZoom / app.gesture.zoom);
    app.view.panY = app.gesture.panY + (midpoint.y - app.gesture.midpoint.y) + (app.gesture.midpoint.y - centerY - app.gesture.panY) * (1 - nextZoom / app.gesture.zoom);
    if (nextZoom > 1) ensureOriginalImage();
    applyView(); return;
  }
  if (app.gesture?.type === "pan" && app.gesture.pointerId === event.pointerId) {
    app.view.panX = app.gesture.panX + event.clientX - app.gesture.x;
    app.view.panY = app.gesture.panY + event.clientY - app.gesture.y;
    applyView(); return;
  }
  if (app.gesture?.type === "resize" && app.gesture.pointerId === event.pointerId) {
    app.box = resizeBox(app.gesture.box, app.gesture.handle, point(event));
    renderCanvas(); return;
  }
  if (app.gesture?.type === "move" && app.gesture.pointerId === event.pointerId) {
    app.box = moveBox(app.gesture.box, app.gesture.startPoint, point(event));
    renderCanvas(); return;
  }
  if (!app.dragStart || app.view.mode !== "draw") return;
  const current = point(event);
  if (!app.drawing && Math.hypot(event.clientX - app.dragOrigin.x, event.clientY - app.dragOrigin.y) < 3) return;
  if (!app.drawing) { app.box = null; app.drawing = true; }
  app.box = { productCode: el.product.value, x1: Math.min(app.dragStart.x, current.x), y1: Math.min(app.dragStart.y, current.y), x2: Math.max(app.dragStart.x, current.x), y2: Math.max(app.dragStart.y, current.y) }; renderCanvas();
});
function endPointer(event) {
  event.preventDefault(); app.pointers.delete(event.pointerId);
  app.dragStart = null; app.dragOrigin = null; app.drawing = false;
  el["review-canvas"].classList.remove("panning");
  if (app.pointers.size < 2) app.gesture = null;
}
el["review-canvas"].addEventListener("pointerup", endPointer);
el["review-canvas"].addEventListener("pointercancel", endPointer);
el["review-canvas"].addEventListener("wheel", event => {
  event.preventDefault();
  setZoom(app.view.zoom * (event.deltaY < 0 ? 1.25 : .8), event.clientX, event.clientY);
}, { passive: false });
el["review-canvas"].addEventListener("contextmenu", event => event.preventDefault());

async function accept() {
  if (!app.frame || !app.box || app.box.x2 - app.box.x1 < .003 || app.box.y2 - app.box.y1 < .003) { status("Draw a non-empty product box first.", true); return; }
  if (!el.product.value) { status("Select the product before accepting.", true); return; }
  app.box.productCode = el.product.value;
  try {
    await api(`/model-training/api/frames/${app.frame.frameId}/annotations`, { method: "PUT", headers: authHeaders(true), body: JSON.stringify({ boxes: [app.box], productCode: el.product.value, scenario: el.scenario.value || "other" }) });
    await api(`/model-training/api/frames/${app.frame.frameId}/accept`, { method: "POST", headers: authHeaders() });
    await advance("Frame accepted.", "pan");
  } catch (error) { status(error.message, true); }
}

async function finalize(action, message) {
  if (!app.frame) return;
  try {
    await api(`/model-training/api/frames/${app.frame.frameId}/annotations`, { method: "PUT", headers: authHeaders(true), body: JSON.stringify({boxes: [], productCode: el.product.value || null, scenario: el.scenario.value || "other"}) });
    await api(`/model-training/api/frames/${app.frame.frameId}/${action}`, { method: "POST", headers: authHeaders() }); await advance(message); }
  catch (error) { status(error.message, true); }
}

async function advance(message, nextMode = "draw") {
  const removedIndex = app.frameIndex;
  app.frames = app.frames.filter(item => item.frameId !== app.frame.frameId);
  updatePendingCount(app.frames.length);
  if (app.frames.length) {
    await showFrame(app.frames[Math.min(removedIndex, app.frames.length - 1)]);
    setMode(nextMode);
  } else clearFrame();
  await refreshSessionLists();
  status(message);
}
async function exportDataset() {
  const button = el.export;
  if (button.disabled) return;
  const label = button.textContent;
  const output = el["export-result"];
  button.disabled = true;
  button.textContent = "Exporting reviewed frames...";
  output.textContent = "Creating the dataset. Large exports may take several minutes.";
  try {
    const result = await api("/model-training/api/datasets", { method: "POST", headers: authHeaders() });
    output.textContent = JSON.stringify({ datasetVersion: result.datasetVersion, counts: result.counts, warning: result.splitWarning, path: result.path }, null, 2);
    status(`${result.datasetVersion} exported.`);
  } catch (error) {
    output.textContent = `Export not confirmed: ${error.message}. Check the dataset list before retrying.`;
    status(error.message, true);
    return;
  } finally {
    button.textContent = label;
    button.disabled = false;
  }
  try { await refreshSessionLists(); }
  catch (error) { status(`Dataset exported, but session refresh failed: ${error.message}`, true); }
}

async function deleteSelectedSession() {
  const sessionId = app.reviewSessionId;
  const session = [...app.workingSessions, ...app.exportedSessions].find(item => item.sessionId === sessionId);
  if (!session || app.captureInFlight) return;
  const label = session.productCode
    ? `${session.productName} / ${sessionCameraLabel(session)}`
    : `Legacy mixed session ${session.sessionId}`;
  if (!confirm(`Delete selected session?\n${label}\n${session.frameCount} images\nSession ID: ${sessionId}\n\nCaptures and annotations will be deleted. Exported datasets remain unchanged.`)) return;
  el["delete-selected-session"].disabled = true;
  try {
    await api(`/model-training/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE", headers: authHeaders(true),
      body: JSON.stringify({confirmation: "DELETE SELECTED SESSION"})
    });
    if (app.session?.sessionId === sessionId) app.session = null;
    app.reviewSessionId = null; app.frames = []; clearFrame();
    await refreshSessionLists(false); await loadQueue(); renderSession();
    status(`Deleted ${label}. Exported datasets were preserved.`);
  } catch (error) { status(error.message, true); }
  finally { el["delete-selected-session"].disabled = !app.reviewSessionId; }
}


el.token.value = app.token;
function displayHandsFree(state) {
  app.handsFreeSid = app.session?.sessionId;
  app.handsFreeRunning = Boolean(state?.running);
  el["hands-free"].textContent = app.handsFreeRunning ? "Pause hands-free collection" : "Start hands-free collection";
  const counts = Object.entries(state?.cameras || {}).map(([i, reasons]) =>
    `Camera ${Number(i)+1}: ${Object.entries(reasons).map(([r,n]) => n+" "+r).join(", ")}`);
  el["hands-free-state"].textContent = [app.handsFreeRunning ? "Collecting for review" : "Hands-free paused",
    ...counts, state?.error].filter(Boolean).join(" | ");
}
el["hands-free"].onclick = async () => {
  if (app.handsFreeBusy) return;
  app.handsFreeBusy = true;
  el["hands-free"].disabled = true;
  try {
    if (!app.session || app.session.status !== "active") await createSessionFromSelection();
    const action = app.handsFreeRunning ? "pause" : "start";
    displayHandsFree(await api(`/model-training/api/sessions/${app.session.sessionId}/hands-free/${action}`,
      {method:"POST", headers:authHeaders()}));
  } catch (error) { status(error.message, true); }
  finally { app.handsFreeBusy = false; renderSession(); }
};
el["session-source"].addEventListener("change", renderSession);
el["delete-selected-session"].addEventListener("click", deleteSelectedSession);
el["session-product-search"].addEventListener("input", renderSessionProducts);
el["stop-session"].addEventListener("click", async () => {
  if (!app.session) return;
  try {
    app.session = await api(`/model-training/api/sessions/${app.session.sessionId}/stop`, {method: "POST", headers: authHeaders()});
    renderSession(); await refreshSessionLists(); status("Session stopped. Select a product and camera to start the next session.");
  } catch (error) { status(error.message, true); }
});
el.connect.addEventListener("click", connect); el["start-session"].addEventListener("click", startSession); el.capture.addEventListener("click", captureOne); el.camera.addEventListener("change", updateCamera);
el["working-session"].addEventListener("change", () => selectReviewSession("working"));
el["exported-session"].addEventListener("change", () => selectReviewSession("exported"));
el["previous-frame"].addEventListener("click", () => moveFrame(-1));
el["next-frame"].addEventListener("click", () => moveFrame(1));
el["product-search"].addEventListener("input", renderProducts);
el.product.addEventListener("change", () => { if (app.box) { app.box.productCode = el.product.value; renderCanvas(); } });
el["draw-mode"].addEventListener("click", () => setMode("draw"));
el["pan-mode"].addEventListener("click", () => setMode("pan"));
el["zoom-in"].addEventListener("click", () => setZoom(app.view.zoom * 1.5));
el["zoom-out"].addEventListener("click", () => setZoom(app.view.zoom / 1.5));
el["zoom-reset"].addEventListener("click", resetZoom);
el.accept.addEventListener("click", accept); el.redraw.addEventListener("click", () => { setMode("draw"); app.box = null; renderCanvas(); });
el["not-visible"].addEventListener("click", () => finalize("not-visible", "Valid negative recorded."));
el.uncertain.addEventListener("click", () => finalize("uncertain", "Frame marked uncertain.")); el.reject.addEventListener("click", () => finalize("reject", "Frame rejected.")); el.export.addEventListener("click", exportDataset);
window.addEventListener("resize", () => { applyView(); renderCanvas(); });
document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") refreshQueueState(); });
window.setInterval(refreshQueueState, 2000);
if (app.token) connect();
