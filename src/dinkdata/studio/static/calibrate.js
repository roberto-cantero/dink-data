// Calibrate page. It shows the camera's median picture or a single frame, asks for each
// named point and 3 to 5 points along each court line in turn, takes rectangles over the
// watermark and the logo, and keeps the clicks in full-resolution video pixels. Python fits the clicks, checks them and saves the
// calibration (dinkdata.studio.calibrate). A fit suggests the camera setup. The page picks it
// until the person picks one, and saving sets the picked setup on the camera's catalog rows.
"use strict";

const LOUPE_ZOOM = 4; // the loupe shows the picture 4x larger than the page does
const GRAB_PX = 8; // a press this close to a placed point, in screen pixels, can drag it
const DRAG_PX = 3; // the pointer must move this far, in screen pixels, before a press drags
const RECT_MIN_PX = 4; // a rectangle narrower or shorter than this, in screen pixels, is a slip

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const img = $("image");
const overlay = $("overlay");
const loupe = $("loupe");

let session = null;
let order = []; // point and line names in the order the page asks for them
let clicks = {}; // point name -> [x, y] in full-resolution pixels
let lines = {}; // court line name -> [[x, y], ...] clicked along it
let done = new Set(); // lines finished with Enter or by reaching the most points
let skipped = new Set();
let rects = []; // overlay rectangles, [x_min, y_min, x_max, y_max] in full-resolution pixels
let rectMode = false; // R: a drag draws a rectangle instead of placing a point
let drawing = null; // [x, y] where the rectangle being drawn started
let history = []; // {name, skip, before, cleared} or {rects}: each change, for Backspace
let current = 0; // index into order of the step to click next, or order.length when done
let view = { single: false, at: 0 }; // at: index into session.frames
let singleUsed = null; // the frame last shown on its own, saved as single_frame
let fit = null; // the last fit from the server
let stale = false; // a click changed since the fit
let showFit = true;
let setupPicked = false; // the person picked the setup, so a fit no longer replaces it
let press = null; // {point, grab, x, y}: a press not yet released, and the point it may drag
let drag = null; // key of the point being dragged, see pointKeys
let pointer = null; // last pointer position in full-resolution pixels

// ---- server ----

async function api(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: body === undefined ? {} : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  return { ok: response.ok, data };
}

async function start() {
  const { ok, data } = await api("/api/session");
  if (!ok) return say("Couldn't load the session.", true);
  session = data;
  order = session.diagram.order;
  stage.style.aspectRatio = `${session.width} / ${session.height}`;
  overlay.width = session.width;
  overlay.height = session.height;
  $("who").textContent = `${session.camera_id} · ${session.video_id} · ${session.labeller}`;
  const r2 = $("r2");
  r2.textContent = session.r2.on ? "R2 on" : "R2 off";
  r2.className = session.r2.on ? "" : "off";
  r2.title = session.r2.on
    ? "Saves go to R2, then to this Mac."
    : "Saves stay on this Mac. Start with uv run --env-file .env to upload them.";
  for (const setup of session.diagram.setups) {
    const option = document.createElement("option");
    option.value = setup;
    option.textContent = setup;
    $("setup").append(option);
  }
  view.at = Math.floor(session.frames.length / 2);
  const loaded = load(session.start);
  drawDiagram();
  showPicture();
  const saved = session.versions.length
    ? `Saved versions: ${session.versions.map((v) => `v${v}`).join(", ")}.`
    : "No saved version yet.";
  say(`${saved} ${loaded}`);
  render();
}

// Put the start's clicks, rectangles and setup on the page, and say where they came from.
function load(start) {
  const saved = start.clicks;
  rects = saved.overlay_rects.map((r) => [...r]);
  if (start.from_version === null) {
    const copied = start.rects_from === null ? ""
      : ` ${rects.length} rectangle${rects.length === 1 ? "" : "s"} copied from v${start.rects_from}. Check they still cover the overlays.`;
    return `Click each highlighted point, then points along each highlighted line.${copied}`;
  }
  clicks = { ...saved.keypoints, ...saved.net_tops };
  lines = Object.fromEntries(Object.entries(saved.line_points).map(([n, p]) => [n, p.map((q) => [...q])]));
  done = new Set(Object.keys(lines));
  // A step the saved version has no click for was skipped there, so it stays skipped here.
  skipped = new Set(order.filter((name) => !(name in clicks) && !(name in lines)));
  current = order.length;
  singleUsed = saved.single_frame;
  const at = session.frames.indexOf(saved.single_frame);
  if (at >= 0) view.at = at;
  if (saved.setup) {
    $("setup").value = saved.setup;
    setupPicked = true;
  }
  return `Editing v${start.from_version}: its clicks, rectangles and setup are loaded. Saving makes a new version.`;
}

function body() {
  return {
    keypoints: Object.fromEntries(Object.entries(clicks).filter(([n]) => !isNet(n))),
    net_tops: Object.fromEntries(Object.entries(clicks).filter(([n]) => isNet(n))),
    // The contract needs 2 points on a line, so a line just started is left out.
    line_points: Object.fromEntries(Object.entries(lines).filter(([, p]) => p.length >= 2)),
    overlay_rects: rects,
    single_frame: singleUsed,
    setup: $("setup").value || null,
  };
}

async function runFit() {
  say("Fitting…");
  const { ok, data } = await api("/api/fit", body());
  if (!ok) {
    fit = null;
    showMessages(data.errors || ["The fit failed."], [], true);
    say("The fit was refused.", true);
    return render();
  }
  fit = data;
  stale = false;
  showFit = true;
  if (!setupPicked) $("setup").value = data.suggested;
  showSuggestion();
  showMessages([], data.warnings, false);
  say(`Held-back error ${data.error_px.toFixed(2)} px. Check the fitted lines and the worst points.`);
  render();
}

// The fit's suggestion beside the setup menu, marked when the person picked another setup.
function showSuggestion() {
  const el = $("suggested");
  if (!fit) {
    el.textContent = "";
    return;
  }
  const why = `${fit.height_ft.toFixed(1)} ft up, turned ${fit.yaw_deg.toFixed(0)}° off the centre line`;
  const override = $("setup").value !== fit.suggested;
  el.textContent = override
    ? `The fit suggests ${fit.suggested} (${why}). Saving keeps your pick.`
    : `Suggested from the fit: ${why}.`;
  el.classList.toggle("override", override);
}

async function save() {
  // Clicks changed since the fit, so the suggestion in the menu may be for the old pose.
  if (stale && !setupPicked) {
    await runFit();
    if (!fit) return say("Nothing was saved: the fit for the setup suggestion was refused.", true);
  }
  say("Saving…");
  const { ok, data } = await api("/api/save", body());
  if (!ok) {
    showMessages(data.errors || ["The save failed."], [], true);
    // A refusal with a version means R2 holds that version, so its number is taken.
    if (data.version == null) return say("Nothing was saved.", true);
    session.versions.push(data.version);
    return say(`The save of v${data.version} didn't finish. The message says what to do.`, true);
  }
  session.versions.push(data.version);
  const where = data.uploaded ? "R2 and this Mac" : "this Mac only";
  const rows = data.catalog_rows;
  const catalog = rows === null ? "The catalog isn't touched with R2 off."
    : rows === 0 ? "The catalog already had this setup."
    : `Set ${$("setup").value} on ${rows} catalog row${rows === 1 ? "" : "s"}.`;
  say(`Saved v${data.version} to ${where}. ${catalog}`);
}

// ---- picture ----

function showPicture() {
  if (view.single) {
    const frame = session.frames[view.at];
    singleUsed = frame;
    img.src = `${session.frame_url}/${frame}`;
    $("view").textContent = `Single frame ${frame} (${view.at + 1} of ${session.frames.length}). M for the median.`;
  } else {
    img.src = session.median_url;
    $("view").textContent = `Median of ${session.frames.length} frames. M for a single frame.`;
  }
}

function toVideo(event) {
  const rect = stage.getBoundingClientRect();
  return [
    ((event.clientX - rect.left) / rect.width) * session.width,
    ((event.clientY - rect.top) / rect.height) * session.height,
  ];
}

function screenScale() {
  return stage.getBoundingClientRect().width / session.width;
}

// Every placed point by key: a point's name, or "line:index" for a point along a line.
function pointKeys() {
  const keyed = Object.entries(clicks);
  for (const [name, points] of Object.entries(lines)) {
    points.forEach((p, i) => keyed.push([`${name}:${i}`, p]));
  }
  return keyed;
}

function movePoint(key, point) {
  const [name, index] = key.split(":");
  if (index === undefined) clicks[name] = point;
  else lines[name][Number(index)] = point;
}

function nearest(point) {
  const limit = GRAB_PX / screenScale();
  let best = null;
  let bestDistance = limit;
  for (const [key, [x, y]] of pointKeys()) {
    const d = Math.hypot(x - point[0], y - point[1]);
    if (d <= bestDistance) {
      best = key;
      bestDistance = d;
    }
  }
  return best;
}

function clamp(point) {
  return [
    Math.min(Math.max(point[0], 0), session.width),
    Math.min(Math.max(point[1], 0), session.height),
  ];
}

// Pointer events carry fractional screen coordinates on high-density screens, which mouse
// events round to whole pixels. A press places the highlighted point where it went down. It
// drags a placed point only when the press starts on one and then moves, so a point can be
// placed right beside another.
stage.addEventListener("pointerdown", (event) => {
  if (!session || event.button !== 0) return;
  const point = clamp(toVideo(event));
  if (rectMode) drawing = point;
  press = { point, grab: rectMode ? null : nearest(point), x: event.clientX, y: event.clientY };
  try {
    stage.setPointerCapture(event.pointerId); // keep a drag going outside the stage
  } catch {
    // a pointer the browser no longer tracks can't be captured, and needn't be
  }
});

stage.addEventListener("pointermove", (event) => {
  if (!session) return;
  const rect = stage.getBoundingClientRect();
  const inside =
    event.clientX >= rect.left && event.clientX <= rect.right &&
    event.clientY >= rect.top && event.clientY <= rect.bottom;
  pointer = inside || press ? clamp(toVideo(event)) : null;
  if (press && press.grab && !drag) {
    if (Math.hypot(event.clientX - press.x, event.clientY - press.y) >= DRAG_PX) {
      drag = press.grab;
      stage.classList.add("dragging");
    }
  }
  if (drag && pointer) {
    movePoint(drag, pointer);
    stale = true;
    render();
  }
  if (drawing) render();
  drawLoupe(event);
});

stage.addEventListener("pointerup", () => {
  if (!press) return;
  const released = press;
  press = null;
  if (drawing) {
    const start = drawing;
    drawing = null;
    return finishRect(start, pointer || released.point);
  }
  if (drag) {
    drag = null;
    stage.classList.remove("dragging");
    return render();
  }
  if (current >= order.length) {
    return say("Every step is placed or skipped. Drag a point to move it, or pick one to redo.");
  }
  place(order[current], released.point);
});

stage.addEventListener("pointerleave", () => {
  if (!press) {
    pointer = null;
    loupe.hidden = true;
  }
});

function drawLoupe(event) {
  if (!pointer || !img.complete || !img.naturalWidth) {
    loupe.hidden = true;
    return;
  }
  loupe.hidden = false;
  const rect = stage.getBoundingClientRect();
  const size = loupe.width;
  // Keep the loupe beside the cursor, flipped to stay inside the stage.
  let left = event.clientX - rect.left + 24;
  let top = event.clientY - rect.top - size - 24;
  if (left + size > rect.width) left = event.clientX - rect.left - size - 24;
  if (top < 0) top = event.clientY - rect.top + 24;
  loupe.style.left = `${left}px`;
  loupe.style.top = `${top}px`;

  const ctx = loupe.getContext("2d");
  const span = size / (LOUPE_ZOOM * screenScale()); // video pixels across the loupe
  const sx = pointer[0] - span / 2;
  const sy = pointer[1] - span / 2;
  const toImage = img.naturalWidth / session.width;
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(img, sx * toImage, sy * toImage, span * toImage, span * toImage, 0, 0, size, size);
  const k = size / span;
  ctx.save();
  ctx.translate(-sx * k, -sy * k);
  ctx.scale(k, k);
  drawRects(ctx, 1 / k);
  drawCourt(ctx, 1 / k);
  drawClicks(ctx, 1 / k, false);
  ctx.restore();
  ctx.strokeStyle = "rgba(255, 64, 64, 0.9)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(size / 2, 0);
  ctx.lineTo(size / 2, size / 2 - 6);
  ctx.moveTo(size / 2, size / 2 + 6);
  ctx.lineTo(size / 2, size);
  ctx.moveTo(0, size / 2);
  ctx.lineTo(size / 2 - 6, size / 2);
  ctx.moveTo(size / 2 + 6, size / 2);
  ctx.lineTo(size, size / 2);
  ctx.stroke();
}

// ---- clicks ----

function isNet(name) {
  return name.startsWith("net_top_");
}

function isLine(name) {
  return name in session.diagram.lines;
}

function finished(name) {
  if (skipped.has(name)) return true;
  return isLine(name) ? done.has(name) : name in clicks;
}

function place(name, point) {
  skipped.delete(name);
  stale = true;
  if (!isLine(name)) {
    history.push({ name, skip: false, before: clicks[name] });
    clicks[name] = point;
    return advance();
  }
  history.push({ name, skip: false });
  (lines[name] ||= []).push(point);
  if (lines[name].length >= session.diagram.line_points.max) return finishLine();
  render();
}

// Enter: the current line has enough points, so move to the next step.
function finishLine() {
  const name = order[current];
  if (current >= order.length || !isLine(name)) return;
  const { min, max } = session.diagram.line_points;
  const count = (lines[name] || []).length;
  if (count < min) {
    return say(`Click ${min} to ${max} points along ${label(name)}, or S to skip it.`, true);
  }
  done.add(name);
  say(`${label(name)}: ${count} points.`);
  advance();
}

function skip() {
  if (current >= order.length) return;
  const name = order[current];
  const before = isLine(name) ? lines[name] : clicks[name];
  delete clicks[name];
  delete lines[name];
  done.delete(name);
  skipped.add(name);
  history.push({ name, skip: true, before });
  stale = true;
  advance();
}

function undo() {
  const last = history.pop();
  if (last === undefined) return say("Nothing to undo.");
  if (last.rects) {
    rects = last.rects;
    return render();
  }
  const { name, skip: wasSkip, before, cleared } = last;
  if (cleared) {
    // Picking the line cleared it, so put back its points and its state.
    if (cleared.points) lines[name] = cleared.points;
    if (cleared.done) done.add(name);
    if (cleared.skipped) skipped.add(name);
    current = order.indexOf(name);
    stale = true;
    // A line that was finished or skipped stays that way, so the page moves past it.
    return finished(name) ? advance() : render();
  }
  if (wasSkip) {
    skipped.delete(name);
    if (before === undefined) {
      // nothing was placed before the skip
    } else if (isLine(name)) lines[name] = before;
    else clicks[name] = before;
  } else if (isLine(name)) {
    lines[name].pop();
    if (!lines[name].length) delete lines[name];
  } else if (before === undefined) delete clicks[name];
  else clicks[name] = before;
  done.delete(name);
  current = order.indexOf(name);
  stale = true;
  render();
}

function advance() {
  // The next step that is neither finished nor skipped, after the current one.
  let next = order.length;
  for (let i = 1; i <= order.length; i++) {
    const name = order[(current + i) % order.length];
    if (!finished(name)) {
      next = order.indexOf(name);
      break;
    }
  }
  current = next;
  render();
}

// Picking a line clicks it again from scratch, and Backspace brings its points back. Picking
// a point keeps its click until the next one replaces it.
function choose(name) {
  current = order.indexOf(name);
  if (isLine(name)) {
    if (lines[name] || done.has(name) || skipped.has(name)) {
      const cleared = { points: lines[name], done: done.has(name), skipped: skipped.has(name) };
      history.push({ name, cleared });
      say(`Cleared ${label(name)}. Click ${lineAsk()} along it, or Backspace to put it back.`);
    } else {
      say(`Click ${lineAsk()} along ${label(name)}.`);
    }
    delete lines[name];
    done.delete(name);
    skipped.delete(name);
    stale = true;
  }
  render();
}

function lineAsk() {
  const { min, max } = session.diagram.line_points;
  return `${min} to ${max} points`;
}

// ---- overlay rectangles ----

function toggleRectMode() {
  rectMode = !rectMode;
  drawing = null;
  stage.classList.toggle("rects", rectMode);
  say(rectMode
    ? "Drag a rectangle over the watermark and over the facility logo. R goes back to the points."
    : "Back to the points.");
  render();
}

function finishRect(a, b) {
  const rect = [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
  const min = RECT_MIN_PX / screenScale();
  if (rect[2] - rect[0] < min || rect[3] - rect[1] < min) {
    render();
    return say("Drag to draw a rectangle. A click alone draws nothing.");
  }
  history.push({ rects: rects.map((r) => [...r]) });
  rects.push(rect);
  say(`${rects.length} rectangle${rects.length === 1 ? "" : "s"}. Backspace undoes.`);
  render();
}

function removeRect(index) {
  history.push({ rects: rects.map((r) => [...r]) });
  rects.splice(index, 1);
  say("Removed the rectangle. Backspace puts it back.");
  render();
}

function drawRects(ctx, px) {
  ctx.save();
  ctx.lineWidth = 1.5 * px;
  ctx.setLineDash([5 * px, 3 * px]);
  ctx.strokeStyle = "#ff40ff";
  ctx.fillStyle = "rgba(255, 64, 255, 0.18)";
  const shown = rects.map((r) => r);
  if (drawing && pointer) {
    shown.push([
      Math.min(drawing[0], pointer[0]), Math.min(drawing[1], pointer[1]),
      Math.max(drawing[0], pointer[0]), Math.max(drawing[1], pointer[1]),
    ]);
  }
  for (const [x0, y0, x1, y1] of shown) {
    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  }
  ctx.restore();
}

let listed = null; // the rectangles the list shows, so it is rebuilt only when they change

function drawRectList() {
  const shown = JSON.stringify(rects);
  if (shown === listed) return;
  listed = shown;
  const list = $("rects");
  list.replaceChildren();
  rects.forEach(([x0, y0, x1, y1], i) => {
    const item = document.createElement("li");
    item.textContent = `${Math.round(x0)}, ${Math.round(y0)} to ${Math.round(x1)}, ${Math.round(y1)} `;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Remove";
    button.addEventListener("click", () => {
      button.blur();
      removeRect(i);
    });
    item.append(button);
    list.append(item);
  });
  $("rect-count").textContent = rects.length ? `(${rects.length})` : "(none)";
}

// ---- drawing ----

function render() {
  if (!session) return;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const px = 1 / screenScale(); // one screen pixel, in video pixels
  drawRects(ctx, px);
  drawCourt(ctx, px);
  drawClicks(ctx, px, true);
  drawDiagram();
  drawTable();
  drawRectList();
  const hint = $("hint");
  if (rectMode) {
    hint.textContent = "Rectangles: drag over the watermark and the logo. R goes back to the points, Backspace undoes.";
  } else if (current >= order.length) {
    hint.textContent = "Every step is placed or skipped. F fits.";
  } else if (isLine(order[current])) {
    const name = order[current];
    const count = (lines[name] || []).length;
    hint.textContent = `Click ${lineAsk()} along ${label(name)} (${count} so far). Enter moves on, S skips, Backspace undoes.`;
  } else {
    hint.textContent = `Click ${label(order[current])}. S skips, Backspace undoes.`;
  }
}

function drawCourt(ctx, px) {
  if (!fit || !showFit) return;
  ctx.save();
  ctx.globalAlpha = stale ? 0.4 : 0.9;
  ctx.strokeStyle = "#00e5ff";
  ctx.lineWidth = 1.5 * px;
  for (const polyline of Object.values(fit.lines)) strokePolyline(ctx, polyline);
  ctx.strokeStyle = "#ff9f1a";
  strokePolyline(ctx, fit.net);
  ctx.restore();
}

function strokePolyline(ctx, points) {
  ctx.beginPath();
  let open = false;
  for (const p of points) {
    if (p === null) {
      open = false;
      continue;
    }
    if (open) ctx.lineTo(p[0], p[1]);
    else ctx.moveTo(p[0], p[1]);
    open = true;
  }
  ctx.stroke();
}

function drawClicks(ctx, px, labels) {
  ctx.save();
  ctx.lineWidth = 1.5 * px;
  ctx.font = `${12 * px}px system-ui, sans-serif`;
  for (const [name, [x, y]] of Object.entries(clicks)) {
    const arm = 6 * px;
    ctx.strokeStyle = name === order[current] ? "#ffd400" : "#ff3b30";
    ctx.beginPath();
    ctx.moveTo(x - arm, y);
    ctx.lineTo(x + arm, y);
    ctx.moveTo(x, y - arm);
    ctx.lineTo(x, y + arm);
    ctx.stroke();
    if (!labels) continue;
    const error = fit && !stale ? fit.held_back_px[name] : undefined;
    const text = error === undefined ? short(name) : `${short(name)} ${error.toFixed(1)}`;
    ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
    const w = ctx.measureText(text).width;
    ctx.fillRect(x + 8 * px, y - 14 * px, w + 6 * px, 16 * px);
    ctx.fillStyle = fit && !stale && fit.worst.includes(name) ? "#ff8a80" : "white";
    ctx.fillText(text, x + 11 * px, y - 2 * px);
  }
  for (const [name, points] of Object.entries(lines)) {
    // Line points are small rings, so the painted line stays visible between them.
    ctx.strokeStyle = name === order[current] ? "#ffd400" : "#ff3b30";
    for (const [x, y] of points) {
      ctx.beginPath();
      ctx.arc(x, y, 3 * px, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (!labels || !points.length) continue;
    const [x, y] = points[0];
    const text = short(name);
    ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
    ctx.fillRect(x + 8 * px, y - 14 * px, ctx.measureText(text).width + 6 * px, 16 * px);
    ctx.fillStyle = "white";
    ctx.fillText(text, x + 11 * px, y - 2 * px);
  }
  if (fit && showFit) {
    // Where the fit puts each point, so a skipped one can be checked too.
    ctx.fillStyle = "#00e5ff";
    ctx.globalAlpha = stale ? 0.4 : 0.9;
    for (const p of Object.values(fit.fitted)) {
      if (p === null) continue;
      ctx.beginPath();
      ctx.arc(p[0], p[1], 2.5 * px, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  ctx.restore();
}

function drawDiagram() {
  const svg = $("diagram");
  const ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  const court = document.createElementNS(ns, "rect");
  Object.entries({ x: 0, y: 0, width: 20, height: 44, class: "court" }).forEach(([k, v]) =>
    court.setAttribute(k, v),
  );
  svg.append(court);
  for (const [name, [[x1, y1], [x2, y2]]] of Object.entries(session.diagram.lines)) {
    const line = document.createElementNS(ns, "line");
    Object.entries({ x1, y1, x2, y2 }).forEach(([k, v]) => line.setAttribute(k, v));
    const state =
      name === order[current] ? "current"
        : done.has(name) ? "placed"
          : skipped.has(name) ? "skipped" : "";
    if (state) line.setAttribute("class", state);
    const title = document.createElementNS(ns, "title");
    title.textContent = label(name);
    line.append(title);
    line.addEventListener("click", () => choose(name));
    svg.append(line);
  }
  // The current line on top, so the lines it crosses don't hide its highlight.
  const highlighted = svg.querySelector("line.current");
  if (highlighted) svg.append(highlighted);
  const net = document.createElementNS(ns, "line");
  Object.entries({ x1: -1, y1: 22, x2: 21, y2: 22, class: "net" }).forEach(([k, v]) =>
    net.setAttribute(k, v),
  );
  svg.append(net);
  for (const point of session.diagram.points) {
    const circle = document.createElementNS(ns, "circle");
    // Net tops sit just above the net line, so they don't hide the floor's centre points.
    const [x, y] = point.court;
    circle.setAttribute("cx", x);
    circle.setAttribute("cy", point.net ? y - 1.6 : y);
    circle.setAttribute("r", 0.9);
    const state =
      point.name === order[current] ? "current"
        : point.name in clicks ? "placed"
          : skipped.has(point.name) ? "skipped" : "";
    if (state) circle.setAttribute("class", state);
    const title = document.createElementNS(ns, "title");
    title.textContent = label(point.name);
    circle.append(title);
    circle.addEventListener("click", () => choose(point.name));
    svg.append(circle);
  }
}

function drawTable() {
  const tbody = $("points").querySelector("tbody");
  tbody.replaceChildren();
  for (const name of order) {
    const row = document.createElement("tr");
    if (name === order[current]) row.classList.add("current");
    if (fit && !stale && fit.worst.includes(name)) row.classList.add("worst");
    const placed = isLine(name) ? lines[name] : clicks[name];
    const clicked = skipped.has(name) ? "skipped"
      : !placed ? ""
        : isLine(name) ? `${placed.length} point${placed.length === 1 ? "" : "s"}`
          : `${placed[0].toFixed(1)}, ${placed[1].toFixed(1)}`;
    const error = fit && fit.held_back_px[name] !== undefined && !stale
      ? `${fit.held_back_px[name].toFixed(2)} px` : "";
    for (const [text, cls] of [[label(name), ""], [clicked, skipped.has(name) ? "skipped" : ""], [error, ""]]) {
      const cell = document.createElement("td");
      cell.textContent = text;
      if (cls) cell.className = cls;
      row.append(cell);
    }
    row.addEventListener("click", () => choose(name));
    tbody.append(row);
  }
}

function showMessages(errors, warnings, isError) {
  const box = $("messages");
  box.replaceChildren();
  for (const text of errors) {
    const p = document.createElement("p");
    p.className = isError ? "error" : "warning";
    p.textContent = text;
    box.append(p);
  }
  for (const text of warnings) {
    const p = document.createElement("p");
    p.className = "warning";
    p.textContent = text;
    box.append(p);
  }
  if (fit && !isError) {
    const p = document.createElement("p");
    p.className = "worst";
    p.textContent = `Worst: ${fit.worst.map((n) => `${label(n)} ${fit.held_back_px[n].toFixed(2)} px`).join(", ")}`;
    box.append(p);
  }
}

function label(name) {
  return name.replaceAll("_", " ");
}

function short(name) {
  return name
    .replace("net_top_", "net ")
    .replace("kitchen_line", "k line")
    .replace("kitchen_", "k ")
    .replace("baseline_", "base ")
    .replaceAll("_", " ");
}

function say(text, error = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("error", error);
}

// ---- keys ----

document.addEventListener("keydown", (event) => {
  if (!session) return;
  if (event.target instanceof HTMLSelectElement) return;
  if ((event.metaKey || event.ctrlKey) && event.key === "s") {
    event.preventDefault();
    return save();
  }
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const key = event.key;
  if (key === "r" || key === "R") toggleRectMode();
  else if (key === "s" || key === "S") skip();
  else if (key === "Enter") finishLine();
  else if (key === "Backspace") {
    event.preventDefault();
    undo();
  } else if (key === "m" || key === "M") {
    view.single = !view.single;
    showPicture();
  } else if ((key === "," || key === ".") && view.single) {
    const step = key === "," ? -1 : 1;
    view.at = Math.min(Math.max(view.at + step, 0), session.frames.length - 1);
    showPicture();
  } else if (key === "f" || key === "F") runFit();
  else if (key === "l" || key === "L") {
    showFit = !showFit;
    render();
  } else return;
  event.preventDefault();
});

// The buttons give up focus once clicked, so Enter and Space go to the page's keys and
// never click Fit or Save again.
$("fit").addEventListener("click", () => {
  $("fit").blur();
  runFit();
});
$("save").addEventListener("click", () => {
  $("save").blur();
  save();
});
$("setup").addEventListener("change", () => {
  $("setup").blur();
  setupPicked = $("setup").value !== "";
  showSuggestion();
});
window.addEventListener("resize", render);
img.addEventListener("load", render);

start();
