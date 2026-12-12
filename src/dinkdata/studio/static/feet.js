// Foot mode. It steps through the serve frames the server planned from the rally gold. On
// each frame the labeller marks the 4 players, in any order: a click on the floor point midway
// between a player's feet, or H for hidden and O for out of frame. Points are kept in
// full-resolution video pixels. Python turns the marks into a foot_labels file with each
// frame's own timestamp and saves it as a new version (dinkdata.studio.feet).
"use strict";

const PLAYERS = 4;
const LOUPE_ZOOM = 4; // the loupe shows the picture 4x larger than the page does
const GRAB_PX = 8; // a press this close to a placed point, in screen pixels, can drag it
const DRAG_PX = 3; // the pointer must move this far, in screen pixels, before a press drags
const LOOK = 5; // the arrows show up to this many frames either side of the serve frame

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const img = $("image");
const overlay = $("overlay");
const loupe = $("loupe");

let session = null;
let frames = []; // [{frame, t, planned, feet: [{status, x, y}]}], the plan, then saved frames outside it
let at = 0; // index into frames
let look = 0; // offset from the serve frame of the picture shown
let dirty = false;
let press = null; // {point, grab, x, y}: a press not yet released, and the point it may drag
let drag = null; // index into the frame's feet of the point being dragged
let pointer = null; // last pointer position in full-resolution pixels
let lastEvent = null;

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
  frames = session.frames;
  stage.style.aspectRatio = `${session.width} / ${session.height}`;
  overlay.width = session.width;
  overlay.height = session.height;
  $("who").textContent =
    `${session.video_id} · ${session.labeller} · ${session.split} · rallies from ` +
    `${session.rallies_from} v${session.rally_gold_version}`;
  showR2(session.r2);
  if (!frames.length) return say("The rally gold has no serves, so there is nothing to click.", true);
  const unfinished = frames.findIndex((f) => f.feet.length < PLAYERS);
  go(unfinished < 0 ? 0 : unfinished);
  if (session.r2.on && !session.rally_gold_refreshed) {
    say(`Couldn't refresh rally gold from R2, so this uses this Mac's v${session.rally_gold_version}.`, true);
  } else {
    say(`Version ${session.version} loaded.`);
  }
}

async function save() {
  const marked = frames.filter((f) => f.feet.length).map((f) => ({ frame: f.frame, feet: f.feet }));
  if (!marked.length) return say("Nothing is marked yet.", true);
  say("Saving…");
  const { ok, data } = await api("/api/save", { frames: marked });
  if (!ok) return say((data.errors || ["The save failed."]).join(" "), true);
  dirty = false;
  const upload = !data.r2_on
    ? "R2 is off, so it stays on this machine."
    : data.uploaded
      ? "Uploaded to R2."
      : `Not uploaded: ${data.r2_error}`;
  say(`Saved version ${data.version}: ${data.finished} of ${frames.length} frames finished. ${upload}`);
  showR2({ on: data.r2_on, pending: data.uploaded ? 0 : null, error: data.r2_error });
  render();
}

function showR2(r2) {
  const el = $("r2");
  el.classList.toggle("off", !r2.on || Boolean(r2.error));
  el.textContent = !r2.on ? "R2 off" : r2.error ? "R2 failed" : "R2 on";
}

// ---- frames ----

function current() {
  return frames[at];
}

function go(index) {
  at = Math.min(Math.max(index, 0), frames.length - 1);
  look = 0;
  show();
}

function show() {
  const index = current().frame + look;
  img.src = `${session.frame_url}/${index}`;
  stage.classList.toggle("looking", look !== 0);
  render();
}

function finished(f) {
  return f.feet.length === PLAYERS;
}

// ---- pointer ----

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

function clamp(point) {
  return [
    Math.min(Math.max(point[0], 0), session.width),
    Math.min(Math.max(point[1], 0), session.height),
  ];
}

function grabbed(point) {
  const reach = GRAB_PX / screenScale();
  let best = null;
  let bestDistance = reach;
  current().feet.forEach((f, i) => {
    if (f.status !== "visible") return;
    const d = Math.hypot(f.x - point[0], f.y - point[1]);
    if (d <= bestDistance) {
      best = i;
      bestDistance = d;
    }
  });
  return best;
}

stage.addEventListener("pointerdown", (event) => {
  if (!session || event.button !== 0) return;
  if (look !== 0) return say("Go back to the serve frame with the arrows to click.", true);
  const point = clamp(toVideo(event));
  press = { point, grab: grabbed(point), x: event.clientX, y: event.clientY };
  stage.setPointerCapture(event.pointerId);
});

stage.addEventListener("pointermove", (event) => {
  if (!session) return;
  lastEvent = event;
  const rect = stage.getBoundingClientRect();
  const inside =
    event.clientX >= rect.left && event.clientX <= rect.right &&
    event.clientY >= rect.top && event.clientY <= rect.bottom;
  pointer = inside || press ? clamp(toVideo(event)) : null;
  if (press && press.grab !== null && drag === null) {
    if (Math.hypot(event.clientX - press.x, event.clientY - press.y) >= DRAG_PX) {
      drag = press.grab;
      stage.classList.add("dragging");
    }
  }
  if (drag !== null && pointer) {
    const foot = current().feet[drag];
    [foot.x, foot.y] = pointer;
    dirty = true;
  }
  render();
});

stage.addEventListener("pointerup", () => {
  if (!press) return;
  const released = press;
  press = null;
  if (drag !== null) {
    drag = null;
    stage.classList.remove("dragging");
    return render();
  }
  if (released.grab !== null) return; // a press on a point that didn't move leaves it be
  mark({ status: "visible", x: released.point[0], y: released.point[1] });
});

stage.addEventListener("pointerleave", () => {
  if (!press) {
    pointer = null;
    loupe.hidden = true;
  }
});

img.addEventListener("load", render);

function mark(foot) {
  const f = current();
  if (finished(f)) return say("All 4 players are marked. Backspace undoes the last mark.", true);
  f.feet.push(foot);
  dirty = true;
  say(finished(f) ? "Frame finished. Enter goes to the next one." : `${f.feet.length} of 4 marked.`);
  render();
}

// ---- render ----

function render() {
  if (!session || !frames.length) return;
  const f = current();
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (look === 0) drawFeet(ctx, 1 / screenScale());
  const others = f.feet.filter((x) => x.status !== "visible").map((x) => x.status.replace(/_/g, " "));
  $("hint").textContent = look !== 0 ? `Looking ${look > 0 ? "+" : ""}${look}. No clicks here.` : "";
  $("view").textContent =
    `Frame ${f.frame}${look ? ` ${look > 0 ? "+" : ""}${look}` : ""} · t ${f.t.toFixed(3)} s · ` +
    `${at + 1} of ${frames.length} · ${f.feet.length} of 4 marked` +
    (others.length ? ` (${others.join(", ")})` : "");
  const done = frames.filter(finished).length;
  $("progress").textContent = `${done} of ${frames.length} frames finished${dirty ? " · unsaved" : ""}`;
  const list = $("frames");
  list.replaceChildren(
    ...frames.map((fr, i) => {
      const li = document.createElement("li");
      li.textContent = `${fr.frame} ${fr.feet.length}/4`;
      li.classList.toggle("done", finished(fr));
      li.classList.toggle("part", fr.feet.length > 0 && !finished(fr));
      li.classList.toggle("current", i === at);
      li.classList.toggle("extra", !fr.planned);
      li.addEventListener("click", () => go(i));
      return li;
    }),
  );
  if (lastEvent) drawLoupe(lastEvent);
}

function drawFeet(ctx, unit) {
  current().feet.forEach((f, i) => {
    if (f.status !== "visible") return;
    ctx.strokeStyle = "black";
    ctx.lineWidth = 4 * unit;
    cross(ctx, f.x, f.y, 9 * unit);
    ctx.strokeStyle = i === drag ? "rgb(255, 210, 0)" : "rgb(0, 255, 120)";
    ctx.lineWidth = 2 * unit;
    cross(ctx, f.x, f.y, 9 * unit);
    ctx.font = `${14 * unit}px ui-monospace, monospace`;
    ctx.fillStyle = "white";
    ctx.strokeStyle = "black";
    ctx.lineWidth = 3 * unit;
    ctx.strokeText(String(i + 1), f.x + 8 * unit, f.y - 8 * unit);
    ctx.fillText(String(i + 1), f.x + 8 * unit, f.y - 8 * unit);
  });
}

function cross(ctx, x, y, r) {
  ctx.beginPath();
  ctx.moveTo(x - r, y);
  ctx.lineTo(x + r, y);
  ctx.moveTo(x, y - r);
  ctx.lineTo(x, y + r);
  ctx.stroke();
}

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
  if (look === 0) {
    ctx.save();
    ctx.translate(-sx * k, -sy * k);
    ctx.scale(k, k);
    drawFeet(ctx, 1 / k);
    ctx.restore();
  }
  ctx.strokeStyle = "rgba(255, 64, 64, 0.9)";
  ctx.lineWidth = 1;
  cross(ctx, size / 2, size / 2, 10);
}

function say(text, error = false) {
  const el = $("status");
  el.textContent = text;
  el.classList.toggle("error", error);
}

// ---- keys ----

document.addEventListener("keydown", (event) => {
  if (!session || !frames.length) return;
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
    event.preventDefault();
    return save();
  }
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  const key = event.key;
  const f = current();
  if (key === "h" || key === "H") {
    if (look !== 0) return say("Go back to the serve frame with the arrows to mark.", true);
    mark({ status: "hidden", x: null, y: null });
  } else if (key === "o" || key === "O") {
    if (look !== 0) return say("Go back to the serve frame with the arrows to mark.", true);
    mark({ status: "out_of_frame", x: null, y: null });
  } else if (key === "Backspace") {
    event.preventDefault();
    if (!f.feet.length) return say("Nothing to undo on this frame.");
    f.feet.pop();
    dirty = true;
    say(`Undone. ${f.feet.length} of 4 marked.`);
    render();
  } else if (key === "Enter" || key === "n" || key === "N") {
    if (!finished(f)) return say("Mark all 4 players first: click, H or O.", true);
    if (at === frames.length - 1) return say("That was the last frame. S saves.");
    go(at + 1);
  } else if (key === "p" || key === "P") {
    go(at - 1);
  } else if (key === "j" || key === "J") {
    const next = frames.findIndex((fr, i) => i > at && !finished(fr));
    const wrap = frames.findIndex((fr) => !finished(fr));
    if (next < 0 && wrap < 0) return say("Every frame is finished. S saves.");
    go(next >= 0 ? next : wrap);
  } else if (key === "ArrowLeft" || key === "ArrowRight") {
    event.preventDefault();
    const step = key === "ArrowLeft" ? -1 : 1;
    const to = Math.min(Math.max(look + step, -LOOK), LOOK);
    if (f.frame + to < 0 || f.frame + to >= session.frame_count) return;
    look = to;
    show();
  } else if (key === "s" || key === "S") {
    save();
  }
});

$("save").addEventListener("click", save);

window.addEventListener("beforeunload", (event) => {
  if (dirty) event.preventDefault();
});

start();
