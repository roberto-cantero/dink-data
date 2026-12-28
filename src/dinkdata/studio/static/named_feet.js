// Named foot mode. It steps through frames the server spread through the rally gold. On each
// frame the labeller names the 4 players p1 to p4: 1 to 4 picks a player, then a click puts them
// on the floor point midway between their feet, or H marks them hidden and O out of frame. The
// page shows the rally's gold server, crops of each player from the game's first saved frame,
// and plays 2 s either side of the frame. Points are kept in full-resolution video pixels.
// Python turns the marks into a named_foot_labels file with each frame's own timestamp and
// saves it as a new version (dinkdata.studio.named_feet).
"use strict";

const IDS = ["p1", "p2", "p3", "p4"];
const TEAM_COLOR = { p1: "rgb(0, 200, 255)", p2: "rgb(0, 200, 255)", p3: "rgb(255, 120, 200)", p4: "rgb(255, 120, 200)" };
const LOUPE_ZOOM = 4; // the loupe shows the picture 4x larger than the page does
const GRAB_PX = 8; // a press this close to a placed point, in screen pixels, can drag it
const DRAG_PX = 3; // the pointer must move this far, in screen pixels, before a press drags
const LOOK = 5; // the arrows show up to this many frames either side of the planned frame
const PLAY_S = 2; // V plays this many seconds either side of the frame
// A who's-who crop, as shares of the frame height: a standing player is about this tall above
// the foot point and this wide.
const CROP_HEIGHT = 0.3;
const CROP_WIDTH = 0.15;

const $ = (id) => document.getElementById(id);
const stage = $("stage");
const img = $("image");
const overlay = $("overlay");
const loupe = $("loupe");
const clip = $("clip");
const playhead = new VideoClock(clip);

let session = null;
let frames = []; // [{frame, t, planned, game, server, feet: [{player_id, status, x, y}]}]
let at = 0; // index into frames
let look = 0; // offset from the planned frame of the picture shown
let picked = "p1";
let dirty = false;
let press = null; // {point, grab, x, y}: a press not yet released, and the point it may drag
let drag = null; // player id of the point being dragged
let pointer = null; // last pointer position in full-resolution pixels
let lastEvent = null;
let cropsFor = null; // "game:frame" the crops show, so they are drawn once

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
  if (!ok) return say(data.detail || "Couldn't load the session.", true);
  session = data;
  playhead.first = session.first_timestamp;
  frames = session.frames;
  stage.style.aspectRatio = `${session.width} / ${session.height}`;
  overlay.width = session.width;
  overlay.height = session.height;
  clip.src = session.video_url;
  $("who").textContent =
    `${session.video_id} · ${session.labeller} · ${session.split} · rallies from ` +
    `${session.rallies_from} v${session.rally_gold_version}`;
  showR2(session.r2);
  if (!frames.length) return say("The rally gold has no rally time, so there is nothing to click.", true);
  const unfinished = frames.findIndex((f) => !finished(f));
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
  cropsFor = null;
  render();
}

function showR2(r2) {
  const el = $("r2");
  el.classList.toggle("off", !r2.on || Boolean(r2.error));
  el.textContent = !r2.on ? "R2 off" : r2.error ? "R2 failed" : "R2 on";
}

// ---- frames and marks ----

function current() {
  return frames[at];
}

function go(index) {
  stopClip();
  at = Math.min(Math.max(index, 0), frames.length - 1);
  look = 0;
  picked = nextUnmarked(current()) || "p1";
  show();
}

function show() {
  const index = current().frame + look;
  img.src = `${session.frame_url}/${index}`;
  stage.classList.toggle("looking", look !== 0);
  render();
}

function finished(f) {
  return f.feet.length === IDS.length;
}

function markOf(f, id) {
  return f.feet.find((m) => m.player_id === id) || null;
}

function nextUnmarked(f) {
  const start = IDS.indexOf(picked);
  for (let k = 1; k <= IDS.length; k += 1) {
    const id = IDS[(start + k) % IDS.length];
    if (!markOf(f, id)) return id;
  }
  return null;
}

function mark(status, x = null, y = null) {
  const f = current();
  f.feet = f.feet.filter((m) => m.player_id !== picked);
  f.feet.push({ player_id: picked, status, x, y });
  dirty = true;
  const marked = picked;
  picked = nextUnmarked(f) || picked;
  say(finished(f) ? "Frame finished. Enter goes to the next one." : `${marked} marked. ${f.feet.length} of 4.`);
  render();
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
  current().feet.forEach((m) => {
    if (m.status !== "visible") return;
    const d = Math.hypot(m.x - point[0], m.y - point[1]);
    if (d <= bestDistance) {
      best = m.player_id;
      bestDistance = d;
    }
  });
  return best;
}

stage.addEventListener("pointerdown", (event) => {
  if (!session || event.button !== 0 || !clip.hidden) return;
  if (look !== 0) return say("Go back to the planned frame with the arrows to click.", true);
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
    const m = markOf(current(), drag);
    [m.x, m.y] = pointer;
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
  if (released.grab !== null) {
    picked = released.grab; // a press on a point that didn't move picks its player
    return render();
  }
  mark("visible", released.point[0], released.point[1]);
});

stage.addEventListener("pointerleave", () => {
  if (!press) {
    pointer = null;
    loupe.hidden = true;
  }
});

img.addEventListener("load", render);

// ---- play around the frame ----

function playClip() {
  const f = current();
  if (!clip.hidden) return stopClip();
  clip.hidden = false;
  playhead.t = f.t - PLAY_S;
  clip.play().catch(() => say("The browser couldn't play the video.", true));
  say(`Playing ${PLAY_S} s either side. V or Escape stops.`);
}

function stopClip() {
  if (clip.hidden) return;
  clip.pause();
  clip.hidden = true;
}

clip.addEventListener("timeupdate", () => {
  if (!clip.hidden && playhead.t >= current().t + PLAY_S) stopClip();
});

// ---- render ----

function render() {
  if (!session || !frames.length) return;
  const f = current();
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (look === 0) drawFeet(ctx, 1 / screenScale());
  $("hint").textContent = look !== 0 ? `Looking ${look > 0 ? "+" : ""}${look}. No clicks here.` : "";
  const others = f.feet
    .filter((m) => m.status !== "visible")
    .map((m) => `${m.player_id} ${m.status.replace(/_/g, " ")}`);
  $("view").textContent =
    `Frame ${f.frame}${look ? ` ${look > 0 ? "+" : ""}${look}` : ""} · t ${f.t.toFixed(3)} s · ` +
    `${at + 1} of ${frames.length} · ${f.feet.length} of 4 marked` +
    (others.length ? ` (${others.join(", ")})` : "");
  $("server").textContent = f.server
    ? `Gold server of this rally: ${f.server}`
    : "This frame is outside every gold rally.";
  $("players").replaceChildren(
    ...IDS.map((id) => {
      const li = document.createElement("li");
      const m = markOf(f, id);
      li.textContent = m && m.status !== "visible" ? `${id} ${m.status === "hidden" ? "H" : "O"}` : id;
      li.classList.add(id === "p1" || id === "p2" ? "team-a" : "team-b");
      li.classList.toggle("marked", Boolean(m));
      li.classList.toggle("picked", id === picked);
      li.addEventListener("click", () => {
        picked = id;
        render();
      });
      return li;
    }),
  );
  const done = frames.filter(finished).length;
  $("progress").textContent = `${done} of ${frames.length} frames finished${dirty ? " · unsaved" : ""}`;
  $("frames").replaceChildren(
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
  drawCrops();
  if (lastEvent) drawLoupe(lastEvent);
}

function drawFeet(ctx, unit) {
  current().feet.forEach((m) => {
    if (m.status !== "visible") return;
    ctx.strokeStyle = "black";
    ctx.lineWidth = 4 * unit;
    cross(ctx, m.x, m.y, 9 * unit);
    ctx.strokeStyle = m.player_id === drag ? "rgb(255, 210, 0)" : TEAM_COLOR[m.player_id];
    ctx.lineWidth = (m.player_id === picked ? 3 : 2) * unit;
    cross(ctx, m.x, m.y, 9 * unit);
    ctx.font = `${14 * unit}px ui-monospace, monospace`;
    ctx.fillStyle = "white";
    ctx.strokeStyle = "black";
    ctx.lineWidth = 3 * unit;
    ctx.strokeText(m.player_id, m.x + 8 * unit, m.y - 8 * unit);
    ctx.fillText(m.player_id, m.x + 8 * unit, m.y - 8 * unit);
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

// The who's-who strip: each player cut from the first frame of this game, other than the one
// on screen, where that player has a visible click.
function drawCrops() {
  const f = current();
  const sources = {};
  for (const id of IDS) {
    const fr = frames.find(
      (o) => o !== f && o.game !== null && o.game === f.game && markOf(o, id)?.status === "visible",
    );
    if (fr) sources[id] = { frame: fr.frame, mark: markOf(fr, id) };
  }
  const key = `${f.game}:${JSON.stringify(sources)}`;
  if (key === cropsFor) return;
  cropsFor = key;
  const crops = $("crops");
  crops.replaceChildren();
  const used = [...new Set(Object.values(sources).map((s) => s.frame))];
  if (!used.length) {
    $("whos-note").textContent = "Crops of each player appear once a frame of this game is marked.";
    return;
  }
  $("whos-note").textContent = `Who's who, from ${used.length === 1 ? "frame" : "frames"} ${used.join(", ")}:`;
  const h = CROP_HEIGHT * session.height;
  const w = CROP_WIDTH * session.height;
  for (const id of IDS) {
    const figure = document.createElement("figure");
    const canvas = document.createElement("canvas");
    canvas.width = 72;
    canvas.height = 144;
    const caption = document.createElement("figcaption");
    caption.textContent = id;
    caption.style.color = TEAM_COLOR[id];
    figure.append(canvas, caption);
    crops.append(figure);
    const source = sources[id];
    if (!source) continue;
    const picture = new Image();
    picture.addEventListener("load", () => {
      if (cropsFor !== key) return;
      const toImage = picture.naturalWidth / session.width;
      const sx = (source.mark.x - w / 2) * toImage;
      const sy = (source.mark.y - h * 0.9) * toImage;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(picture, sx, sy, w * toImage, h * toImage, 0, 0, canvas.width, canvas.height);
    });
    picture.src = `${session.frame_url}/${source.frame}`;
  }
}

function drawLoupe(event) {
  if (!pointer || !img.complete || !img.naturalWidth || !clip.hidden) {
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
  if (["1", "2", "3", "4"].includes(key)) {
    picked = IDS[Number(key) - 1];
    render();
  } else if (key === "h" || key === "H" || key === "o" || key === "O") {
    if (look !== 0) return say("Go back to the planned frame with the arrows to mark.", true);
    mark(key.toLowerCase() === "h" ? "hidden" : "out_of_frame");
  } else if (key === "Backspace") {
    event.preventDefault();
    if (!markOf(f, picked)) return say(`${picked} has no mark on this frame.`);
    f.feet = f.feet.filter((m) => m.player_id !== picked);
    dirty = true;
    say(`${picked} cleared. ${f.feet.length} of 4 marked.`);
    render();
  } else if (key === "v" || key === "V") {
    playClip();
  } else if (key === "Escape") {
    stopClip();
  } else if (key === "Enter" || key === "n" || key === "N") {
    if (!finished(f)) return say("Mark all 4 players first: pick with 1 to 4, then click, H or O.", true);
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
$("play").addEventListener("click", playClip);

window.addEventListener("beforeunload", (event) => {
  if (dirty) event.preventDefault();
});

start();
