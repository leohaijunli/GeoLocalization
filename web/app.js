"use strict";

const $ = id => document.getElementById(id);
const state = { run: null, replay: null, marker: null, result: null, busy: false };
const form = $("import-form");
const type = $("point-type");
const check = $("confirmed");
const frameView = $("frame-view");
const NS = "http://www.w3.org/2000/svg";
const values = { candidate: "可人工核对", no_match: "未能定位", ambiguous: "无法区分候选", unsupported_terrain: "地形超出二维模型范围",
  uncorroborated: "单帧证据不足", decode_error: "抽样帧缺失" };
const timelineLabels = { candidate: "相邻一致", no_match: "无匹配", ambiguous: "候选不明",
  unsupported_terrain: "地形不适用", uncorroborated: "只有单帧", decode_error: "缺帧" };

function notice(title, detail, tone = "neutral") {
  $("notice-title").textContent = title;
  $("notice-detail").textContent = detail;
  $("notice").dataset.tone = tone;
}

async function post(path, body) {
  const isJson = body !== undefined && !(body instanceof FormData);
  const r = await fetch(`/api/v1/${path}`, {
    method: "POST",
    ...(isJson ? { body: JSON.stringify(body), headers: { "Content-Type": "application/json" } } : { body }),
  });
  const payload = await r.json().catch(() => null);
  if (!r.ok || !payload) throw new Error(payload?.error ?? "本机服务未返回有效结果，请重试或重新启动。");
  return payload;
}

function canPick() {
  return !state.busy && state.run?.status === "candidate" && !!state.run.run_id;
}

function controls() {
  const enabled = canPick();
  $("load-demo").disabled = state.busy;
  $("load-sync-demo").disabled = state.busy;
  $("demo-marker").disabled = !enabled;
  $("run-match").disabled = state.busy;
  for (const input of form.querySelectorAll("input")) input.disabled = state.busy;
  for (const tab of $("replay-strip").children) tab.disabled = state.busy;
  const hasDem = $("dem-file").files.length > 0;
  $("datum-field").hidden = !hasDem;
  $("vertical-datum").disabled = !hasDem || state.busy;
  $("vertical-datum").required = hasDem;
  type.disabled = !enabled;
  check.disabled = !(enabled && type.value && state.marker);
  $("calc-point").disabled = !(enabled && type.value && state.marker && check.checked);
  for (const id of ["copy", "save"]) $(id).disabled = !state.result || state.busy;
  frameView.tabIndex = enabled ? 0 : -1;
  frameView.classList.toggle("selectable", enabled);
}

function showImage(prefix, view) {
  $(`${prefix}-empty`).hidden = !!view;
  $(`${prefix}-view`).hidden = !view;
  const img = $(`${prefix}-image`);
  if (!view) {
    img.removeAttribute("src");
    return;
  }
  img.src = view.src;
  $(`${prefix}-view`).style.setProperty("--aspect", view.width / view.height);
  $(`${prefix}-overlay`).setAttribute("viewBox", `-0.5 -0.5 ${view.width} ${view.height}`);
}

function element(name, attributes) {
  const node = document.createElementNS(NS, name);
  for (const [key, v] of Object.entries(attributes)) node.setAttribute(key, v);
  return node;
}

function draw(svg, view, shapes, points, marker, css) {
  svg.replaceChildren();
  if (!view || !shapes.length) return;
  for (const shape of shapes) {
    svg.append(element("polygon", { class: css, points: shape.map(p => p.join(",")).join(" "), "vector-effect": "non-scaling-stroke" }));
  }
  const radius = Math.max(view.width, view.height) * .003;
  for (const [x, y] of points) svg.append(element("circle", { class: "feature", cx: x, cy: y, r: radius }));
  if (marker) {
    const [x, y] = marker, r = 3.2 * radius;
    const path = `M${x - 1.5 * r} ${y}h${.73 * r}m${1.54 * r} 0h${.73 * r} M${x} ${y - 1.5 * r}v${.73 * r}m0 ${1.54 * r}v${.73 * r}`;
    svg.append(element("circle", { class: "anchor-ring", cx: x, cy: y, r, "vector-effect": "non-scaling-stroke" }),
      element("path", { class: "anchor-cross", d: path, "vector-effect": "non-scaling-stroke" }));
  }
}

function overlays() {
  const { run, marker, result } = state;
  const o = run?.overlays;
  const frames = o?.frame_regions ?? (o?.frame_hull ? [o.frame_hull] : []);
  const maps = o?.map_regions ?? (o?.map_footprint ? [o.map_footprint] : []);
  const tentative = run?.replay && run.status !== "candidate";
  draw($("frame-overlay"), run?.frame, frames, o?.frame_points, marker, tentative ? "tentative" : "supported");
  draw($("ortho-overlay"), run?.ortho, maps, o?.map_points, result?.map_xy, tentative ? "tentative" : "coverage");
}

function showResult() {
  const p = state.result;
  $("result").hidden = !p;
  if (p) {
    $("result-label").textContent = p.demo ? "演示坐标 · 不是实际求救坐标" : "位置估计 · 未经野外验证";
    $("latitude").textContent = p.latitude.toFixed(6);
    $("longitude").textContent = p.longitude.toFixed(6);
    $("elevation").textContent = p.ground_elevation_m === null ? "无可用高程" : `${p.ground_elevation_m.toFixed(1)} m · ${p.vertical_datum}`;
  }
}

function paintRun(run) {
  state.run = run;
  state.marker = null;
  state.result = null;
  check.checked = false;
  type.value = "";
  showImage("frame", run?.frame);
  showImage("ortho", run?.ortho);
  $("case-label").textContent = !run ? "未载入" : run.replay ? (run.demo ? "BC 模拟回放 · 非实飞" : "本地录像 · 抽样帧") : (run.demo ? "真实底图 · 模拟照片" : "本地导入");
  $("frame-title").textContent = run?.replay ? `抽样帧 · ${run.time_s.toFixed(2)} s` : "航拍照片";
  $("frame-empty").textContent = run?.replay ? "此抽样帧无法解码" : "导入无人机 JPG、PNG 或 MP4";
  $("mark-tip").textContent = run?.replay ? "时间轴切换抽样帧；绿色框仅表示相邻帧共同支撑区。" : "匹配后在此点击自己脚下的可见地面。键盘：方向键移点，Shift 加快。";
  $("map-credit").textContent = run ? `${run.reference_name} · 处理后间距 ${run.raster_spacing_m} m/px` : "底图需覆盖出发前计划的徒步区域。";
  $("point-info").textContent = run?.status === "candidate" ? "请点在绿色支撑区内，选择标记类型，再核对确认。"
    : run?.replay ? "这帧不开放选点；不承接上一帧的坐标。" : "还未选点。系统不会把照片中心或无人机位置当作你的位置。";
  $("legend").hidden = !run?.overlays;
  $("outline-key").textContent = run?.replay ? (run.status === "candidate" ? "相邻帧共同支撑区" : "仅单帧证据 · 不能选点") : "照片覆盖 / 匹配支撑区";
  $("demo-marker").hidden = !run?.demo_marker || run.status !== "candidate";
  const q = run?.quality;
  $("metrics").hidden = !q;
  $("quality-note").hidden = !q;
  if (q) {
    $("metric-inliers").textContent = q.inliers;
    $("metric-coverage").textContent = `${Math.round(100 * q.frame_hull_coverage)}%`;
    $("metric-residual").textContent = q.ortho_fit_rmse_px.toFixed(2);
    $("metric-relief").textContent = q.dem_relief_p95_minus_p05_m?.toFixed(1) ?? "—";
    $("quality-note").textContent = "对齐残差不是实际地面定位精度；绝对误差尚未做野外评估。" +
      (q.dem_relief_p95_minus_p05_m === null ? " 无充分 DEM 覆盖，软件未筛查地形起伏。" : " DEM 起伏为照片覆盖区内样点的 P95–P05。");
  }
  overlays();
  showResult();
  controls();
}

function showStatus(run) {
  const label = run.replay && run.status === "candidate" ? "相邻帧一致 · 可核对" : values[run.status];
  notice(label, run.message, run.status === "candidate" ? "ok" : "warn");
}

function clearReplay() {
  state.replay = null;
  $("replay-panel").hidden = true;
  $("replay-strip").replaceChildren();
}

function gotoSample(index) {
  const { samples, ...context } = state.replay;
  const sample = samples[index];
  paintRun({ ...context, ...sample, replay: true });
  for (const [i, button] of Array.from($("replay-strip").children).entries()) button.setAttribute("aria-pressed", i === index);
  const support = sample.neighbors.map(link => `第 ${link.index + 1} 帧（${link.inliers} 个共同点）`).join("、");
  $("replay-info").textContent = `第 ${index + 1}/${samples.length} 个抽样帧 · 约 ${sample.time_s.toFixed(2)} s · ${support ? `获 ${support} 支持` : "无相邻帧支持"}。时间相对片段开头。`;
  showStatus(state.run);
}

function paintReplay(replay) {
  state.replay = replay;
  $("replay-count").textContent = `${replay.confirmed_samples}/${replay.samples.length} 帧可核对`;
  $("replay-source").textContent = `${replay.clip_name} · ${replay.duration_s.toFixed(1)} s · 只分析下列采样时刻`;
  for (const [i, sample] of replay.samples.entries()) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample";
    button.dataset.status = sample.status;
    const time = document.createElement("time"), label = document.createElement("span");
    time.textContent = `${sample.time_s.toFixed(1)} s`;
    label.textContent = timelineLabels[sample.status];
    button.append(time, label);
    button.addEventListener("click", () => { if (!state.busy) gotoSample(i); });
    $("replay-strip").append(button);
  }
  $("replay-panel").hidden = false;
  gotoSample(0);
}

async function register(path, body) {
  if (state.busy) return;
  state.busy = true;
  clearReplay();
  paintRun(null);
  const replay = path === "sync" || path === "sync-demo";
  notice("正在本机匹配", replay ? "正在解码抽样帧、匹配并核对相邻帧，不会上传录像。" : "提取图像特征并检查几何一致性，不会上传照片。", "busy");
  try {
    const data = await post(path, body);
    if (replay) {
      paintReplay(data);
      $("import-panel").open = false;
    } else {
      paintRun(data);
      $("import-panel").open = data.status !== "candidate" && path !== "demo";
      showStatus(data);
    }
  } catch (err) {
    $("import-panel").open = true;
    notice("无法匹配", err.message, "warn");
  } finally {
    state.busy = false;
    controls();
  }
}

function changedSelection() {
  state.result = null;
  check.checked = false;
  showResult();
  overlays();
  controls();
  if (state.run?.status === "candidate") showStatus(state.run);
}

function pick(x, y) {
  const view = state.run.frame;
  const clamp = (v, max) => Math.round(100 * Math.max(0, Math.min(max - 1, v))) / 100;
  state.marker = [clamp(x, view.width), clamp(y, view.height)];
  $("point-info").textContent = `已标记照片像素 (${state.marker.map(v => Math.round(v)).join(", ")})。请核对这个点确实代表你所在的地面。`;
  changedSelection();
}

$("load-demo").addEventListener("click", () => register("demo"));
$("load-sync-demo").addEventListener("click", () => register("sync-demo"));
form.addEventListener("submit", e => {
  e.preventDefault();
  const body = new FormData(form), file = body.get("frame");
  if (/\.mp4$/i.test(file?.name ?? "")) {
    body.delete("frame");
    body.append("clip", file);
    register("sync", body);
  } else {
    register("match", body);
  }
});
form.addEventListener("change", () => {
  if (state.run && !state.run.demo) {
    clearReplay();
    paintRun(null);
    notice("资料已更换", "请重新匹配，以免使用上一次的结果。");
  }
  controls();
});

frameView.addEventListener("click", e => {
  if (!canPick()) return;
  const box = frameView.getBoundingClientRect(), { width, height } = state.run.frame;
  pick((e.clientX - box.left) * width / box.width - .5, (e.clientY - box.top) * height / box.height - .5);
});
frameView.addEventListener("keydown", e => {
  const arrows = { ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0] };
  if (!canPick() || !(e.key in arrows)) return;
  e.preventDefault();
  const { width, height } = state.run.frame;
  const [x, y] = state.marker ?? [(width - 1) / 2, (height - 1) / 2];
  const [dx, dy] = arrows[e.key], step = e.shiftKey ? 10 : 1;
  pick(x + dx * step, y + dy * step);
});
$("demo-marker").addEventListener("click", () => {
  if (!canPick() || !state.run.demo_marker) return;
  type.value = "self";
  pick(...state.run.demo_marker);
});
type.addEventListener("change", changedSelection);
check.addEventListener("change", () => {
  if (!check.checked) {
    state.result = null;
    showResult();
    overlays();
  }
  controls();
});

$("calc-point").addEventListener("click", async () => {
  if (!canPick() || !type.value || !state.marker || !check.checked) return;
  state.busy = true;
  state.result = null;
  controls();
  showResult();
  overlays();
  try {
    state.result = await post("point", {
      run_id: state.run.run_id, xy: state.marker, point_type: type.value, visually_checked: check.checked,
    });
    showResult();
    overlays();
    notice(state.result.demo ? "演示计算完成" : "已估算地面位置", "仅为图像与底图推算，实际误差未知；未发送求救。", "ok");
  } catch (err) {
    notice("不输出坐标", err.message, "warn");
  } finally {
    state.busy = false;
    controls();
  }
});

function resultText(p) {
  const prefix = p.demo ? "TrailFix 演示（不是实际求救坐标）" : "TrailFix 视觉位置估计（未经野外验证）";
  const point = p.point_type === "self" ? "本人脚下的可见地面" : "起飞标记（报告人仍在同一点）";
  const elev = p.ground_elevation_m === null ? "无可用高程" : `${p.ground_elevation_m.toFixed(1)} m（${p.vertical_datum}）`;
  const sample = p.sample_time_s === undefined ? "" : `\n依据：录像约 ${p.sample_time_s.toFixed(2)} s 的抽样帧`;
  return `${prefix}\n${point}\nWGS84 十进制度：纬度 ${p.latitude.toFixed(6)}，经度 ${p.longitude.toFixed(6)}\n地面高程：${elev}${sample}\n计算时间：${p.calculated_at_utc}\n估算误差未知。`;
}

$("copy").addEventListener("click", async () => {
  if (!state.result) return;
  try {
    await navigator.clipboard.writeText(resultText(state.result));
    notice("已复制", "坐标在本机剪贴板；未发送。", "ok");
  } catch {
    notice("没有剪贴板权限", "请使用「保存 JSON」保留该估计。", "warn");
  }
});

$("save").addEventListener("click", () => {
  if (!state.result) return;
  const payload = { ...state.result, human_readable: resultText(state.result) };
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2) + "\n"], { type: "application/json" }));
  link.download = state.result.demo ? "trailfix-demo-not-for-sos.json" : "trailfix-position-estimate.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

controls();
