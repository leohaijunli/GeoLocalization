'use strict';

const byId = id => document.getElementById(`guide-${id}`);
const video = byId('video');
const map = byId('map');
const track = byId('samples');
const scene = byId('clip');
const fullRows = byId('full-rows');
const frameMatches = byId('frame-matches');
const matchLinks = byId('match-links');
const historyLayer = byId('history');
const aircraft = byId('aircraft');
const motionArrow = byId('motion-arrow');
const showMatches = byId('show-matches');
const showMatchLinks = byId('show-match-links');
const showHistory = byId('show-history');
const checkMatches = byId('check-matches');
const matchStatus = byId('match-status');
const languagePicker = byId('language');
const overlayPanel = byId('overlay-panel');
const overlayVideo = byId('overlay-video');
const overlayToggle = byId('overlay-toggle');
const labels = [...document.querySelectorAll('[data-en], [data-en-label]')].map(element => ({
  element, text: element.textContent, ariaLabel: element.getAttribute('aria-label'),
}));
let language = 'zh';
const tx = (zh, en) => language === 'en' ? en : zh;
const preciseFrame = typeof video.requestVideoFrameCallback === 'function';
const matchColors = ['#65ebfa', '#ffe58d', '#ffc3ec', '#bbf38c', '#ffb298', '#adc7ff', '#dfbaff', '#eaf99a'];
const empty = '—';
const layerNames = ['reference', 'visual', 'fused'];
const layerControls = Object.fromEntries(layerNames.map(name => [name, byId(`show-${name}`)]));
const fusionSchema = 'trailfix-guide-aligned-fusion-v1';
const state = {replay: null, loadSerial: 0, importSerial: 0, ready: false, active: -1, fused: new Map(),
               frameRequest: null, presentedTime: null, decodedTime: null, matchFrame: null, aircraftFrame: null,
               historyFrame: null, noticeText: ['', ''], fusionText: ['', ''], overlayFailed: false};
const rejectionText = {
  blank_or_blocked: ['画面无有效纹理', 'No usable texture'], insufficient_correspondences: ['对应点不足', 'Not enough matches'],
  geometry_not_supported: ['三维几何核验失败', '3D geometry check failed'], quality_gate: ['未通过质量门槛', 'Did not meet quality threshold'],
  decode_or_calibration_size: ['无法解码或尺寸不符', 'Frame could not be decoded or has unexpected dimensions'],
  backend_error: ['匹配程序未返回观测', 'Matcher returned no observation'],
};

function number(value, digits, unit = '') {
  if (!Number.isFinite(value)) return empty;
  const dec = value.toFixed(digits);
  return (Number(dec) === 0 ? (0).toFixed(digits) : dec) + unit;
}

function svg(parent, tag, attrs = {}, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function setLayers() {
  if (!state.plot) return;
  for (const name of layerNames) state.plot.layers[name].setAttribute('visibility', layerControls[name].checked ? 'visible' : 'hidden');
}

function buildPlot(data, mapUrl) {
  map.querySelector('.guide-plot')?.remove();
  const content = svg(map, 'g', {class: 'guide-plot', 'aria-hidden': 'true'});
  const points = data.samples.flatMap(sample => [sample.reference_local_m, sample.visual_local_m,
                                                 ...(sample.match_pairs ?? []).map(pair => pair.map_en_m)].filter(Boolean));
  const bounds = [0, 1].map(axis => {
    const values = points.map(point => point[axis]);
    return [Math.min(...values), Math.max(...values)];
  });
  const [east, north] = bounds.map(([min, max]) => (min + max) / 2);
  const scale = Math.min(640 / (bounds[0][1] - bounds[0][0] + 13), 480 / (bounds[1][1] - bounds[1][0] + 13));
  const project = ([e, n]) => [320 + (e - east) * scale, 240 - (n - north) * scale];
  const [width, height] = data.extent_m;
  const [left, top] = project([-width / 2, height / 2]);
  svg(content, 'image', {href: mapUrl, x: left, y: top, width: width * scale, height: height * scale});
  svg(content, 'rect', {width: 640, height: 480, class: 'guide-map-shade'});
  const grid = svg(content, 'g', {class: 'guide-map-grid'});
  for (let e = -40; e <= 40; e += 5) {
    const [x] = project([e, 0]);
    if (x >= 0 && x <= 640) svg(grid, 'path', {d: `M${x} 0V480`});
  }
  for (let n = -40; n <= 40; n += 5) {
    const [, y] = project([0, n]);
    if (y >= 0 && y <= 480) svg(grid, 'path', {d: `M0 ${y}H640`});
  }
  const layers = Object.fromEntries(layerNames.map(name => [name, svg(content, 'g', {class: `guide-map-${name}`, id: `guide-layer-${name}`})]));
  svg(layers.reference, 'polyline', {class: 'guide-reference-path', points: data.samples.map(s => project(s.reference_local_m).join(',')).join(' ')});
  const visualPaths = svg(layers.visual, 'g', {id: 'guide-visual-paths'});
  const visualPoints = svg(layers.visual, 'g', {id: 'guide-visual-points'});
  const segment = [];
  const endSegment = () => {
    if (segment.length > 1) svg(visualPaths, 'polyline', {class: 'guide-visual-path', points: segment.join(' ')});
    segment.length = 0;
  };
  for (const sample of data.samples) {
    if (!sample.visual_local_m) { endSegment(); continue; }
    const [cx, cy] = project(sample.visual_local_m);
    segment.push(`${cx},${cy}`);
    svg(visualPoints, 'circle', {cx, cy, r: 4.2, class: 'guide-visual-dot'});
  }
  endSegment();
  for (const sample of [data.samples[0], data.samples.at(-1)]) {
    if (!sample.visual_local_m) continue;
    const [x, y] = project(sample.visual_local_m);
    const toRight = x >= 320;
    svg(layers.visual, 'text', {class: 'guide-endpoint', x: x + (toRight ? 12 : -12), y: y + 5,
                                'text-anchor': toRight ? 'start' : 'end'}, `${sample.time_s} s`);
  }
  const fusedPoints = svg(layers.fused, 'g', {id: 'guide-fused-points'});
  const markers = Object.fromEntries(layerNames.map(name => [name, svg(layers[name], 'g', {id: `guide-marker-${name}`})]));
  const aids = svg(content, 'g', {class: 'guide-map-aids'});
  svg(aids, 'path', {d: 'M604 64V37m-7 7 7-7 7 7'});
  svg(aids, 'text', {x: 604, y: 29}, 'N');
  const end = 26 + 5 * scale;
  svg(aids, 'path', {d: `M26 444v11H${end}v-11`});
  svg(aids, 'text', {x: (26 + end) / 2, y: 448}, '5 m');
  const matches = svg(content, 'g', {id: 'guide-map-matches'});
  state.plot = {project, layers, markers, fusedPoints, matches};
  setLayers();
}

function onMap(point) {
  if (!point) return null;
  const [x, y] = state.plot.project(point);
  return x >= 0 && x <= 640 && y >= 0 && y <= 480 ? [x, y] : null;
}

function matchMark(group, [x, y], id, scale = 1) {
  const color = matchColors[id - 1];
  const mark = svg(group, 'g', {class: 'guide-match-mark', 'data-match-id': id,
                                transform: `translate(${x} ${y}) scale(${scale})`});
  svg(mark, 'circle', {r: 6, fill: '#13262255', stroke: color, class: 'guide-match-ring'});
  svg(mark, 'path', {d: 'M5 -4 12 -10', stroke: color, class: 'guide-match-leader'});
  svg(mark, 'circle', {cx: 18, cy: -15, r: 9, fill: color, class: 'guide-match-badge'});
  svg(mark, 'text', {x: 18, y: -15, class: 'guide-match-id'}, id);
}

function drawMatchLinks() {
  const base = state.plot?.matches;
  const frame = frameMatches.dataset.frameIndex;
  const visible = showMatchLinks.checked && frame !== undefined && frame === base?.dataset.frameIndex;
  matchLinks.replaceChildren();
  matchLinks.removeAttribute('data-frame-index');
  matchLinks.toggleAttribute('hidden', !visible);
  if (!visible) return;

  // The two images have independent SVG coordinate systems and may be letterboxed.
  const toOverlay = matchLinks.getScreenCTM()?.inverse();
  const right = new Map([...base.children].map(mark => [mark.dataset.matchId, mark]));
  const centre = mark => {
    const transform = mark?.getScreenCTM();
    return transform && toOverlay && new DOMPoint(transform.e, transform.f).matrixTransform(toOverlay);
  };
  for (const mark of frameMatches.children) {
    const id = mark.dataset.matchId;
    const a = centre(mark);
    const b = centre(right.get(id));
    if (!a || !b || ![a.x, a.y, b.x, b.y].every(Number.isFinite)) continue;
    svg(matchLinks, 'line', {class: 'guide-match-link', 'data-match-id': id,
                            x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: matchColors[Number(id) - 1]});
  }
  if (matchLinks.childElementCount) matchLinks.dataset.frameIndex = frame;
  else matchLinks.setAttribute('hidden', '');
}

function placeMatchMarks(layer, points, frame, scale) {
  const sameIds = layer.children.length === points.length
    && points.every((point, i) => layer.children[i].dataset.matchId === String(point.id));
  if (!sameIds) layer.replaceChildren();
  points.forEach(({id, xy}, i) => {
    if (sameIds) {
      const transform = `translate(${xy[0]} ${xy[1]}) scale(${scale})`;
      const mark = layer.children[i];
      if (mark.getAttribute('transform') !== transform) mark.setAttribute('transform', transform);
    } else matchMark(layer, xy, id, scale);
  });
  if (points.length) layer.dataset.frameIndex = frame;
  else layer.removeAttribute('data-frame-index');
}

function drawMatches(frame, pairs = []) {
  const scale = state.replay ? state.replay.frame_size[0] / 640 : 1;
  // OpenCV coordinates use a pixel centre at (0, 0); the SVG starts at the pixel edge.
  placeMatchMarks(frameMatches, pairs.map(pair => ({id: pair.id, xy: pair.frame_xy_px.map(value => value + .5)})), frame, scale);
  if (state.plot) {
    placeMatchMarks(state.plot.matches, pairs.map(pair => ({id: pair.id, xy: state.plot.project(pair.map_en_m)})), frame, 1);
  }
  frameMatches.toggleAttribute('hidden', !pairs.length);
  drawMatchLinks();
}

function playbackFrame() {
  if (!state.ready || video.seeking || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return null;
  const {fps, duration_s: duration} = state.replay.alignment.timebase;
  if (video.ended) return fps * duration - 1;
  const clock = video.currentTime;
  // The playback clock can run ahead of the compositor, especially at high playback rates.
  // Trust the latest presented PTS until a seek clears it; use the clock only as fallback.
  const exactSeek = video.paused && state.decodedTime !== null && Math.abs(state.decodedTime - clock) < .002;
  const index = state.presentedTime !== null && !exactSeek ? Math.round(state.presentedTime * fps) : Math.floor(clock * fps + 1e-6);
  return Math.min(Math.max(0, index), fps * duration - 1);
}

function syncHistory(frame, sample) {
  const paths = frame !== null && sample?.visual_local_m ? state.replay.history_overlay?.[frame] : null;
  const key = showHistory.checked && paths?.length ? frame : null;
  if (key === state.historyFrame) return;
  state.historyFrame = key;
  const d = key === null ? '' : paths.map(line => 'M' + line.map(([x, y]) => `${x + .5} ${y + .5}`).join('L')).join(' ');
  for (const path of historyLayer.children) path.setAttribute('d', d);
  if (key === null) historyLayer.removeAttribute('data-frame-index');
  else historyLayer.dataset.frameIndex = key;
  historyLayer.toggleAttribute('hidden', key === null);
}

function syncAircraft(frame, sample, tracked) {
  const visible = frame !== null && state.replay.camera_mount === 'rigid_downward';
  aircraft.toggleAttribute('hidden', !visible);
  if (state.aircraftFrame === frame) return;
  state.aircraftFrame = frame;
  motionArrow.removeAttribute('data-frame-index');
  motionArrow.setAttribute('hidden', '');
  if (!visible || !sample.visual_local_m || !Number.isFinite(sample.screen_right_grid_deg)) return;
  if (frame !== sample.frame_index && !tracked) return;

  const samples = state.replay.samples;
  const i = state.active;
  const next = samples[i + 1]?.visual_local_m;
  let from = sample.visual_local_m;
  let to = next;
  if (!next && (frame === sample.frame_index || i === samples.length - 1)) {
    from = samples[i - 1]?.visual_local_m;
    to = sample.visual_local_m;
  }
  if (!from || !to) return;
  const east = to[0] - from[0], north = to[1] - from[1];
  if (Math.hypot(east, north) < .15) return;
  // Map the one-second displacement into the observed, rotated camera image, not the map heading.
  const rightAxis = (sample.screen_right_grid_deg + (tracked?.turn_deg ?? 0)) * Math.PI / 180;
  const right = east * Math.cos(rightAxis) + north * Math.sin(rightAxis);
  const up = -east * Math.sin(rightAxis) + north * Math.cos(rightAxis);
  const rotation = Math.atan2(right, up) * 180 / Math.PI;
  motionArrow.setAttribute('transform', `rotate(${rotation})`);
  motionArrow.dataset.frameIndex = frame;
  motionArrow.removeAttribute('hidden');
}

function syncMatches(frame, sample) {
  const direct = frame === sample.frame_index;
  const tracked = sample.visual_local_m && frame !== null && !direct ? state.replay.match_tracks?.[frame] : null;
  const seeds = sample.visual_local_m ? sample.match_pairs ?? [] : [];
  const count = direct ? seeds.length : tracked?.points.length ?? 0;
  const key = showMatches.checked && count > 0 ? frame : null;
  if (key !== state.matchFrame) {
    const pairs = key === null ? [] : direct ? seeds.map((pair, i) => ({...pair, id: i + 1}))
      : tracked.points.map(([id, x, y]) => ({id, frame_xy_px: [x, y], map_en_m: seeds[id - 1].map_en_m}));
    drawMatches(key, pairs);
    state.matchFrame = key;
  }
  syncAircraft(frame, sample, tracked);
  checkMatches.disabled = !state.ready;
  const ending = showMatchLinks.checked ? tx('同标号用同色线连接。', ' Matching numbers share a coloured line.')
    : tx('左右同编号对应。', ' Matching numbers identify the same landmark.');
  let note;
  if (!showMatches.checked) note = tx('匹配点已隐藏。', 'Matches hidden.');
  else if (frame === null) note = tx('正在对齐录像帧…', 'Aligning to the video frame…');
  else if (!count) note = tx('本帧没有可显示的可靠对应点。', 'No reliable correspondences for this frame.');
  else if (direct) note = tx(`${sample.time_s} s · 显示 ${count} 对通过几何核验的特征点。`,
                            `${sample.time_s} s · ${count} geometrically verified matches.`) + ending;
  else note = tx(`自动跟踪 ${count} 对（来自 ${sample.time_s} s 的底图匹配）。`,
                 `Tracking ${count} pairs from the ${sample.time_s} s map match.`) + ending;
  if (matchStatus.textContent !== note) matchStatus.textContent = note;
  const visible = String(key !== null);
  if (matchStatus.dataset.visible !== visible) matchStatus.dataset.visible = visible;
}

function mark(name, position, heading) {
  const group = state.plot.markers[name];
  group.replaceChildren();
  const xy = onMap(position);
  if (!xy) return;
  const [x, y] = xy;
  if (name === 'fused') {
    svg(group, 'path', {class: 'guide-fused-marker', d: 'M0 -10 10 0 0 10 -10 0Z', transform: `translate(${x} ${y})`});
  } else {
    svg(group, 'circle', {class: `guide-${name}-marker`, cx: x, cy: y, r: name === 'reference' ? 15 : 9});
    if (name === 'reference' && Number.isFinite(heading)) {
      svg(group, 'path', {class: 'guide-reference-heading', d: 'M0 -17V-39m-5 6 5-6 5 6',
                          transform: `translate(${x} ${y}) rotate(${heading})`});
    }
  }
}

function showPosition(name, position, heading) {
  for (const [index, axis] of ['e', 'n', 'z'].entries()) byId(`${name}-${axis}`).textContent = number(position?.[index], 3);
  mark(name, position, heading);
}

function inlierCount(q) {
  return Number.isFinite(q.inliers) ? `${q.inliers} / ${q.correspondences ?? empty}` : empty;
}

function showSample(index, force) {
  if (index === state.active && !force) return;
  const sample = state.replay.samples[index];
  track.children[state.active]?.setAttribute('aria-pressed', 'false');
  fullRows.children[state.active]?.removeAttribute('aria-current');
  track.children[index].setAttribute('aria-pressed', 'true');
  fullRows.children[index].setAttribute('aria-current', 'true');
  state.active = index;
  byId('sample-label').textContent = tx(`${sample.time_s} s · 帧 #${sample.frame_index}`, `${sample.time_s} s · frame #${sample.frame_index}`);
  const status = byId('sample-status');
  const accepted = Boolean(sample.visual_local_m);
  status.dataset.accepted = accepted ? 'yes' : 'no';
  const heading = accepted ? tx('已获得视觉位置', 'Visual fix available')
    : `${tx('无视觉观测', 'No visual fix')} · ${tx(...(rejectionText[sample.reason] ?? ['无有效位置', 'No valid position']))}`;
  const crossing = state.replay.crossing_times_s.includes(sample.time_s) ? tx('交叉点 · ', 'Crossing · ') : '';
  const direction = Number.isFinite(sample.reference_heading_grid_deg)
    ? `　/　${crossing}${tx('参考机头航向', 'Reference heading')} ${number(sample.reference_heading_grid_deg, 1, '°')}`
    : '';
  status.textContent = heading + direction;
  showPosition('visual', sample.visual_local_m);
  showPosition('reference', sample.reference_local_m, sample.reference_heading_grid_deg);
  showPosition('fused', state.fused.get(sample.time_s));
  const q = sample.quality;
  byId('sample-error').textContent = number(sample.synthetic_3d_error_m, 4, ' m');
  byId('sample-inliers').textContent = inlierCount(q);
  byId('sample-residual').textContent = number(q.pixel_rms, 3, ' px');
  byId('sample-support').textContent = number(q.image_support * 100, 1, '%');
}

function sync(force = false) {
  if (!state.replay) return;
  const elapsed = state.ready ? video.currentTime : 0;
  const clock = byId('playhead');
  const readout = `${(Math.floor(elapsed * 100) / 100).toFixed(2).padStart(5, '0')} s`;
  if (clock.textContent !== readout) clock.textContent = readout;
  const frame = playbackFrame();
  const {fps, sample_period_s: period} = state.replay.alignment.timebase;
  const index = frame === null ? Math.floor(elapsed / period + 1e-8) : Math.floor(frame / (fps * period));
  const selected = Math.min(Math.max(index, 0), state.replay.samples.length - 1);
  showSample(selected, force);
  syncMatches(frame, state.replay.samples[selected]);
  syncHistory(frame, state.replay.samples[selected]);
}

function seekSample(second, forceSeek = false) {
  if (!state.ready) return;
  if (showMatches.checked) video.pause();
  if (forceSeek || video.currentTime !== second) video.currentTime = second;
  sync();
}

function jumpButton(parent, text, second, className) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = className;
  button.disabled = true;
  button.textContent = text;
  button.addEventListener('click', () => seekSample(second));
  parent.append(button);
  return button;
}

function setMediaReady(ready) {
  state.ready = ready;
  checkMatches.disabled = !ready;
  overlayToggle.disabled = !ready;
  for (const button of [...track.children, ...byId('crossings').querySelectorAll('button')]) button.disabled = !ready;
}

function showTimeline(data) {
  track.replaceChildren();
  const crossings = byId('crossings');
  crossings.replaceChildren();
  for (const sample of data.samples) {
    const detail = sample.visual_local_m ? tx('有视觉观测', 'Visual fix') : tx('无视觉观测', 'No visual fix');
    const button = jumpButton(track, String(sample.time_s).padStart(2, '0'), sample.time_s, 'guide-slot');
    button.dataset.accepted = sample.visual_local_m ? 'yes' : 'no';
    button.setAttribute('aria-pressed', 'false');
    button.title = tx(`${sample.time_s} 秒 · ${detail}`, `${sample.time_s} s · ${detail}`);
    button.setAttribute('aria-label', button.title);
  }
  crossings.hidden = !data.crossing_times_s.length;
  if (crossings.hidden) return;
  crossings.append(tx('交叉点', 'Crossings'));
  for (const second of data.crossing_times_s) jumpButton(crossings, `${second} s`, second, 'button secondary');
}

function showSummary(data, media) {
  const {fps, duration_s: duration} = data.alignment.timebase;
  byId('video-spec').textContent = `${duration} s · ${fps} fps`;
  byId('accepted').textContent = `${data.summary.accepted} / ${data.summary.scheduled}`;
  byId('rms').textContent = number(data.summary.rms_3d_m, 4, ' m');
  byId('p95').textContent = number(data.summary.p95_3d_m, 4, ' m');
  const fixed = data.camera_mount === 'rigid_downward';
  byId('video-note').textContent = fixed
    ? (data.scene === 'linear' ? tx('相机固定朝下；直飞全程机头、镜头方向不变。', 'Fixed downward camera; heading stays constant on the straight flight.')
      : tx('相机固定朝下；八字转弯时只随整机转向。', 'The fixed downward camera turns only with the airframe.'))
      + tx(' 画面上方是机头方向，右图以北为上。', ' The top of the image points forward; the map is north-up.')
    : tx('Blender 逐帧渲染；下方时间轴的视觉样本由 LightGlue‑SIFT 与 OpenCV PnP 离线解算。',
         'Blender-rendered video. The samples are computed offline with LightGlue-SIFT and OpenCV PnP.');
  byId('map-note').textContent = fixed ? tx('圆环：当前样本 · 箭头：参考机头', 'Ring: current sample · Arrow: reference heading')
    : tx('圆环高亮当前样本', 'Ring: current sample');
  byId('csv-link').href = `/api/v1/guide/${data.scene}/visual.csv`;
  byId('video-link').href = `${media}/video.mp4`;
  byId('video-link').download = data.video_filename ?? '';
  byId('report-link').href = `${media}/guide-observations.json`;
  byId('source-link').href = `${media}/terrain-source.json`;
  overlayPanel.hidden = !data.map_overlay;
  if (data.map_overlay) {
    const overlay = data.map_overlay;
    byId('overlay-count').textContent = `${overlay.registered_frames} / ${overlay.frames} ${tx('帧已配准', 'frames registered')}`;
    byId('overlay-download').href = `${media}/map-overlay.mp4`;
    byId('overlay-download').download = overlay.file;
    showOverlayState();
  }
  byId('credit').textContent = `${data.source.site} · ${tx('正射图与 DTM', 'Orthophoto and DTM')} © ${data.source.credit} · CC BY 4.0 · ${tx('采集', 'Acquired')} ${data.source.acquisition}`;
  const note = byId('crossing-note');
  note.hidden = !data.crossing_times_s.length;
  if (note.hidden) return;
  const [a, b] = data.crossing_times_s.map(t => data.samples[t]);
  const separation = a.visual_local_m && b.visual_local_m ? Math.hypot(...a.visual_local_m.map((x, i) => x - b.visual_local_m[i])) : null;
  note.textContent = tx(`${a.time_s} s 与 ${b.time_s} s 的参考位置相同。`, `${a.time_s} s and ${b.time_s} s have the same reference position. `)
    + (separation === null ? tx('至少一次没有视觉观测。', 'At least one visual fix is missing.')
      : tx(`两次视觉测得的位置相距 ${number(separation, 4, ' m')}。`, `The visual fixes are ${number(separation, 4, ' m')} apart.`));
}

function showFullTable(data) {
  const last = data.samples.at(-1).time_s;
  byId('full-count').textContent = tx(`0–${last} s · ${data.samples.length} 个采样时刻`, `0–${last} s · ${data.samples.length} samples`);
  fullRows.replaceChildren(...data.samples.map(sample => {
    const row = document.createElement('tr');
    const q = sample.quality;
    const position = sample.visual_local_m || [null, null, null];
    const result = sample.visual_local_m ? tx('有观测', 'Visual fix') : tx('未定位', 'No fix');
    for (const value of [`${sample.time_s} s`, sample.frame_index, result, ...position.map(x => number(x, 3)),
                         number(sample.synthetic_3d_error_m, 4), inlierCount(q), number(q.pixel_rms, 3), number(q.image_support * 100, 1, '%')]) {
      row.insertCell().textContent = value;
    }
    return row;
  }));
}

function sameMetadata(expected, supplied) {
  if (Array.isArray(expected)) return Array.isArray(supplied) && supplied.length === expected.length && expected.every((v, i) => sameMetadata(v, supplied[i]));
  if (expected !== null && typeof expected === 'object') {
    const keys = Object.keys(expected);
    return supplied !== null && typeof supplied === 'object' && !Array.isArray(supplied) && Object.keys(supplied).length === keys.length
      && keys.every(key => Object.hasOwn(supplied, key) && sameMetadata(expected[key], supplied[key]));
  }
  return expected === supplied;
}

function fusionError(zh, en) {
  return Object.assign(new Error(en), {labels: [zh, en]});
}

function alignedFusion(doc, replay) {
  if (doc?.schema !== fusionSchema || !sameMetadata(replay.alignment, doc.alignment)) {
    throw fusionError('录像会话、文件指纹、时间轴或坐标基准不符。', 'The clip, fingerprint, timeline or coordinate frame does not match.');
  }
  if (!Array.isArray(doc.samples) || !doc.samples.length || doc.samples.length > replay.samples.length) {
    throw fusionError('日志须包含一个或多个已对齐的位置。', 'The log must contain one or more aligned positions.');
  }
  const result = new Map();
  let previous = -1;
  for (const item of doc.samples) {
    const time = item?.time_s;
    const known = Number.isInteger(time) ? replay.samples[time] : undefined;
    const point = item?.camera_center_local_m;
    if (!known || time <= previous || known.frame_index !== item.frame_index || !Array.isArray(point)
        || point.length !== 3 || !point.every(Number.isFinite)) {
      throw fusionError('样本须按时间升序、无重复，帧号须匹配并含三个有限米值。',
                        'Use unique times in ascending order, matching frame numbers and three finite coordinates in metres.');
    }
    result.set(time, point);
    previous = time;
  }
  return result;
}

function updateFusionText() {
  const count = state.fused.size;
  byId('fusion-state').textContent = count ? tx(`已导入 ${count} 个外部位置`, `${count} external positions imported`)
    : tx('未导入 · 不显示融合轨迹', 'No fused log imported');
  byId('fusion-message').textContent = tx(...state.fusionText);
}

function showFusion(samples, message = ['', ''], rejected = false) {
  state.fused = samples;
  state.fusionText = message;
  updateFusionText();
  for (const id of ['fused-row', 'fusion-layer', 'clear-fusion']) byId(id).hidden = !samples.size;
  byId('fusion-message').classList.toggle('guide-error', rejected);
  if (!state.replay || !state.plot) return;
  const group = state.plot.fusedPoints;
  group.replaceChildren();
  for (const point of samples.values()) {
    const xy = onMap(point);
    if (xy) svg(group, 'path', {class: 'guide-fused-dot', d: 'M0 -4 4 0 0 4 -4 0Z', transform: `translate(${xy.join(' ')})`});
  }
  sync(true);
}

function notice(message, error = false) {
  state.noticeText = message;
  const detail = tx(...message);
  byId('load').hidden = !detail;
  byId('load').dataset.tone = error ? 'warn' : 'busy';
  byId('load-detail').textContent = detail;
}

function showOverlayState() {
  overlayToggle.textContent = video.paused || video.ended ? tx('播放两路视频', 'Play both videos') : tx('暂停两路视频', 'Pause both videos');
  byId('overlay-status').textContent = state.overlayFailed
    ? tx('无法同步播放此视频，可下载 MP4 查看。', 'This video could not play in sync. Download the MP4 to view it.') : '';
}

function syncOverlay(force = false) {
  const info = state.replay?.map_overlay;
  if (!info || !state.ready || !overlayPanel.open || state.overlayFailed) {
    if (!overlayVideo.paused) overlayVideo.pause();
    return;
  }
  showOverlayState();
  if (!overlayVideo.getAttribute('src')) overlayVideo.src = `/guide-media/${state.replay.scene}/map-overlay.mp4`;
  if (overlayVideo.readyState < HTMLMediaElement.HAVE_METADATA) return;
  if (video.paused || video.seeking || video.ended) {
    if (!overlayVideo.paused) overlayVideo.pause();
  }
  if (video.seeking) return;
  if (overlayVideo.playbackRate !== video.playbackRate) overlayVideo.playbackRate = video.playbackRate;
  const target = Math.min(video.currentTime, overlayVideo.duration);
  const tolerance = video.paused || force ? .002 : 4 / info.fps;
  if (Math.abs(overlayVideo.currentTime - target) > tolerance && (force || !overlayVideo.seeking)) overlayVideo.currentTime = target;
  if (!video.paused && !video.ended && overlayVideo.paused) {
    const serial = state.loadSerial;
    overlayVideo.play().catch(error => {
      if (serial !== state.loadSerial || error.name === 'AbortError') return;
      state.overlayFailed = true;
      showOverlayState();
    });
  }
}

async function loadReplay() {
  const key = scene.value;
  const serial = ++state.loadSerial;
  state.importSerial++;
  state.overlayFailed = false;
  overlayPanel.hidden = true;
  if (overlayVideo.getAttribute('src')) {
    overlayVideo.pause();
    overlayVideo.removeAttribute('src');
    overlayVideo.load();
  }
  if (state.frameRequest !== null) video.cancelVideoFrameCallback(state.frameRequest);
  state.frameRequest = null;
  state.presentedTime = null;
  state.decodedTime = null;
  state.matchFrame = null;
  state.aircraftFrame = null;
  aircraft.setAttribute('hidden', '');
  motionArrow.setAttribute('hidden', '');
  motionArrow.removeAttribute('data-frame-index');
  drawMatches(null);
  syncHistory(null, null);
  state.replay = null;
  state.plot = null;
  state.active = -1;
  setMediaReady(false);
  video.pause();
  video.removeAttribute('src');
  video.load();
  byId('fusion-file').value = '';
  layerControls.fused.checked = true;
  showFusion(new Map());
  byId('workspace').hidden = true;
  notice(['正在读取本地回放资料…', 'Loading local replay data…']);
  try {
    const response = await fetch(`/api/v1/guide/${encodeURIComponent(key)}`);
    if (!response.ok) throw new Error('Local replay is unavailable');
    const data = await response.json();
    if (serial !== state.loadSerial) return;
    const media = `/guide-media/${key}`;
    buildPlot(data, `${media}/map.png`);
    showTimeline(data);
    showSummary(data, media);
    showFullTable(data);
    state.replay = data;
    frameMatches.setAttribute('viewBox', `0 0 ${data.frame_size.join(' ')}`);
    aircraft.setAttribute('viewBox', `0 0 ${data.frame_size.join(' ')}`);
    historyLayer.setAttribute('viewBox', `0 0 ${data.frame_size.join(' ')}`);
    byId('history-control').hidden = byId('history-note').hidden = !data.history_overlay?.length;
    byId('aircraft-mark').setAttribute('transform', `translate(${data.frame_size[0] / 2} ${data.frame_size[1] / 2})`);
    byId('aircraft-note').hidden = data.camera_mount !== 'rigid_downward';
    sync();
    byId('workspace').hidden = false;
    notice(['正在读取本地 MP4…', 'Opening the local MP4…']);
    video.src = `${media}/video.mp4`;
    if (preciseFrame) {
      const onFrame = (_, metadata) => {
        if (serial !== state.loadSerial) return;
        if (!video.seeking) state.presentedTime = metadata.mediaTime;
        sync();
        state.frameRequest = video.requestVideoFrameCallback(onFrame);
      };
      state.frameRequest = video.requestVideoFrameCallback(onFrame);
    }
  } catch {
    if (serial === state.loadSerial) notice(['当前回放资料不可用。请检查本地文件，或切换到另一个场景。',
      'Replay data unavailable. Check the local files or select another scene.'], true);
  }
}

video.addEventListener('loadedmetadata', () => {
  if (!state.replay) return;
  const [width, height] = state.replay.frame_size;
  const {duration_s: duration, fps} = state.replay.alignment.timebase;
  const valid = Math.abs(video.duration - duration) < 1 / fps && video.videoWidth === width && video.videoHeight === height;
  setMediaReady(valid);
  if (!valid) video.pause();
  notice(valid ? ['', ''] : ['录像尺寸或时长与样本不符，已停用时间轴跳转。',
    'The recording dimensions or duration do not match the samples. Seeking is disabled.'], !valid);
  sync();
  syncOverlay(true);
});
video.addEventListener('error', () => {
  if (!state.replay || !video.error) return;
  setMediaReady(false);
  notice(['本机未能播放 MP4。可下载录像，或用其他支持 H.264 的浏览器重试。',
    'The MP4 could not play. Download it or try another browser with H.264 support.'], true);
  sync();
});
video.addEventListener('seeking', () => {
  state.presentedTime = null;
  state.decodedTime = null;
  sync();
});
for (const event of ['seeked', 'loadeddata']) video.addEventListener(event, () => {
  if (!video.seeking && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) state.decodedTime = video.currentTime;
  sync();
});
for (const event of ['timeupdate', 'play', 'pause', 'ended']) video.addEventListener(event, () => sync());
for (const event of ['seeking', 'seeked', 'play', 'pause', 'ratechange', 'ended', 'timeupdate']) {
  video.addEventListener(event, () => syncOverlay(event !== 'timeupdate'));
}
overlayPanel.addEventListener('toggle', () => syncOverlay(true));
overlayToggle.addEventListener('click', () => {
  if (video.paused || video.ended) video.play().catch(() => {});
  else video.pause();
});
overlayVideo.addEventListener('loadedmetadata', () => {
  const info = state.replay?.map_overlay;
  if (!info) return;
  const [width, height] = info.frame_size;
  state.overlayFailed = overlayVideo.videoWidth !== width || overlayVideo.videoHeight !== height
    || Math.abs(overlayVideo.duration - video.duration) > .5 / info.fps;
  showOverlayState();
  syncOverlay(true);
});
overlayVideo.addEventListener('error', () => {
  if (!overlayVideo.error || !state.replay?.map_overlay) return;
  state.overlayFailed = true;
  showOverlayState();
});
showMatches.addEventListener('change', () => sync());
showHistory.addEventListener('change', () => sync());
showMatchLinks.addEventListener('change', () => {
  drawMatchLinks();
  sync();
});
if (typeof ResizeObserver === 'function') {
  const matchLayout = new ResizeObserver(drawMatchLinks);
  for (const element of [byId('views'), video, map]) matchLayout.observe(element);
} else {
  window.addEventListener('resize', drawMatchLinks);
}
checkMatches.addEventListener('click', () => {
  if (!state.ready) return;
  showMatches.checked = true;
  seekSample(state.replay.samples[state.active].time_s, true);
});
for (const control of Object.values(layerControls)) control.addEventListener('change', setLayers);
scene.addEventListener('change', loadReplay);

byId('alignment').addEventListener('click', () => {
  if (!state.replay) return;
  const doc = {schema: fusionSchema, alignment: state.replay.alignment, samples: []};
  const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2) + '\n'], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = `${doc.alignment.session_id}-alignment.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
byId('fusion-file').addEventListener('change', async event => {
  const file = event.target.files[0];
  const replay = state.replay;
  if (!file || !replay) return;
  const serial = ++state.importSerial;
  showFusion(new Map(), ['正在校验日志…', 'Validating the log…']);
  try {
    if (file.size > 128 * 1024) throw fusionError('JSON 不能超过 128 KiB。', 'JSON must be at most 128 KiB.');
    const samples = alignedFusion(JSON.parse(await file.text()), replay);
    if (serial === state.importSerial) showFusion(samples, ['已按录像帧对齐。缺测保持留空；导入不证明日志来源或融合精度。',
      'Aligned to video frames. Missing samples remain blank. Import does not verify provenance or accuracy.']);
  } catch (error) {
    if (serial === state.importSerial) {
      event.target.value = '';
      const reason = error instanceof SyntaxError ? ['不是有效的 JSON。', 'The file is not valid JSON.']
        : error.labels ?? ['无法读取日志。', 'The log could not be read.'];
      showFusion(new Map(), [`未导入：${reason[0]}`, `Not imported: ${reason[1]}`], true);
    }
  }
});
byId('clear-fusion').addEventListener('click', () => {
  state.importSerial++;
  byId('fusion-file').value = '';
  showFusion(new Map(), ['已移除日志。', 'Log removed.']);
});

function applyLanguage(next) {
  language = next === 'en' ? 'en' : 'zh';
  languagePicker.value = language;
  document.documentElement.lang = tx('zh-CN', 'en');
  for (const {element, text, ariaLabel} of labels) {
    if (element.hasAttribute('data-en')) element.textContent = tx(text, element.dataset.en);
    if (element.hasAttribute('data-en-label')) element.setAttribute('aria-label', tx(ariaLabel, element.dataset.enLabel));
  }
  byId('load-detail').textContent = tx(...state.noticeText);
  updateFusionText();
  if (state.replay) {
    showTimeline(state.replay);
    showSummary(state.replay, `/guide-media/${state.replay.scene}`);
    showFullTable(state.replay);
    setMediaReady(state.ready);
    sync(true);
  }
}

const params = new URLSearchParams(location.search);
const preferred = params.get('lang');
let storedLanguage;
try { storedLanguage = localStorage.getItem('trailfix-language'); } catch { /* private mode */ }
applyLanguage(['en', 'zh'].includes(preferred) ? preferred : storedLanguage);
languagePicker.addEventListener('change', () => {
  applyLanguage(languagePicker.value);
  try { localStorage.setItem('trailfix-language', language); } catch { /* private mode */ }
});
const preferredScene = params.get('scene');
if ([...scene.options].some(option => option.value === preferredScene)) scene.value = preferredScene;
loadReplay();
