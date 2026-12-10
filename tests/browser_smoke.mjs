// Optional test runner: existing Windows Chrome and Node 22+; no npm dependencies.
// Run while TrailFix is already listening on the loopback interface.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { once } from 'node:events';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';

const address = process.env.TRAILFIX_TEST_URL || 'http://127.0.0.1:8765/';
const root = process.env.TRAILFIX_TEST_OUTPUT || process.env.TEMP;
const chrome = process.env.TRAILFIX_CHROME || join(process.env['ProgramFiles(x86)'], 'Google', 'Chrome', 'Application', 'chrome.exe');
const proc = spawn(chrome, ['--headless=new', '--disable-gpu', '--disable-background-networking', '--no-first-run',
  '--remote-debugging-port=0', `--user-data-dir=${join(root, 'trailfix-chrome-' + randomUUID())}`, 'about:blank'], { windowsHide: true });
let ws;
try {
  const port = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error('Chrome did not start')), 12000);
    let log = '';
    proc.stderr.on('data', bytes => {
      log += bytes;
      const match = log.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)/);
      if (match) { clearTimeout(timer); resolve(match[1]); }
    });
    proc.once('error', error => { clearTimeout(timer); reject(error); });
  });
  const targets = await fetch(`http://127.0.0.1:${port}/json/list`).then(x => x.json());
  ws = new WebSocket(targets.find(r => r.type === 'page').webSocketDebuggerUrl);
  await once(ws, 'open');
  const errors = [], requests = [], pending = new Map();
  let id = 1, loaded;
  ws.addEventListener('message', event => {
    const msg = JSON.parse(event.data);
    if (msg.id && pending.has(msg.id)) {
      const [ok, fail] = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? fail(Error(JSON.stringify(msg.error))) : ok(msg.result);
    } else if (msg.method === 'Page.loadEventFired') loaded?.();
    else if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails);
    else if (msg.method === 'Network.requestWillBeSent') requests.push(msg.params);
  });
  const send = (method, params = {}) => new Promise((ok, fail) => {
    const key = id++;
    pending.set(key, [ok, fail]);
    ws.send(JSON.stringify({ id: key, method, params }));
  });
  const js = async expression => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
    return r.result.value;
  };
  const wait = (expr, ms = 9000) => js(`new Promise((ok,fail)=>{let obs;
    const timeout=setTimeout(()=>{obs.disconnect();fail(Error('UI condition failed: '+document.querySelector('#notice')?.textContent));},${ms});
    const check=()=>{if(${expr}){clearTimeout(timeout);obs.disconnect();ok(true)}};
    obs=new MutationObserver(check);obs.observe(document,{subtree:true,childList:true,attributes:true,characterData:true});check();})`);
  await Promise.all([send('Page.enable'), send('Runtime.enable'), send('Network.enable')]);
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 960, deviceScaleFactor: 1, mobile: false });
  const navigate = async url => {
    const pageReady = new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('TrailFix page did not load')), 12000);
      loaded = () => { clearTimeout(timer); resolve(); };
    });
    const [navigation] = await Promise.all([send('Page.navigate', { url }), pageReady]);
    return navigation;
  };
  const navigation = await navigate(address);
  const click = key => js(`document.getElementById(${JSON.stringify(key)}).click()`);
  const resultShown = () => wait("document.querySelector('#result')?.hidden === false");
  await click('load-demo');
  await wait("document.querySelector('#demo-marker')?.hidden === false && !document.querySelector('#demo-marker')?.disabled");
  assert.equal(await js("document.querySelector('#calc-point').disabled"), true);
  await click('demo-marker');
  assert.equal(await js("document.querySelector('#calc-point').disabled"), true);
  await click('confirmed');
  await click('calc-point');
  await resultShown();
  const result = await js(`Object.fromEntries(['result-label','latitude','longitude','elevation','metric-inliers','metric-residual'].map(k=>[k,document.getElementById(k).textContent]))`);
  assert.equal(result.latitude, '40.076392');
  assert.equal(result.longitude, '-105.246745');
  assert.match(result.elevation, /1595\.9 m · NAVD88/);
  assert.match(result['result-label'], /演示/);

  // Capture the export Blob before handing it off to the browser's download UI.
  const exportJson = (selector = '#save') => js(`(async()=>{const original=URL.createObjectURL;let capture;
    URL.createObjectURL=blob=>{capture=blob.text();return original(blob);};
    try{document.querySelector(${JSON.stringify(selector)}).click();return JSON.parse(await capture);}finally{URL.createObjectURL=original;}})()`);
  const exported = await exportJson();
  assert.equal(exported.demo, true);
  assert.equal(exported.horizontal_accuracy_m, null);
  assert.equal(exported.verified_in_field, false);
  assert.equal(exported.latitude, 40.076392);

  await js(`(()=>{const v=document.querySelector('#frame-view'),b=v.getBoundingClientRect();
    v.dispatchEvent(new MouseEvent('click',{bubbles:true,clientX:b.left+2,clientY:b.top+2}));})()`);
  assert.equal(await js("document.querySelector('#result').hidden"), true);
  await click('confirmed');
  await click('calc-point');
  await wait("document.querySelector('#notice-title')?.textContent === '不输出坐标'");

  await click('demo-marker');
  await click('confirmed');
  await click('calc-point');
  await resultShown();
  await js(`Promise.all([...document.images].map(img=>img.decode())).then(()=>true)`);
  const rects = await js(`[...document.querySelectorAll('.viewport,.media')].map(x=>[x.clientWidth,x.clientHeight])`);
  assert.ok(rects.every(r => r[0] > 250 && r[1] > 180));
  const png = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  const preview = join(root, 'trailfix-desktop-preview.png');
  await writeFile(preview, Buffer.from(png.data, 'base64'));

  await click('load-sync-demo');
  await wait("document.querySelectorAll('.sample').length === 9 && !document.querySelector('.sample').disabled", 24000);
  assert.equal(await js("document.querySelector('#replay-count').textContent"), '5/9 帧可核对');
  assert.match(await js("document.querySelector('#case-label').textContent"), /非实飞/);
  const sample = i => js(`document.querySelectorAll('.sample')[${i}].click()`);
  assert.equal(await js("document.querySelector('#calc-point').disabled"), true);
  await sample(1);
  await click('demo-marker');
  await click('confirmed');
  await click('calc-point');
  await resultShown();
  const replayExport = await exportJson();
  assert.equal(replayExport.demo, true);
  assert.equal(replayExport.sample_time_s, 1);
  assert.equal(replayExport.input_mode, 'sync_sampled_video');
  assert.match(replayExport.human_readable, /录像约 1\.00 s/);

  await sample(3);
  assert.equal(await js("document.querySelector('#result').hidden && document.querySelector('#calc-point').disabled"), true);
  assert.equal(await js("document.querySelector('#ortho-overlay').childElementCount"), 0);
  await sample(8);
  assert.equal(await js("document.querySelector('#notice-title').textContent"), '单帧证据不足');
  assert.equal(await js("document.querySelector('#result').hidden && document.querySelector('#calc-point').disabled"), true);

  await sample(1);
  assert.equal(await js("document.querySelector('#result').hidden && document.querySelector('#calc-point').disabled"), true);
  await click('demo-marker');
  await click('confirmed');
  await click('calc-point');
  await resultShown();
  await js(`Promise.all([...document.images].map(img=>img.decode())).then(()=>true)`);
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1190, deviceScaleFactor: 1, mobile: false });
  const replayPng = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  const replayPreview = join(root, 'trailfix-sync-preview.png');
  await writeFile(replayPreview, Buffer.from(replayPng.data, 'base64'));

  await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  const narrow = await js(`({viewport:innerWidth,scrollWidth:document.documentElement.scrollWidth,frame:document.getElementById('frame-view').clientWidth})`);
  assert.equal(narrow.viewport, 390);
  assert.ok(narrow.scrollWidth <= 390 && narrow.frame > 250);

  const guideUrl = new URL('/guide', address).href;
  const guideReady = () => wait("document.querySelector('#guide-workspace')?.hidden === false && document.querySelector('.guide-slot')?.disabled === false");
  const text = id => js(`document.getElementById(${JSON.stringify(id)}).textContent`);
  const clipPath = () => js("new URL(document.querySelector('#guide-video').currentSrc).pathname");
  const arrow = () => js("document.querySelector('.guide-reference-heading')?.getAttribute('transform')");
  const seek = (second, crossingIndex = null) => js(`new Promise((resolve,reject)=>{
    const v=document.querySelector('#guide-video');
    const buttons=document.querySelectorAll(${JSON.stringify(crossingIndex === null ? '#guide-samples button' : '#guide-crossings button')});
    const timer=setTimeout(()=>reject(Error('Media seek failed at ${second} s')),6000);
    const done=()=>{clearTimeout(timer);resolve(v.currentTime);};
    if(Math.abs(v.currentTime-${second})<.001 && !v.seeking){done();return;}
    v.addEventListener('seeked',done,{once:true});buttons[${crossingIndex ?? second}].click();
  })`);
  const choose = scene => js(`(()=>{const el=document.querySelector('#guide-clip');el.value=${JSON.stringify(scene)};el.dispatchEvent(new Event('change'));})()`);
  const markerState = () => js(`[...document.querySelectorAll('#guide-frame-matches,#guide-map-matches')].map(layer=>({
    frame:layer.getAttribute('data-frame-index'),
    marks:[...layer.querySelectorAll('.guide-match-mark')].map(mark=>({
      id:mark.dataset.matchId, position:[mark.transform.baseVal.getItem(0).matrix.e,mark.transform.baseVal.getItem(0).matrix.f],
      color:mark.querySelector('.guide-match-badge').getAttribute('fill'),
    })),
  }))`);
  const linkState = () => js(`(()=>{
    const root=document.querySelector('#guide-match-links');
    return {frame:root.dataset.frameIndex??null,pointerEvents:getComputedStyle(root).pointerEvents,
      lines:[...root.querySelectorAll('line')].map(line=>{
        const id=line.dataset.matchId;
        const bounds=line.ownerSVGElement.getScreenCTM();
        const endpoints=[[line.x1.baseVal.value,line.y1.baseVal.value],[line.x2.baseVal.value,line.y2.baseVal.value]];
        const error=endpoints.map(([x,y],i)=>{
          const point=new DOMPoint(x,y).matrixTransform(bounds);
          const panel=i?'guide-map-matches':'guide-frame-matches';
          const target=document.getElementById(panel).querySelector('[data-match-id="'+id+'"]').getScreenCTM();
          return Math.hypot(point.x-target.e,point.y-target.f);
        });
        return {id,color:line.getAttribute('stroke'),error};
    })};
  })()`);
  const expectPairs = async (frame, pairs) => {
    await wait(`document.querySelector('#guide-match-links').getAttribute('data-frame-index') === '${frame}'`);
    const [image, base] = await markerState();
    assert.equal(image.frame, String(frame));
    assert.equal(base.frame, image.frame);
    const ids = pairs.map(pair => String(pair.id));
    assert.deepEqual(image.marks.map(mark => mark.id), ids);
    assert.deepEqual(base.marks.map(mark => mark.id), ids);
    assert.deepEqual(base.marks.map(mark => mark.color), image.marks.map(mark => mark.color));
    image.marks.forEach((mark, i) => mark.position.forEach((value, axis) => {
      assert.ok(Math.abs(value - (pairs[i].frame_xy_px[axis] + .5)) < .001);
    }));
    const links = await linkState();
    assert.equal(links.frame, String(frame));
    assert.equal(links.pointerEvents, 'none');
    assert.deepEqual(links.lines.map(line => line.id), ids);
    assert.deepEqual(links.lines.map(line => line.color), image.marks.map(mark => mark.color));
    assert.ok(links.lines.every(line => line.error.every(error => error < .02)), JSON.stringify(links));
    return [image, base];
  };
  const expectMatches = sample => expectPairs(sample.frame_index, sample.match_pairs.map((pair, i) => ({...pair,id:i+1})));
  const expectTracked = (run, frame) => expectPairs(frame, run.match_tracks[frame].points.map(([id,x,y]) => ({id,frame_xy_px:[x,y]})));
  const history = () => js(`(()=>{
    const root=document.querySelector('#guide-history');
    return {frame:root.dataset.frameIndex??null,path:root.querySelector('.guide-history-trace').getAttribute('d')??'',hidden:root.hasAttribute('hidden')};
  })()`);
  const setGuideLanguage = choice => js(`(()=>{const el=document.querySelector('#guide-language');el.value=${JSON.stringify(choice)};el.dispatchEvent(new Event('change'));})()`);
  const blendedSeek = second => js(`new Promise((resolve,reject)=>{
    const v=document.querySelector('#guide-overlay-video'),p=document.querySelector('#guide-overlay-panel');
    const timer=setTimeout(()=>reject(Error('Third view was not ready at '+v.currentTime)),9000);
    const ready=()=>{if(!v.seeking&&v.readyState>=2&&Math.abs(v.currentTime-${second})<.002){
      clearTimeout(timer);resolve({time:v.currentTime,source:new URL(v.currentSrc).pathname,size:[v.videoWidth,v.videoHeight]});
    }};
    for(const event of ['seeked','loadeddata','canplay'])v.addEventListener(event,ready);
    p.open=true;ready();
  })`);
  const expectNoMatches = async () => {
    const markers = await markerState();
    assert.deepEqual(markers.map(layer => [layer.frame, layer.marks.length]), [[null, 0], [null, 0]]);
    assert.deepEqual((await linkState()).lines, []);
  };
  const readMotion = () => js(`(()=>{
    const svg=document.querySelector('#guide-aircraft'), centre=document.querySelector('#guide-aircraft-mark').getScreenCTM();
    const rect=svg.getBoundingClientRect(), arrow=document.querySelector('#guide-motion-arrow');
    return {shown:!svg.hasAttribute('hidden'),centreError:Math.hypot(centre.e-rect.x-rect.width/2,centre.f-rect.y-rect.height/2),
      frame:arrow.dataset.frameIndex??null, rotation:arrow.transform.baseVal.numberOfItems?arrow.transform.baseVal.getItem(0).angle:null};
  })()`);
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1230, deviceScaleFactor: 1, mobile: false });
  await navigate(guideUrl);
  await guideReady();
  const run = await js("fetch('/api/v1/guide/figure-eight').then(r=>r.json())");
  assert.equal(await clipPath(), '/guide-media/figure-eight/video.mp4');
  assert.match(await text('guide-video-note'), /随整机转向/);
  assert.equal(await js("document.querySelector('#guide-video').duration"), 30);
  assert.equal(await js("document.querySelector('#guide-full-rows').rows.length"), 30);
  assert.equal(await js("document.querySelector('#guide-visual-points').childElementCount"), 30);
  assert.equal(await text('guide-accepted'), '30 / 30');
  assert.equal(await js("document.querySelector('#guide-fusion-layer').hidden"), true);
  await expectMatches(run.samples[0]);
  assert.deepEqual(await history(), {frame:null,path:'',hidden:true});
  const initialMotion = await readMotion();
  assert.ok(initialMotion.shown && initialMotion.centreError < .02);
  assert.equal(initialMotion.frame, '0');
  const mediaRects = await js("[...document.querySelectorAll('#guide-video,#guide-frame-matches')].map(el=>{const r=el.getBoundingClientRect();return [r.x,r.y,r.width,r.height]})");
  assert.deepEqual(mediaRects[0], mediaRects[1]);
  assert.ok(mediaRects[0][2] > 300 && Math.abs(mediaRects[0][2] / mediaRects[0][3] - 4 / 3) < .001);

  // Play the 24 fps MP4 to the end; the same clock must visit every 1 Hz sample.
  const played = await js(`new Promise((resolve,reject)=>{
    const v=document.querySelector('#guide-video');
    const visited=new Set([0]);const tracked=new Set();let decoded=0, misplacedOverlays=0;
    const timer=setTimeout(()=>reject(Error('Guide MP4 did not finish')),18000);
    const frame=(_,metadata)=>{decoded++;visited.add(Number(document.querySelector('#guide-sample-label').textContent.split(' ')[0]));
      const active=document.querySelector('#guide-frame-matches').dataset.frameIndex, linked=document.querySelector('#guide-match-links').dataset.frameIndex;
      if(active!==undefined&&active===linked&&Number(active)%24)tracked.add(Number(active));
      if(active!==linked||(active!==undefined&&Math.abs(Number(active)-Math.round(metadata.mediaTime*24))>1))misplacedOverlays++;
      v.requestVideoFrameCallback(frame);};
    v.addEventListener('ended',()=>{clearTimeout(timer);resolve({decoded,visited:[...visited].sort((a,b)=>a-b),time:v.currentTime,misplacedOverlays,tracked:tracked.size});},{once:true});
    v.muted=true;v.playbackRate=4;v.requestVideoFrameCallback(frame);v.play().catch(reject);
  })`);
  assert.ok(played.decoded > 30);
  assert.equal(played.time, 30);
  assert.deepEqual(played.visited, run.samples.map(s => s.time_s));
  assert.equal(played.misplacedOverlays, 0, JSON.stringify(played));
  assert.ok(played.tracked > 50);
  await expectTracked(run, 719);
  assert.equal(await text('guide-sample-label'), '29 s · 帧 #696');

  assert.equal(await seek(8, 0), 8);
  const matchesAt8 = await expectMatches(run.samples[8]);
  const crossingHistory = await history();
  assert.equal(crossingHistory.hidden, !run.history_overlay[192]?.length);
  assert.equal(await text('guide-sample-label'), '8 s · 帧 #192');
  assert.equal(await text('guide-visual-z'), run.samples[8].visual_local_m[2].toFixed(3));
  assert.equal(await text('guide-sample-error'), `${run.samples[8].synthetic_3d_error_m.toFixed(4)} m`);
  const arrow8 = await arrow();
  assert.match(arrow8, /rotate\(/);
  assert.equal(await js("document.querySelector('#guide-full-rows [aria-current]').rowIndex"), 9);
  const crossingGap = Math.hypot(...run.samples[8].visual_local_m.map((e, i) => e - run.samples[23].visual_local_m[i]));
  assert.ok((await text('guide-crossing-note')).includes(crossingGap.toFixed(4) + ' m'));
  await js('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true))))');
  const guidePng = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  const guidePreview = join(root, 'trailfix-guide-preview.png');
  await writeFile(guidePreview, Buffer.from(guidePng.data, 'base64'));
  assert.equal(await seek(23, 1), 23);
  assert.notDeepEqual(await expectMatches(run.samples[23]), matchesAt8);
  assert.equal(await text('guide-sample-label'), '23 s · 帧 #552');
  assert.equal(await text('guide-sample-error'), `${run.samples[23].synthetic_3d_error_m.toFixed(4)} m`);
  assert.notEqual((await arrow()).split('rotate(')[1], arrow8.split('rotate(')[1]);
  await js(`new Promise(resolve=>{const v=document.querySelector('#guide-video');v.addEventListener('seeked',resolve,{once:true});v.currentTime=23.5;})`);
  await expectTracked(run, 564);
  assert.match(await text('guide-match-status'), /自动跟踪/);
  assert.equal((await readMotion()).frame, '564');
  await click('guide-check-matches');
  await expectMatches(run.samples[23]);
  assert.equal(await js("document.querySelector('#guide-video').currentTime"), 23);
  await click('guide-show-match-links');
  assert.deepEqual((await linkState()).lines, []);
  assert.equal((await markerState())[0].marks.length, 8);
  await click('guide-show-match-links');
  await expectMatches(run.samples[23]);
  await click('guide-show-matches');
  await expectNoMatches();
  assert.equal((await readMotion()).frame, '552');
  await click('guide-show-matches');
  await expectMatches(run.samples[23]);

  const template = await exportJson('#guide-alignment');
  assert.deepEqual(template.alignment, run.alignment);
  assert.deepEqual(template.samples, []);
  const aligned = { ...template, samples: [{ time_s: 23, frame_index: 552, camera_center_local_m: [0.06, 0, 31.8] }] };
  const attach = doc => js(`(()=>{
    const input=document.querySelector('#guide-fusion-file'),dt=new DataTransfer();
    dt.items.add(new File([${JSON.stringify(JSON.stringify(doc))}],'test-aligned.json',{type:'application/json'}));
    input.files=dt.files;input.dispatchEvent(new Event('change'));
  })()`);
  const rejected = () => wait("document.querySelector('#guide-fusion-message').classList.contains('guide-error')");
  await attach({ ...aligned, alignment: { ...aligned.alignment, session_id: 'different-session' } });
  await rejected();
  assert.equal(await js("document.querySelector('#guide-fused-row').hidden"), true);
  await attach({ ...aligned, samples: [{ ...aligned.samples[0], frame_index: 553 }] });
  await rejected();
  await attach({ ...aligned, alignment: { ...aligned.alignment, coordinate_frame: { ...aligned.alignment.coordinate_frame, axis_order: ['N', 'E', 'local_Z'] } } });
  await rejected();
  await attach(aligned);
  await wait("document.querySelector('#guide-fused-row').hidden === false");
  assert.equal(await text('guide-fused-e'), '0.060');
  assert.equal(await seek(24), 24);
  assert.equal(await text('guide-fused-e'), '—');
  assert.equal(await js("document.querySelector('#guide-marker-fused').childElementCount"), 0);
  await choose('linear');
  await guideReady();
  assert.equal(await clipPath(), '/guide-media/linear/video.mp4');
  assert.equal(await text('guide-sample-label'), '0 s · 帧 #0');
  assert.match(await text('guide-video-note'), /镜头方向不变/);
  const linear = await js("fetch('/api/v1/guide/linear').then(r=>r.json())");
  await expectMatches(linear.samples[0]);
  assert.equal(await text('guide-rms'), `${linear.summary.rms_3d_m.toFixed(4)} m`);
  const initialDirection = (await arrow()).split('rotate(')[1];
  assert.equal(await seek(15), 15);
  await expectMatches(linear.samples[15]);
  const linearMotion = await readMotion();
  assert.equal(linearMotion.frame, '360');
  assert.ok(Math.abs(linearMotion.rotation) < 8, JSON.stringify(linearMotion));
  assert.equal(await text('guide-visual-e'), linear.samples[15].visual_local_m[0].toFixed(3));
  assert.equal((await arrow()).split('rotate(')[1], initialDirection);
  await js(`new Promise(resolve=>{const v=document.querySelector('#guide-video');v.addEventListener('seeked',resolve,{once:true});v.currentTime=15.5;})`);
  await expectTracked(linear, 372);
  assert.equal((await readMotion()).frame, '372');
  const trace = await history();
  assert.equal(trace.frame, '372');
  assert.equal(trace.hidden, false);
  assert.ok(trace.path.startsWith('M'));
  assert.equal(trace.path, linear.history_overlay[372].map(line=>'M'+line.map(([x,y])=>`${x+.5} ${y+.5}`).join('L')).join(' '));
  await click('guide-show-history');
  assert.deepEqual(await history(), {frame:null,path:'',hidden:true});
  await setGuideLanguage('en');
  assert.equal(await js('document.documentElement.lang'), 'en');
  assert.equal(await text('guide-title'), 'Visual Navigation Replay');
  assert.equal(await text('guide-sample-label'), '15 s · frame #360');
  assert.match(await text('guide-match-status'), /Tracking 8 pairs/);
  assert.equal(await js("document.querySelector('#guide-video').currentTime"), 15.5);
  assert.equal(await js("document.querySelector('#guide-show-history').checked"), false);
  await click('guide-show-history');
  assert.deepEqual(await history(), trace);
  assert.equal(await text('guide-overlay-count'), `${linear.map_overlay.registered_frames} / 720 frames registered`);
  const composed = await blendedSeek(15.5);
  assert.deepEqual(composed, {time:15.5,source:'/guide-media/linear/map-overlay.mp4',size:[896,960]});
  assert.equal(await text('guide-overlay-toggle'), 'Play both videos');
  const dual = await js(`new Promise((resolve,reject)=>{
    const a=document.querySelector('#guide-video'), b=document.querySelector('#guide-overlay-video');
    const timer=setTimeout(()=>reject(Error('Third view did not play')),5000);
    a.muted=true;a.playbackRate=1;
    const verify=()=>{if(a.currentTime>15.85&&!b.paused&&b.currentTime>15.65){
      a.removeEventListener('timeupdate',verify);clearTimeout(timer);
      const delta=Math.abs(a.currentTime-b.currentTime);a.pause();resolve(delta);
    }};
    a.addEventListener('timeupdate',verify);document.querySelector('#guide-overlay-toggle').click();
  })`);
  assert.ok(dual < .25);
  await js("document.querySelector('#guide-overlay-panel').open=false");
  await setGuideLanguage('zh');
  await js(`new Promise(resolve=>{const v=document.querySelector('#guide-video');v.addEventListener('seeked',resolve,{once:true});v.currentTime=15.5;})`);
  assert.deepEqual(await history(), trace);
  await js('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true))))');
  const guideLinearPng = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  const guideLinearPreview = join(root, 'trailfix-guide-linear-preview.png');
  await writeFile(guideLinearPreview, Buffer.from(guideLinearPng.data, 'base64'));
  assert.equal(await seek(29), 29);
  assert.equal((await arrow()).split('rotate(')[1], initialDirection);
  assert.equal(await js("document.querySelector('#guide-fused-row').hidden && document.querySelector('#guide-crossings').hidden"), true);

  // Only in this test document, replace one successful measurement with a missed observation.
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `(()=>{
    const get=window.fetch.bind(window);window.fetch=async(...args)=>{
      const response=await get(...args);if(args[0]!='/api/v1/guide/figure-eight'||!response.ok)return response;
      const run=await response.json();Object.assign(run.samples[9],{status:'no_observation',reason:'quality_gate',
        visual_local_m:null,synthetic_3d_error_m:null});run.summary.accepted--;
      return new Response(JSON.stringify(run));
    };
  })()` });
  await navigate(guideUrl);
  await choose('figure-eight');
  await guideReady();
  assert.equal(await seek(8), 8);
  assert.equal(await seek(9), 9);
  await expectNoMatches();
  assert.deepEqual(await history(), {frame:null,path:'',hidden:true});
  assert.equal((await readMotion()).frame, null);
  assert.match(await text('guide-sample-status'), /无视觉观测/);
  assert.equal(await text('guide-visual-e'), '—');
  assert.equal(await text('guide-sample-error'), '—');
  assert.equal(await js("document.querySelector('#guide-marker-visual').childElementCount"), 0);
  assert.equal(await js("document.querySelectorAll('#guide-marker-reference circle').length"), 1);
  assert.deepEqual(await js("[...document.querySelectorAll('#guide-visual-paths polyline')].map(p=>p.points.numberOfItems)"), [9, 20]);
  assert.equal(await js("document.querySelector('#guide-full-rows').rows[9].cells[3].textContent"), '—');
  await send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  assert.equal(await js("document.documentElement.scrollWidth"), 390);

  // A paused player can decode frames without yielding compositor callbacks (e.g. an embedded review pane).
  await send('Page.addScriptToEvaluateOnNewDocument', { source: `
    HTMLVideoElement.prototype.requestVideoFrameCallback=()=>1;
    HTMLVideoElement.prototype.cancelVideoFrameCallback=()=>{};
  ` });
  await navigate(guideUrl);
  await guideReady();
  await expectMatches(run.samples[0]);
  assert.equal(await seek(8, 0), 8);
  await expectMatches(run.samples[8]);
  assert.ok((await readMotion()).centreError < .02);
  assert.equal(await seek(9), 9);
  await expectNoMatches();
  await setGuideLanguage('en');
  assert.match(await text('guide-sample-status'), /No visual fix/);
  await navigate(guideUrl);
  await guideReady();
  assert.equal(await js('document.documentElement.lang'), 'en');
  await setGuideLanguage('zh');

  assert.deepEqual(errors, []);
  const base = new URL(address).origin + '/';
  const fromApp = requests.filter(event => event.loaderId === navigation.loaderId || event.documentURL.startsWith(base));
  assert.ok(fromApp.some(event => event.request.url === base + 'api/v1/sync-demo'));
  const external = fromApp.map(event => event.request.url).filter(s => !s.startsWith(base) && !/^(blob|data):/.test(s));
  assert.deepEqual(external, []);
  console.log(JSON.stringify({ result, rects, narrow, externalApplicationRequests: external.length,
    exportAndNoExtrapolation: 'passed', replayGapAndTimeExport: 'passed', preview, replayPreview, guidePreview, guideLinearPreview,
    guide: { visitedSamples: played.visited.length, trackedFrameOverlays: played.tracked, crossPanelLinks: 'passed', motionMarker: 'passed', pastTrack: 'passed', languageSwitch: 'passed', thirdVideo: 'passed', crossingSeeks: 'passed', rigidHeadings: 'passed', labelsAndGaps: 'passed', alignedLog: 'passed' } }, null, 2));
} finally {
  if (ws) ws.close();
  proc.kill();
}
