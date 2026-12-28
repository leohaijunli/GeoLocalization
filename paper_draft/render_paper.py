"""Typeset the local manuscripts and guide on A4 without fetching assets."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMP = ROOT / 'runs' / 'paper_layout'
TEMP.mkdir(exist_ok=True, parents=True)
MATH = r"""
import json,sys,io,re,base64
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
eqs=json.load(sys.stdin)
rendered={}
for eq in eqs:
    buf=io.BytesIO()
    math_to_image('$'+eq+'$',buf,prop=FontProperties(size=12),format='svg', color='#122e40')
    svg=buf.getvalue()
    w=float(re.search(rb'width="([0-9.]+)pt"',svg).group(1))
    rendered[eq]=[w,base64.b64encode(svg).decode()]
json.dump(rendered,sys.stdout)
"""
CSS = """
@page{size:A4;margin:0}
*{box-sizing:border-box}
body{margin:0;color:#152a37;font-family:Cambria, 'Times New Roman',serif;font-size:11.4pt;-webkit-print-color-adjust:exact;print-color-adjust:exact}
body.zh{font:11.25pt 'Noto Serif SC',SimSun,serif}
section{width:210mm;height:296.9mm;position:relative;padding:20mm 20mm 19mm 21mm;break-after:page}
section:last-child{break-after:auto}
header,footer{position:absolute;left:21mm;right:20mm;display:flex;align-items:center;justify-content:space-between;color:#405b68;font:9pt 'Segoe UI','Microsoft YaHei',sans-serif;letter-spacing:.04em}
header{top:9mm;padding-bottom:2mm;border-bottom:1px solid #aac2c8}
header b{font-weight:650;color:#006a65;letter-spacing:.1em}
footer{bottom:8mm;border-top:1px solid #c2d3d9;padding-top:2mm}
footer span{font-variant-numeric:tabular-nums}
main{display:flow-root;line-height:var(--lh);font-size:var(--fs);--gap: .69em}
h1,h2,h3,h4,table,p:has(img):not(.eq)+p{font-family:'Segoe UI','Microsoft YaHei',sans-serif}
h1{font-size:2.03em;line-height:1.18;margin:.08em 0 .72em;letter-spacing:-.018em;color:#0e3044}
.zh h1{font-size:1.88em;line-height:1.38;text-wrap:balance}
h2,h3,h4{line-height:1.28;margin:1em 0 .49em;color:#103247;break-after:avoid}
h2{font-size:1.44em}h3{font-size:1.19em;color:#056861}h4{font-size:1.09em;color:#056861}
main>*:first-child{margin-top:0}main>*:last-child{margin-bottom:0}
p{margin:0 0 var(--gap);text-align:justify;hyphens:auto;overflow-wrap:break-word}
p:has(img){text-align:center;line-height:0;margin:1em auto .6em}
p:has(img):not(.eq)+p{font-size:.85em;text-align:left;line-height:1.5;color:#324f60;margin-bottom:1em}
img{width:100%;max-width:100%;object-fit:contain}
img[src*="position_errors"]{max-height:96mm}
img[src*="ltc_revisit"]{max-height:74mm}
img[src*="ltc_summer"]{max-height:60mm}
img[src*="ltc_shift"]{max-height:58mm}
p.eq{margin:.96em 0;line-height:1}
.eq img{height:auto;max-width:97%}
strong{font-weight:700;color:#143b4d}
table{font-size:.855em;line-height:1.36;width:100%;border-collapse:collapse;margin:.85em 0 1.1em;font-variant-numeric:tabular-nums}
td,th{padding:.52em .42em;white-space:normal;text-align:left;border-bottom:.5pt solid #ccdade}
th{border-top:1.3pt solid #086e69;color:#0b4a4b;background:#e8f3f2;font-weight:650}
tr:last-child td{border-bottom:1pt solid #709099}
tr:nth-child(even){background:#f5f8f9}
a{color:#145b6a;text-decoration:none}
ol{padding-left:1.8em;margin:1em 0 .2em}
li{padding-left:.27em;margin-bottom:.56em;line-height:1.33;text-align:left}
li p{margin:0;text-align:left}
li::marker{color:#0c756f;font-family:'Segoe UI';font-weight:600}
.zh ol{font-family:Cambria,'Times New Roman',serif}
code{font-size:.88em}
table:has(img){table-layout:fixed;margin:.64em 0 .46em;width:100%}
table:has(img) th,table:has(img) td{border:0;background:white;text-align:center;padding:.1em .22em;font-size:.985em}
table:has(img) th{font-weight:600;font-size:.94em;letter-spacing:.02em}
table:has(img) td{line-height:0}
table:has(img) img{width:100%;height:auto;display:block}
table:has(img)+p{font: .865em/1.44 'Segoe UI','Microsoft YaHei';text-align:left;color:#324f60}
section:last-child ol{font-size:.93em}
section:last-child li{margin-bottom:.49em}
.guide table:not(:has(img)){font-family:'Segoe UI','Microsoft YaHei',sans-serif;font-size:.89em}
.guide td{line-height:1.55}
.guide table:not(:has(img)) td:first-child{width:29%}
.guide table:not(:has(img)) td:nth-child(2){width:26%;font-family:'Segoe UI','Arial','Microsoft YaHei',sans-serif}
.guide h1{font-size:1.62em}
.guide table:has(th:nth-child(4)) td:first-child,.guide table:has(th:nth-child(4)) td:nth-child(2){width:auto}
.guide table:has(th:nth-child(4)) tr>:not(:first-child){text-align:right}
.guide table:has(th:nth-child(4)) td,.guide table:has(th:nth-child(4)) th{white-space:nowrap}
.guide section:last-child p{font-family:Cambria,'Microsoft YaHei',sans-serif;text-align:left;font-size:.957em}
.guide section:last-child a{text-decoration:underline;text-underline-offset:.16em;text-decoration-color:#9ec4c7}
"""
def render(path, browser):
    guide='guide' in path.stem
    zh=path.stem.endswith('_zh') or guide
    txt=path.read_text(encoding='utf8')
    equations=re.findall(r'\$\$(.*?)\$\$',txt,re.S)
    env=ROOT/'.venv/Scripts/python.exe'
    expr=[' '.join(e.split()) for e in equations]
    maths=json.loads(subprocess.check_output([str(env) if env.exists() else sys.executable,'-c',MATH],input=json.dumps(expr).encode()))
    def math_img(match):
        w,b64=maths[' '.join(match[1].split())]
        return '<p class="eq"><img style="width:'+str(w*1.03)+'pt" src="data:image/svg+xml;base64,'+b64+'"></p>'
    txt=re.sub(r'\$\$(.*?)\$\$',math_img,txt,flags=re.S)
    md=MarkdownIt('commonmark',{'html':True}).enable('table')
    pages=txt.strip().split('<!-- page -->')
    head='航空视觉惯性地理定位' if zh else 'Aerial visual–inertial geolocation'
    tag='阅读指南' if guide else ('研究稿' if zh else 'Research manuscript')
    html='<html lang="'+('zh-CN' if zh else 'en')+'"><meta charset="utf-8"><style>'+CSS+'</style><body class="'+('zh guide' if guide else 'zh' if zh else 'en')+'">'
    for i,p in enumerate(pages,1):
        content=md.render(p.strip()).replace("方向信息融合的航空","方向信息融合的<br>航空")
        content=re.sub('src="(ltc_[a-z_]+[.]png|photos/[0-9_-]+[.]png)"',lambda m:'src="'+(HERE/m[1]).as_uri()+'"',content)
        content=re.sub(r'<a href="(?!https?://)[^"]+">([^<]+)</a>', r'\1', content)
        html+=f'<section><header><b>LTC　/　{head}</b><span>{tag}</span></header><main>{content}</main><footer><span>VISUAL–INERTIAL NAVIGATION</span><span>{i:02d}　/　{len(pages):02d}</span></footer></section>'
    dest=TEMP/(path.stem+'.html')
    dest.write_text(html+'</body></html>',encoding='utf8')
    pg=browser.new_page()
    pg.route('http**/*',lambda r:r.abort())
    pg.goto(dest.as_uri(),timeout=90000)
    pg.emulate_media(media='print')
    pg.evaluate("async()=>{await document.fonts.ready;await Promise.all([...document.images].map(i=>i.decode()))}")
    stats=pg.evaluate("""(zh)=>[...document.querySelectorAll('main')].map((m,i)=>{
        let limit=256*96/25.4;
        let font=zh?11.25:11.55;
        let lh=zh?1.72:1.43;
        let gap=.72;
        function size(){m.style.setProperty('--fs',font+'pt');m.style.setProperty('--gap',gap+'em');m.style.setProperty('--lh',lh);return m.offsetHeight}
        while(size()>limit && gap>.51){gap-=.04;lh-=.026}
        while(size()>limit && font>9.35){font-=.1}
        while(size()<limit*.935 && lh<(zh?1.86:1.54)){lh+=.025;gap+=.04}
        while(size()<limit*.917 && font<(zh?11.65:12.05)){font+=.1}
        let h=size();return [i+1,Math.round(100*h/limit),Math.round(font*10)/10,m.scrollWidth-m.clientWidth]
    })""",zh)
    print(path.stem,stats,flush=True)
    assert all(row[1]<=100 and row[3]<2 for row in stats)
    pg.pdf(path=str(path.with_suffix('.pdf')),prefer_css_page_size=True,print_background=True)
    pg.close()

if __name__=='__main__':
    with sync_playwright() as p:
        options={}
        for exe in ('C:/Program Files/Google/Chrome/Application/chrome.exe','C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'):
            if Path(exe).exists():
                options['executable_path']=exe
                break
        browser=p.chromium.launch(headless=True,**options)
        for file in ([HERE/f for f in sys.argv[1:]] or sorted(HERE.glob('*.md'))):
            render(file,browser)
        browser.close()

