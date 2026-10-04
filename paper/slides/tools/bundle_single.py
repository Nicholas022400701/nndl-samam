#!/usr/bin/env python3
"""Bundle the built deck into one offline HTML: index.html + video.css + video.js + assets/video/manifest.js + every SVG figure / poster it references + the mp4 clips named by data-video.
Usage: python3 tools/bundle_single.py [index.html] [out.html]   (defaults: ../index.html, ../SaMam_slides_allinone_<date>.html)
SVGs become base64 data URIs in place; the mp4 files are stored as base64 <script type="text/plain"> blocks and turned into blob: URLs by a bootstrap script before the slide engine runs, so neither the engine nor video.js changes."""
import base64, hashlib, json, pathlib, re, sys, datetime
src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent.parent / 'index.html').resolve()
root = src.parent
today = datetime.date.today().isoformat()
out = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else root / f'SaMam_slides_allinone_{today}.html').resolve()
html = src.read_text(encoding='utf-8')
files = []
def rec(rel, how):
    p = root / rel
    if not p.is_file(): sys.exit(f'missing file: {rel}')
    data = p.read_bytes()
    files.append({'file': rel, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'embedded_as': how})
    return data
def inlineText(rel, how, tag):
    txt = rec(rel, how).decode('utf-8')
    if f'</{tag}' in txt.lower(): sys.exit(f'{rel} contains </{tag}>, cannot inline')
    if '<!--' in txt: sys.exit(f'{rel} contains <!--, cannot inline safely')
    return txt
def sub1(pattern, repl, text, what):
    text, n = re.subn(pattern, lambda m: repl, text, count=1)
    if n != 1: sys.exit(f'{what}: tag not found')
    return text
css = inlineText('video.css', 'inline <style>', 'style')
html = sub1(r'<link rel="stylesheet" href="video.css">', '<style>\n' + css + '\n</style>', html, 'video.css')
manifestJs = inlineText('assets/video/manifest.js', 'inline <script>', 'script')
videoJs = inlineText('video.js', 'inline <script>', 'script')
vidDir = (re.search(r"dir:\s*'([^']*)'", manifestJs) or [None, 'media/'])[1]
svgCache = {}
def dataUri(rel):
    if rel not in svgCache:
        svgCache[rel] = 'data:image/svg+xml;base64,' + base64.b64encode(rec(rel, 'data URI (base64)')).decode('ascii')
    return svgCache[rel]
html = re.sub(r'\b(src|poster|data-poster)="((?:assets|media)/[^"]+\.svg)"', lambda m: f'{m.group(1)}="{dataUri(m.group(2))}"', html)
left = re.findall(r'\b(?:src|href|poster|data-poster)="(?!data:|#)([^"]+\.(?:svg|png|jpg|jpeg|css|js|woff2?|ttf|otf))"', html)
left = [x for x in left if x not in ('video.js', 'assets/video/manifest.js')]
if left: sys.exit(f'unhandled file references: {left}')
names = []
for n in re.findall(r'\bdata-video="([^"]+)"', html):
    if n not in names: names.append(n)
blocks = []
for n in names:
    rel = n if '/' in n else vidDir + n
    data = rec(rel, 'base64 <script type="text/plain"> -> blob: URL')
    blocks.append(f'<script type="text/plain" data-file="{n}" data-mime="video/mp4" data-bytes="{len(data)}" data-sha256="{files[-1]["sha256"]}">{base64.b64encode(data).decode("ascii")}</script>')
boot = r'''<script>
/* single-file bootstrap (tools/bundle_single.py): decode the embedded mp4 blocks into blob: URLs and point every data-video at them. The original file name stays in data-video-file. ?novideo skips the decode (posters only, as in the multi-file deck). */
(function(){
var t0=performance.now();
var noVideo=/(^|[?&])novideo(=|&|$)/.test(location.search);
var urls={},files=[];
Array.prototype.slice.call(document.querySelectorAll('script[type="text/plain"][data-file]')).forEach(function(b){
  var name=b.getAttribute('data-file');
  files.push({file:name,bytes:+b.getAttribute('data-bytes'),sha256:b.getAttribute('data-sha256')});
  if(!noVideo){
    var bin=atob(b.textContent),u8=new Uint8Array(bin.length);
    for(var i=0;i<bin.length;i++)u8[i]=bin.charCodeAt(i);
    urls[name]=URL.createObjectURL(new Blob([u8],{type:b.getAttribute('data-mime')||'video/mp4'}));
  }
  b.parentNode.removeChild(b);
});
Array.prototype.forEach.call(document.querySelectorAll('[data-video]'),function(el){
  var name=el.getAttribute('data-video');
  if(!urls[name])return;
  el.setAttribute('data-video-file',name);
  el.setAttribute('data-video',urls[name]);
});
window.__singleFile={files:files,urls:urls,noVideo:noVideo,decodeMs:Math.round(performance.now()-t0)};
})();
</script>'''
html = sub1(r'<script src="assets/video/manifest.js"></script>', '\n'.join(blocks) + '\n' + boot + '\n<script>\n' + manifestJs + '\n</script>', html, 'manifest.js')
html = sub1(r'<script src="video.js"></script>', '<script>\n' + videoJs + '\n</script>', html, 'video.js')
srcSha = hashlib.sha256(src.read_bytes()).hexdigest()
meta = {'built': today, 'tool': 'tools/bundle_single.py', 'source': {'file': src.name, 'bytes': src.stat().st_size, 'sha256': srcSha}, 'embedded': files}
note = f'<!-- Single-file build {today} (tools/bundle_single.py): video.css / video.js / manifest.js inlined, {sum(1 for f in files if f["embedded_as"].startswith("data URI"))} SVG files as data URIs, {len(blocks)} mp4 clips as base64 blocks -> blob: URLs. Source index.html sha256 {srcSha}. File list with sha256: #bundle-manifest -->\n<script type="application/json" id="bundle-manifest">{json.dumps(meta, ensure_ascii=False)}</script>'
html, n = re.subn(r'(<title>[^<]*</title>)', lambda m: m.group(1) + '\n' + note, html, count=1)
if n != 1: sys.exit('title: tag not found')
out.write_text(html, encoding='utf-8')
outSha = hashlib.sha256(out.read_bytes()).hexdigest()
(out.parent / (out.name + '.sha256')).write_text(f'{outSha}  {out.name}\n')
(out.parent / (out.stem + '.manifest.json')).write_text(json.dumps({**meta, 'output': {'file': out.name, 'bytes': out.stat().st_size, 'sha256': outSha}}, ensure_ascii=False, indent=1))
print(f'{"file":60} {"bytes":>12}  embedded as')
for f in files: print(f'{f["file"]:60} {f["bytes"]:>12,}  {f["embedded_as"]}')
print(f'{"total embedded":60} {sum(f["bytes"] for f in files):>12,}')
print(f'{out.name}: {out.stat().st_size:,} bytes, sha256 {outSha}')
