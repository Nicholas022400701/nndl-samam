"""Private, reproducible CPU-only coordinate-leakage study."""
import base64
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

root = pathlib.Path(os.environ["CPU_ROOT"])
phase = os.environ["CPU_PHASE"]
slot = int(os.environ["CPU_SLOT"])
ref = os.environ["CPU_REF"]
common = root / "common"
out = root / "out"
tag = "cpu-leakage-inputs-20260930-v1"
upSha = "b0911ac655c208e8bcedff8d5a5c4e335c0f6577"
baseSha = "cc664db9543e8166646105a8a2aaa77b6f29f283"
styles = [
    "Rococo__jean-baptiste-simeon-chardin_portrait-of-a-young-girl-1777",
    "Cubism__pyotr-konchalovsky_still-life-with-violin-1916",
    "Naive_Art_Primitivism__henri-rousseau_the-wedding-party",
]
assets = [
    (598353100, "weights.zip", "17fce87144553ecf9fbe4a212334e53d5754649fef69a7b6791483c7003be918"),
    (598356672, "styles.zip", "fdfad0f149ecbd5f6f1468714e82085a3484e80067342fe631935e71b79cfff0"),
]

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def repo():
    return os.environ["CPU_SRC_REPO"]

def shaFile(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(4 * 1024 * 1024):
            h.update(b)
    return h.hexdigest()

def api(path, data=None, method=None, raw=False):
    url = path if path.startswith("https://") else "https://api.github.com/repos/" + repo() + ("/" + path if path else "")
    if urllib.parse.urlparse(url).hostname not in {"api.github.com", "uploads.github.com"}:
        raise RuntimeError("Refusing credential forwarding")
    headers = {"Authorization": "Bearer " + os.environ["SRC_REPO_PAT"], "User-Agent": "private-cpu-study",
               "Accept": "application/octet-stream" if raw else "application/vnd.github+json"}
    if data is not None and not isinstance(data, bytes):
        data = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
    elif data is not None:
        headers["Content-Type"] = "application/octet-stream"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    return urllib.request.build_opener(NoRedirect()).open(req, timeout=180)

def getJson(path):
    with api(path) as f:
        return json.load(f)

def getFile(path, dst, srcRef=baseSha):
    item = getJson("contents/" + path + "?ref=" + srcRef)
    b = base64.b64decode(item["content"])
    h = hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
    assert h == item["sha"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(b)
    return h

def download(url, dst):
    req = urllib.request.Request(url, headers={"User-Agent": "private-cpu-study"})
    with urllib.request.urlopen(req, timeout=180) as f, dst.open("wb") as g:
        shutil.copyfileobj(f, g, 4 * 1024 * 1024)

def getAsset(assetId, dst):
    try:
        res = api("releases/assets/" + str(assetId), raw=True)
    except urllib.error.HTTPError as e:
        if e.code not in {301, 302, 303, 307, 308}:
            raise
        url = e.headers["Location"]
        if not url.startswith("https://"):
            raise RuntimeError("Unsafe download location")
        download(url, dst)
        return
    with res, dst.open("wb") as g:
        shutil.copyfileobj(res, g, 4 * 1024 * 1024)

def copyZip(z, name, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with z.open(name) as f, dst.open("wb") as g:
        shutil.copyfileobj(f, g, 4 * 1024 * 1024)

def privateRepo():
    meta = getJson("")
    if not meta.get("private"):
        raise RuntimeError("Destination must be private")

def fetch():
    common.mkdir(parents=True, exist_ok=True)
    if phase != "prepare":
        rel = getJson("releases/tags/" + tag)
        a = next(a for a in rel["assets"] if a["name"] == "common.zip")
        p = root / "common.zip"
        getAsset(a["id"], p)
        if a.get("digest"):
            assert "sha256:" + shaFile(p) == a["digest"]
        with zipfile.ZipFile(p) as z:
            for item in z.infolist():
                relPath = pathlib.PurePosixPath(item.filename)
                assert not relPath.is_absolute() and ".." not in relPath.parts
                if not item.is_dir():
                    copyZip(z, item.filename, common / item.filename)
        manifest = json.loads((common / "manifest.json").read_text())
        for name, h in manifest["sha256"].items():
            assert shaFile(common / name) == h, name
        if phase == "infer" and (200 <= slot < 208 or 150 <= slot < 178):
            isHeld = slot < 200
            idx = slot - 150 + 14 if isHeld else slot - 200
            rel = getJson("releases/tags/cpu-leakage-results-20260930-v1")
            picks = [("flip", idx)]
            if not isHeld and idx < 6:
                picks.append(("pad", idx + 8))
            sources = []
            for kind, case in picks:
                name = f"infer-{case}-20adaf5-36718456914-1.zip" if isHeld else f"infer-{case}-789c486-36717493668-1.zip"
                a = next(a for a in rel["assets"] if a["name"] == name)
                p = root / (kind + ".zip")
                getAsset(a["id"], p)
                if a.get("digest"):
                    assert a["digest"] == "sha256:" + shaFile(p)
                with zipfile.ZipFile(p) as z:
                    for item in z.infolist():
                        part = pathlib.PurePosixPath(item.filename)
                        assert not part.is_absolute() and ".." not in part.parts
                        if not item.is_dir():
                            copyZip(z, item.filename, root / "eval" / kind / item.filename)
                sources.append({"name": name, "sha256": shaFile(p)})
            (out / "evaluation-sources.json").write_text(json.dumps(sources, indent=2))
        if phase == "infer":
            getFile(".ci/cpu_metrics.py", root / "src" / "cpu_metrics.py", srcRef=ref)
            getFile(".ci/cpu_local.py", root / "src" / "cpu_local.py", srcRef=ref)
        if phase == "infer" and 100 <= slot < 105:
            v = root / "video"
            v.mkdir(exist_ok=True)
            seqs = list(dict.fromkeys(f["sequence"] for f in manifest["frames"] if f["split"] == "heldout-content"))
            seq = (["cows"] + seqs)[slot - 100]
            p = v / "davis.zip"
            download("https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip", p)
            assert shaFile(p) == manifest["davisArchiveSha256"]
            with zipfile.ZipFile(p) as z:
                names = sorted(n for n in z.namelist() if "/JPEGImages/480p/" + seq + "/" in n and n.endswith(".jpg"))
                assert len(names) >= 8
                for i in range(8):
                    copyZip(z, names[i], v / f"{i:05d}.jpg")
            p.unlink()
            raft = v / "raft.pth"
            download("https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth", raft)
            assert shaFile(raft).startswith("ff5fadd5")
            for i in range(3):
                assert shaFile(v / f"{i:05d}.jpg") == shaFile(common / "frames" / seq / f"{i:05d}.jpg")
            flowSha = getFile("app/lab/optical_flow.py", root / "src" / "optical_flow.py")
            getFile(".ci/cpu_temporal.py", root / "src" / "cpu_temporal.py", srcRef=ref)
            meta = {"sequence": seq, "frameCount": 8, "davisArchiveSha256": manifest["davisArchiveSha256"],
                    "opticalFlowSourceBlob": flowSha, "sha256": {p.name: shaFile(p) for p in v.iterdir() if p.is_file()}}
            (v / "manifest.json").write_text(json.dumps(meta, indent=2))
        print("Input manifest verified.")
        return
    dl = root / "downloads"
    dl.mkdir(exist_ok=True)
    for assetId, name, expected in assets:
        p = dl / name
        getAsset(assetId, p)
        assert shaFile(p) == expected, name
        print("Verified archive", name, p.stat().st_size)
    with zipfile.ZipFile(dl / "weights.zip") as z:
        (out / "weights-archive-members.json").write_text(json.dumps(z.namelist(), indent=2))
        for leaf in ["SaMam_patchsize_x8.ckpt", "vgg_normalised.pth", "adain_decoder.pth"]:
            hits = [n for n in z.namelist() if n.endswith("/" + leaf) or n == leaf]
            if not hits and leaf != "SaMam_patchsize_x8.ckpt":
                print("Optional evaluation weight absent from archive:", leaf)
                continue
            assert hits, leaf
            if len(hits) > 1:
                hashes = []
                for name in hits:
                    h = hashlib.sha256()
                    with z.open(name) as f:
                        while b := f.read(4 * 1024 * 1024):
                            h.update(b)
                    hashes.append(h.hexdigest())
                assert len(set(hashes)) == 1, "Different same-named weights: " + leaf
            copyZip(z, hits[0], common / "weights" / leaf)
    selected = []
    with zipfile.ZipFile(dl / "styles.zip") as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".png")))
        for stem in styles:
            hits = [n for n in names if pathlib.PurePosixPath(n).stem == stem]
            assert len(hits) == 1, stem
            selected.append(hits[0])
        rank = lambda n: hashlib.sha256(("cpu-leak-v1:" + n).encode()).hexdigest()
        portraits = [n for n in names if "portrait" in n.lower() and n not in selected]
        general = [n for n in names if "portrait" not in n.lower() and n not in selected]
        selected += sorted(portraits, key=rank)[:6] + sorted(general, key=rank)[:6]
        for i, name in enumerate(selected):
            copyZip(z, name, common / "styles" / f"s{i:02d}.jpg")
    dPath = dl / "davis.zip"
    download("https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip", dPath)
    frameList = []
    with zipfile.ZipFile(dPath) as z:
        jpgs = [n for n in z.namelist() if "/JPEGImages/480p/" in n and n.endswith(".jpg")]
        seqs = sorted({pathlib.PurePosixPath(n).parent.name for n in jpgs})
        oldSeqs = {"cows", "dog", "camel", "blackswan", "kite-surf"}
        newSeqs = sorted((s for s in seqs if s not in oldSeqs), key=lambda s: hashlib.sha256(("cpu-leak-v1:" + s).encode()).hexdigest())[:4]
        picks = {"cows": [0, 1, 2, 15], "dog": [29], "camel": [0], "blackswan": [20], "kite-surf": [5]}
        picks.update({s: [0, 1, 2] for s in newSeqs})
        for seq, frames in picks.items():
            seqFiles = sorted(n for n in jpgs if pathlib.PurePosixPath(n).parent.name == seq)
            for idx in frames:
                name = seqFiles[idx]
                dst = common / "frames" / seq / f"{idx:05d}.jpg"
                copyZip(z, name, dst)
                frameList.append({"sequence": seq, "frame": idx, "path": dst.relative_to(common).as_posix(), "split": "development" if seq in oldSeqs else "heldout-content"})
    getFile("app/lab/style_models.py", common / "code" / "style_models.py")
    cleanEnv = {k: v for k, v in os.environ.items() if k not in {"SRC_REPO_PAT", "KAGGLE_API_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"}}
    up = dl / "upstream"
    subprocess.run(["git", "clone", "-q", "https://github.com/Chernobyllight/SaMam", str(up)], check=True, env=cleanEnv)
    subprocess.run(["git", "-C", str(up), "checkout", "-q", upSha], check=True, env=cleanEnv)
    for folder in ["MODEL", "ARCHI"]:
        shutil.copytree(up / folder, common / "upstream" / folder)
    for name in ["LICENSE", "LICENSE.md", "LICENSE.txt"]:
        if (up / name).exists():
            shutil.copy2(up / name, common / "upstream" / name)
    manifest = {"source": baseSha, "upstream": upSha, "davisArchiveSha256": shaFile(dPath),
                "styles": [{"id": f"s{i:02d}", "source": n, "split": "development" if i < 3 else "heldout-style"} for i, n in enumerate(selected)],
                "frames": frameList, "sha256": {}}
    (common / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Input selection prepared before any new model output was inspected.")

def cpuScan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, oflex=True, *args, **kwargs):
    import torch
    b, k, n, length = B.shape
    channels = u.shape[1] // k
    dtype = u.dtype
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)
    u = u.float().reshape(b, k, channels, length)
    delta = delta.float().reshape(b, k, channels, length)
    A = A.float().reshape(k, channels, n)
    B, C = B.float(), C.float()
    x = torch.zeros((b, k, channels, n), dtype=torch.float32, device=u.device)
    ys = []
    for t in range(length):
        d = delta[..., t, None]
        x = torch.exp(d * A[None]) * x + d * B[:, :, None, :, t] * u[..., t, None]
        ys.append((x * C[:, :, None, :, t]).sum(-1))
    y = torch.stack(ys, -1).reshape(b, k * channels, length)
    if D is not None:
        y = y + u.reshape(b, k * channels, length) * D[None, :, None]
    return y if oflex else y.to(dtype)

def checkScan():
    import torch
    from ARCHI import selective_scan_torch as scan
    torch.manual_seed(741)
    rows = []
    for length in [7, 97]:
        u = torch.randn(2, 12, length)
        d = torch.randn_like(u)
        A = -torch.rand(12, 5) * 2
        B = torch.randn(2, 4, 5, length)
        C = torch.randn_like(B)
        D = torch.randn(12)
        bias = torch.randn(12)
        y = scan.selective_scan_fn(u, d, A, B, C, D=D, delta_bias=bias)
        z = cpuScan(u, d, A, B, C, D=D, delta_bias=bias)
        err = float((y - z).abs().max())
        torch.testing.assert_close(y, z, atol=2e-5, rtol=2e-5)
        rows.append({"length": length, "maxAbs": err})
    return rows

def run():
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.transforms import functional as tf
    assert torch.version.cuda is None and not torch.cuda.is_available()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    env = {"torch": torch.__version__, "torchCuda": torch.version.cuda, "device": "cpu", "threads": torch.get_num_threads(), "source": ref}
    if phase == "infer" and (200 <= slot < 208 or 150 <= slot < 178):
        from cpu_metrics import runMetrics
        runMetrics(root, common, out)
        (out / "environment.json").write_text(json.dumps(env, indent=2))
        return
    if phase == "infer" and 100 <= slot < 105:
        from cpu_temporal import runTemporal
        runTemporal(root, common, out, slot)
        (out / "environment.json").write_text(json.dumps(env, indent=2))
        return
    if phase == "prepare":
        cp = common / "weights" / "SaMam_patchsize_x8.ckpt"
        ckpt = torch.load(cp, map_location="cpu", weights_only=False)
        hyper = {k: v for k, v in dict(ckpt.get("hyper_parameters", {})).items() if isinstance(v, (int, float, str, bool))}
        torch.save({"state_dict": ckpt["state_dict"], "hyper_parameters": hyper, "global_step": ckpt.get("global_step")}, cp)
        manifest = json.loads((common / "manifest.json").read_text())
        manifest["preparedBy"] = env
        manifest["sha256"] = {p.relative_to(common).as_posix(): shaFile(p) for p in sorted(common.rglob("*")) if p.is_file() and p.name != "manifest.json"}
        (common / "manifest.json").write_text(json.dumps(manifest, indent=2))
        shutil.copy2(common / "manifest.json", out / "input-manifest.json")
        with zipfile.ZipFile(root / "share" / "common.zip", "w", zipfile.ZIP_STORED) as z:
            for p in sorted(common.rglob("*")):
                if p.is_file():
                    item = zipfile.ZipInfo(p.relative_to(common).as_posix(), date_time=(2026, 9, 30, 0, 0, 0))
                    z.writestr(item, p.read_bytes())
        (out / "prepare.json").write_text(json.dumps({"environment": env, "bundleSha256": shaFile(root / "share" / "common.zip"), "bundleBytes": (root / "share" / "common.zip").stat().st_size}, indent=2))
        return
    sys.path[:0] = [str(common / "upstream"), str(common / "code")]
    check = checkScan()
    rawScan = phase == "probe" and slot == 1
    if not rawScan:
        from ARCHI import selective_scan_torch as scan
        scan.selective_scan_fn = cpuScan
    from style_models import SamamModel
    t0 = time.perf_counter()
    model = SamamModel(common / "upstream", str(common / "weights" / "SaMam_patchsize_x8.ckpt"), torch.device("cpu"), use_cuda_scan=False)
    if phase == "probe":
        seq, frame, styleId = "cows", 0, "s00"
        transforms = ["id"] if rawScan else ["id", "h", "v", "hv"]
    else:
        cases = [("cows", 0, "s00"), ("cows", 15, "s00"), ("dog", 29, "s00"), ("camel", 0, "s00"),
                 ("cows", 0, "s01"), ("cows", 0, "s02"), ("blackswan", 20, "s00"), ("kite-surf", 5, "s00")]
        padCases = [("cows", 0, "s00"), ("cows", 15, "s00"), ("dog", 29, "s00"), ("camel", 0, "s00"),
                    ("cows", 0, "s01"), ("cows", 0, "s02")]
        if slot < 14:
            seq, frame, styleId = cases[slot] if slot < 8 else padCases[slot - 8]
            transforms = ["id", "h", "v", "hv"] if slot < 8 else ["id", "reflect32", "reflect64", "reflect128", "replicate64", "constant64"]
        else:
            manifest = json.loads((common / "manifest.json").read_text())
            seqs = list(dict.fromkeys(f["sequence"] for f in manifest["frames"] if f["split"] == "heldout-content"))
            held = [(seq, 0, "s00") for seq in seqs]
            held += [(seqs[(i - 3 + offset) % 4], 0, f"s{i:02d}") for i in range(3, 15) for offset in [0, 2]]
            assert len(held) == 28 and 14 <= slot < 42
            seq, frame, styleId = held[slot - 14]
            transforms = ["id", "h", "v", "hv", "reflect64"]
            (out / "heldout-assignment.json").write_text(json.dumps(held, indent=2))
    img = Image.open(common / "frames" / seq / f"{frame:05d}.jpg").convert("RGB")
    width = max(8, int(round(img.width * 480 / img.height / 8)) * 8)
    c = tf.to_tensor(tf.resize(img, [480, width], antialias=True))[None]
    sImg = Image.open(common / "styles" / (styleId + ".jpg")).convert("RGB")
    s = tf.to_tensor(tf.center_crop(tf.resize(sImg, 512, antialias=True), 512))[None]
    def save(t, name):
        a = (t[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
        Image.fromarray(a).save(out / name)
    save(c, "input.png")
    save(s, "style.png")
    t1 = time.perf_counter()
    model.set_style(s)
    styleSec = time.perf_counter() - t1
    rows = []
    for key in transforms:
        pad = re.fullmatch(r"(reflect|replicate|constant)(\d+)", key)
        dims = [a for a, flag in [(-2, "v"), (-1, "h")] if flag in key] if not pad else []
        if pad:
            pixels = int(pad[2])
            x = torch.nn.functional.pad(c, (pixels,) * 4, mode=pad[1])
        else:
            x = torch.flip(c, dims) if dims else c
        t1 = time.perf_counter()
        y = model.stylize(x)
        sec = time.perf_counter() - t1
        assert torch.isfinite(y).all()
        save(y, key + "_raw.png")
        if pad:
            aligned = y[..., pixels:-pixels, pixels:-pixels]
        else:
            aligned = torch.flip(y, dims) if dims else y
        save(aligned, key + "_aligned.png")
        np.save(out / (key + "_aligned.npy"), aligned[0].numpy(), allow_pickle=False)
        rows.append({"transform": key, "seconds": sec, "inferenceShape": list(x.shape), "min": float(y.min()), "max": float(y.max()), "mean": float(y.mean())})
        (out / "partial.json").write_text(json.dumps(rows, indent=2))
    result = {"environment": env, "scan": "upstream-sequential" if rawScan else "memory-bounded-sequential", "scanUnitParity": check,
              "load": model.load_report, "sequence": seq, "frame": frame, "style": styleId, "shape": list(c.shape),
              "styleSeconds": styleSec, "totalSeconds": time.perf_counter() - t0, "rows": rows,
              "inputManifestSha256": shaFile(common / "manifest.json")}
    (out / "result.json").write_text(json.dumps(result, indent=2))
    if phase == "infer" and 14 <= slot < 42:
        from cpu_metrics import runMetrics
        runMetrics(root, common, out, new=True)

def publish():
    privateRepo()
    meta = getJson("")
    destTag = tag if phase == "prepare" else "cpu-leakage-results-20260930-v1"
    target = urllib.parse.quote(destTag, safe="")
    try:
        rel = getJson("releases/tags/" + target)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        try:
            with api("releases", {"tag_name": destTag, "target_commitish": ref, "name": "Private CPU study files", "body": "Private CPU-only experiment files. No GPU jobs are created.", "prerelease": True}) as f:
                rel = json.load(f)
        except urllib.error.HTTPError as err:
            if err.code != 422:
                raise
            time.sleep(2)
            rel = getJson("releases/tags/" + target)
    assert rel["tag_name"] == destTag
    if phase == "prepare":
        p = root / "share" / "common.zip"
    else:
        name = f"{phase}-{slot}-{ref[:7]}-{os.environ.get('GITHUB_RUN_ID', 'local')}-{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}.zip"
        p = root / "share" / name
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
            for item in sorted(out.rglob("*")):
                if item.is_file() and not item.is_symlink():
                    z.write(item, item.relative_to(out).as_posix())
    old = [a for a in rel["assets"] if a["name"] == p.name]
    if old:
        assert old[0].get("digest") == "sha256:" + shaFile(p), "Existing inputs differ; refusing overwrite"
    else:
        url = rel["upload_url"].split("{")[0] + "?name=" + urllib.parse.quote(p.name)
        with api(url, p.read_bytes(), method="POST") as f:
            a = json.load(f)
        assert a["size"] == p.stat().st_size
    (out / "published.json").write_text(json.dumps({"tag": destTag, "sha256": shaFile(p), "private": meta["private"]}, indent=2))

if __name__ == "__main__":
    if phase not in {"prepare", "probe", "infer"} or not 0 <= slot < 256:
        raise RuntimeError("Invalid task")
    for p in [out, root / "share"]:
        p.mkdir(parents=True, exist_ok=True)
    {"fetch": fetch, "run": run, "publish": publish}[sys.argv[1]]()