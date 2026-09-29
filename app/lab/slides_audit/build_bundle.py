#!/usr/bin/env python3
"""Build slides_bundle_v<N>.zip: paper/slides at a given commit (verified blob-by-blob against the GitHub tree listing)
plus the five mp4 clips that are not committed, a BUNDLE_README.md and a SHA256SUMS at the zip root.

usage: build_bundle.py <tree.json> <sha7> <out.zip> <readme.md>
  tree.json = get_repository_tree(recursive, path_filter=paper/slides) saved as JSON (entries with path/type/sha)
Every file of paper/slides that is in the tree must hash (git blob sha1) to the listed sha; files present locally but
not in the tree are allowed only when they are in EXTRA (the mp4 clips), anything else aborts.
"""
import hashlib, json, os, sys, zipfile, time

EXTRA = {"media/01_title.mp4", "media/03_scan.mp4", "media/06_chain.mp4",
         "media/typical_dog_naive_art_primitivism_grid.mp4", "media/exception_cows_rococo_grid.mp4"}
STORED = (".mp4",)

def blob_sha(path):
    data = open(path, "rb").read()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

def main(tree_json, sha7, out_zip, readme_md):
    root = "paper/slides"
    tree = {e["path"][len(root) + 1:]: e["sha"] for e in json.load(open(tree_json))["tree"] if e["type"] == "blob"}
    local = sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs if "__pycache__" not in d)
    bad = [p for p in local if p in tree and blob_sha(os.path.join(root, p)) != tree[p]]
    unknown = [p for p in local if p not in tree and p not in EXTRA]
    missing = [p for p in tree if p not in local]
    if bad or unknown or missing:
        sys.exit(f"refusing to build: changed {bad} unknown {unknown} missing {missing}")
    sums = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(readme_md, "BUNDLE_README.md")
        sums.append((hashlib.sha256(open(readme_md, "rb").read()).hexdigest(), "BUNDLE_README.md"))
        for p in local:
            src = os.path.join(root, p)
            comp = zipfile.ZIP_STORED if p.endswith(STORED) else zipfile.ZIP_DEFLATED
            z.write(src, "slides/" + p, compress_type=comp)
            sums.append((hashlib.sha256(open(src, "rb").read()).hexdigest(), "slides/" + p))
        text = "".join(f"{h}  {n}\n" for h, n in sums)
        z.writestr(zipfile.ZipInfo("SHA256SUMS", date_time=time.localtime()[:6]), text)
    size = os.path.getsize(out_zip)
    print(json.dumps({"zip": out_zip, "bytes": size, "sha256": hashlib.sha256(open(out_zip, "rb").read()).hexdigest(),
                      "files": len(local) + 2, "tree_blobs": len(tree), "extra": sorted(p for p in local if p in EXTRA), "commit": sha7}))

if __name__ == "__main__":
    main(*sys.argv[1:5])
