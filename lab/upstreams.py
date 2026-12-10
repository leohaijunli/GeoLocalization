"""Stage pinned upstream matchers; this command alone requires the network."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
from pathlib import Path
from urllib.request import Request, urlopen


XFEAT = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
LIGHTGLUE = "5a650c444718caffc2669dc0094cde908f42dd73"
RAW = "https://raw.githubusercontent.com/"
LIGHTGLUE_SIFT_SHA256 = "5b52b8d9982d43532dc042606b346bb9594c9f5a4bd6f64362c63866287b4ac0"

FILES = [
    ("xfeat", f"{RAW}verlab/accelerated_features/{XFEAT}/", "LICENSE", 11357, "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64"),
    ("xfeat", f"{RAW}verlab/accelerated_features/{XFEAT}/", "modules/__init__.py", 140, "a730bea8a7928ea490d96982e77cab7c6abccebf"),
    ("xfeat", f"{RAW}verlab/accelerated_features/{XFEAT}/", "modules/xfeat.py", 13472, "ce6c512d10d1e060e2264ba71725f81a3d31f0d4"),
    ("xfeat", f"{RAW}verlab/accelerated_features/{XFEAT}/", "modules/model.py", 4542, "57539fd35f881348b6bf9887738c7b56a6cbea4f"),
    ("xfeat", f"{RAW}verlab/accelerated_features/{XFEAT}/", "modules/interpolator.py", 1175, "699c1b88ffff56ccf364480282adeca8bc732a2a"),
    ("xfeat", f"{RAW}verlab/accelerated_features/{XFEAT}/", "weights/xfeat.pt", 6247949, "9da942e9c7406b8add3746bf98d4b1840233cd92"),
    ("lightglue", f"{RAW}cvg/LightGlue/{LIGHTGLUE}/", "LICENSE", 11340, "38a27f882c671ba9f15b35ec13ca7c0c296efe50"),
    ("lightglue", f"{RAW}cvg/LightGlue/{LIGHTGLUE}/", "lightglue/lightglue.py", 26417, "485833515eb0a80866b3d078d3e43d39ddcd84ae"),
    ("lightglue", f"{RAW}cvg/LightGlue/{LIGHTGLUE}/", "lightglue/sift.py", 8431, "b3c9775ae875c579aea12e8aa757d1a49e27bc59"),
    ("lightglue", f"{RAW}cvg/LightGlue/{LIGHTGLUE}/", "lightglue/utils.py", 6266, "d6cff01c25e1cd656218a5f67ccc0f5c31bbf180"),
    # The GitHub release asset isn't a git blob; its published length and recorded digest are checked separately.
    ("lightglue", "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth",
     "lightglue/weights/sift_lightglue.pth", 47632573, None),
]


def verify(data, path, size, blob):
    if len(data) != size or (blob and sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob):
        raise ValueError(f"Upstream file could not be verified: {path}")
    digest = sha256(data).hexdigest()
    if blob is None and (not data.startswith(b"PK\x03\x04") or digest != LIGHTGLUE_SIFT_SHA256):
        raise ValueError(f"Unexpected checkpoint digest: {path}")
    return digest


def verify_local(cache):
    for name, _, path, size, blob in FILES:
        verify((cache / name / path).read_bytes(), path, size, blob)


def stage(cache):
    def one(entry):
        name, base, path, size, blob = entry
        file = cache / name / path
        if file.exists():
            digest = verify(file.read_bytes(), path, size, blob)
        else:
            url = base + path if base.endswith("/") else base
            req = Request(url, headers={"User-Agent": "TrailFix-Matcher-Lab/0.1"})
            with urlopen(req, timeout=60) as response:
                data = response.read(size + 1)
            digest = verify(data, path, size, blob)
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("xb") as output:
                output.write(data)
        return f"{name}/{path}: sha256={digest}"

    with ThreadPoolExecutor(max_workers=5) as workers:
        for record in workers.map(one, FILES):
            print(record, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Dedicated directory for upstream code and model files")
    stage(parser.parse_args().cache)
