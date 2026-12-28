"""Preview or fetch selected research assets using Python 3.10+."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen
import zipfile

ASSETS = {
    "batvik-dem": ("K4224H.tif", "https://www.nic.funet.fi/index/geodata/mml/dem2m/2008_latest/K4/K42/K4224H.tif"),
    "batvik-ortho": ("K4224H.jp2", "https://www.nic.funet.fi/pub/sci/geo/geodata/mml/orto/normal_color_3067/mara_v_25000_50/2024/K42/02m/1/K4224H.jp2"),
    "batvik": ("batvik.zip", "https://www.dropbox.com/scl/fo/he8rq4ucgywmoha2y95zp/h?dl=1&rlkey=cwt7q9whl4koelo4raiaptlfg"),
    "batvik-loader": ("batvik-loader.zip", "https://codeload.github.com/mit-acl/Batvik-seasonal-dataset-loader/zip/refs/heads/main"),
    "geoid": ("de_bkg_gcg2016.tif", "https://cdn.proj.org/de_bkg_gcg2016.tif"),
}
GRID = "598f18324dea7f8e72421d18add7ac6228259adf91eeb335cc9c27d98484f7ac"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    checksum = target.with_name(target.name + ".sha256")
    if target.exists():
        if checksum.exists() and checksum.read_text().split()[0] == digest(target):
            print("Verified existing", target)
            return
        raise FileExistsError(f"Unverified file, choose another destination: {target}")
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        tmp = Path(work) / "download"
        with urlopen(url, timeout=90) as response, tmp.open("wb") as f:
            length = int(response.headers.get("Content-Length", 0))
            if length > shutil.disk_usage(work).free:
                raise OSError("Insufficient free space")
            shutil.copyfileobj(response, f, 1024 * 1024)
        if length and tmp.stat().st_size != length:
            raise ValueError("Incomplete response")
        sha = digest(tmp)
        if target.suffix == ".zip":
            with zipfile.ZipFile(tmp) as archive:
                if not archive.namelist() or archive.testzip() is not None:
                    raise ValueError("Invalid ZIP")
        elif target.name == "de_bkg_gcg2016.tif" and sha != GRID:
            raise ValueError("Unexpected GCG2016 digest")
        elif target.name.startswith("K4224H"):
            import rasterio
            with rasterio.open(tmp) as src:
                if not src.crs or src.crs.to_epsg() != 3067 or src.count < (3 if target.suffix == ".jp2" else 1):
                    raise ValueError("Unexpected map CRS or band count")
                src.read(1, window=((0, 16), (0, 16)))
                print(src.driver, src.crs, src.res, src.bounds)
        tmp.rename(target)
        checksum.write_text(f"{sha}  {target.name}\n", encoding="utf8")
        print("Saved", target, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="*", help="batvik batvik-loader batvik-dem batvik-ortho geoid ltc")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent/"downloads")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if not args.assets and args.fetch:
        parser.error("Select assets explicitly")
    if "ltc" in args.assets:
        if not args.manifest:
            parser.error("ltc requires --manifest inputs.json")
        url = json.loads(args.manifest.read_bytes())["camera"]["url"]
        u = urlsplit(url)
        if u.scheme != "https" or u.hostname != "ltc.cvg.cit.tum.de" or not u.path.endswith(".zip"):
            parser.error("Expected an official LTC camera archive")
        ASSETS["ltc"] = (Path(u.path).name, url)
    if set(args.assets) - ASSETS.keys():
        parser.error("Unknown asset, see --help")
    failed = []
    for key in args.assets or ASSETS:
        name, url = ASSETS[key]
        print(key, url, flush=True)
        if args.fetch:
            try:
                fetch(url, args.dest/name)
            except (OSError, ValueError, zipfile.BadZipFile, ImportError) as exc:
                print(key, exc)
                failed.append(key)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
