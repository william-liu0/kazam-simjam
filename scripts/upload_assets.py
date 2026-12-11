#!/usr/bin/env python3
"""Build the Kazam estate assets and upload them as the Viam File (archive package) kazam-estate-assets.

    python3 scripts/upload_assets.py --org-id <your org id> --version 0.0.1
    python3 scripts/upload_assets.py --org-id <your org id> --version 0.0.1 --dry-run
    python3 scripts/upload_assets.py --org-id <org> --version 0.0.1 --dry-run --skip-build --allow-partial

Unless --skip-build is given it runs

    uv run --with numpy python scripts/build_assets.py --out <assets-dir>

(or, if build_assets.py does not exist, every scripts/assets/gen_*.py that has a __main__ block,
each with --out <assets-dir>). It then packs every .usda and .png in the assets directory, plus
manifest.json if present, FLAT at the root of a .tar.gz written to a temporary folder outside the
repo, and runs:

    viam packages upload --org-id <org> --name kazam-estate-assets --version <version> --type archive --path <tar>

Isaac props then reference the files as "${packages.archive.kazam-estate-assets}/<file>.usda".
It refuses to upload when estate.usda or the grass_tile_*.usda files are missing, unless
--allow-partial is given. Each version can be uploaded once, so use a new version every time.
Needs uv and the viam CLI (run `viam login` first). --dry-run does everything except the upload.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "scripts" / "build_assets.py"
GEN_DIR = ROOT / "scripts" / "assets"
NAME = "kazam-estate-assets"
DEFAULT_ASSETS = ROOT / "build" / "estate-assets"


def human(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def build(assets: Path) -> None:
    """Generate the assets into `assets` with build_assets.py, or each gen_*.py as a fallback."""
    assets.mkdir(parents=True, exist_ok=True)
    if BUILD.exists():
        cmd = ["uv", "run", "--with", "numpy", "python", str(BUILD), "--out", str(assets)]
        print("Building:", " ".join(cmd))
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print(f"WARNING: {BUILD.name} exited with an error; checking what it wrote", file=sys.stderr)
        return
    gens = [g for g in sorted(GEN_DIR.glob("gen_*.py"))
            if "__main__" in g.read_text(encoding="utf-8", errors="replace")
            and "--out" in g.read_text(encoding="utf-8", errors="replace")]
    if not gens:
        sys.exit(f"neither {BUILD} nor any {GEN_DIR}/gen_*.py with a __main__ and --out was found")
    print(f"{BUILD.name} not found, running {len(gens)} generator(s) one by one")
    failed = []
    for g in gens:
        cmd = ["uv", "run", "--with", "numpy", "python", str(g), "--out", str(assets)]
        print("   ", " ".join(cmd))
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(g.name)
    if failed:
        print("WARNING: these generators failed:", ", ".join(failed), file=sys.stderr)


def collect(assets: Path) -> list[Path]:
    """Every .usda and .png directly in `assets`, plus manifest.json.

    The USD files reference each other and their textures by bare file name, so only the top level
    is packed; subfolders (previews and the like) are skipped and reported."""
    files = sorted(p for p in assets.iterdir()
                   if p.is_file() and p.suffix in (".usda", ".png"))
    manifest = assets / "manifest.json"
    if manifest.is_file():
        files.append(manifest)
    skipped = [p for p in assets.rglob("*")
               if p.is_file() and p.parent != assets and p.suffix in (".usda", ".png")]
    if skipped:
        dirs = sorted({str(p.parent.relative_to(assets)) for p in skipped})
        print(f"Not packing {len(skipped)} file(s) in subfolders: {', '.join(dirs)}")
    return files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--org-id", required=True, help="the organisation that will own the File")
    ap.add_argument("--version", required=True, help="the File version, for example 0.0.1")
    ap.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS,
                    help=f"where the generated assets live (default {DEFAULT_ASSETS.relative_to(ROOT)})")
    ap.add_argument("--skip-build", action="store_true", help="pack the assets already in --assets-dir")
    ap.add_argument("--allow-partial", action="store_true",
                    help="upload even if estate.usda or the grass tiles are missing")
    ap.add_argument("--dry-run", action="store_true", help="build the archive but do not upload it")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the child processes'

    assets = args.assets_dir if args.assets_dir.is_absolute() else (Path.cwd() / args.assets_dir)
    assets = assets.resolve()

    if not args.skip_build and not shutil.which("uv"):
        sys.exit("uv is not installed: https://docs.astral.sh/uv/")
    if not args.dry_run and not shutil.which("viam"):
        sys.exit("the viam CLI is not installed: https://docs.viam.com/cli/overview/#install")

    if not args.skip_build:
        build(assets)
    if not assets.is_dir():
        sys.exit(f"assets directory {assets} does not exist (run without --skip-build)")

    files = collect(assets)
    names = {p.name for p in files}
    tiles = sorted(n for n in names if n.startswith("grass_tile_") and n.endswith(".usda"))
    problems = []
    if "estate.usda" not in names:
        problems.append("estate.usda is missing")
    if not tiles:
        problems.append("no grass_tile_*.usda files")
    if not files:
        sys.exit(f"no .usda or .png files in {assets}")

    work = Path(tempfile.mkdtemp(prefix="kazam-estate-upload-"))
    tar_path = work / f"{NAME}-{args.version}.tar.gz"
    total = 0
    print(f"\nPacking {len(files)} files from {assets} (flat):")
    with tarfile.open(tar_path, "w:gz") as tar:
        for p in files:
            size = p.stat().st_size
            total += size
            print(f"    {human(size):>10}  {p.name}")
            tar.add(p, arcname=p.name)
    usda = sum(1 for n in names if n.endswith(".usda"))
    png = sum(1 for n in names if n.endswith(".png"))
    print(f"Total: {len(files)} files ({usda} .usda, {png} .png, {len(tiles)} grass tiles), "
          f"{human(total)} uncompressed, {human(tar_path.stat().st_size)} compressed")
    print("Archive:", tar_path)

    if problems:
        msg = "; ".join(problems)
        if args.allow_partial:
            print(f"WARNING: partial asset set ({msg}); continuing because --allow-partial was given",
                  file=sys.stderr)
        else:
            sys.exit(f"refusing to upload: {msg}. Build the full set or pass --allow-partial.")

    upload = ["viam", "packages", "upload", "--org-id", args.org_id, "--name", NAME,
              "--version", args.version, "--type", "archive", "--path", str(tar_path)]
    if args.dry_run:
        print("Dry run, not uploading. Would run:", " ".join(upload))
    else:
        print("Uploading:", " ".join(upload))
        subprocess.run(upload, check=True)

    entry = {"name": NAME, "package": f"{args.org_id}/{NAME}", "type": "archive", "version": args.version}
    print(f'\nPut this in the "packages" list of the machine config (replace any old {NAME} entry):')
    print(json.dumps(entry, indent=2))
    print('Props then use "usd_path": "${packages.archive.' + NAME + '}/<file>.usda"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
