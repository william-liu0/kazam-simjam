#!/usr/bin/env python3
"""Build the Kazam estate assets and upload them as the Viam File (archive package) kazam-estate-assets.

    python3 scripts/upload_assets.py --org-id <your org id> --version 0.0.1
    python3 scripts/upload_assets.py --org-id <your org id> --version 0.0.1 --dry-run
    python3 scripts/upload_assets.py --org-id <org> --version 0.0.1 --dry-run --skip-build --allow-partial

Unless --skip-build is given it runs

    uv run --with numpy python scripts/build_assets.py --out <assets-dir>

and stops (exit 1) when any generator fails or a file fails validation. Then it checks the set:

  * every file the machine config references must be there: the usd_path of every prop that
    scripts/build_config.py writes, plus the two-in-one tool file (estate.TOOL_FILE);
  * every @./name@ reference inside every packed .usda must name a file in the assets directory
    (the only allowed unresolved reference is OmniPBR.mdl, which Omniverse brings itself).

A failed check stops the upload; --allow-partial downgrades the checks to warnings. It then packs
every .usda and .png in the assets directory, plus manifest.json if present, FLAT at the root of a
.tar.gz written to a temporary folder outside the repo, and runs:

    viam packages upload --org-id <org> --name kazam-estate-assets --version <version> --type archive --path <tar>

Isaac props then reference the files as "${packages.archive.kazam-estate-assets}/<file>.usda".
Each version can be uploaded once, so use a new version every time, then pin it with
`python3 scripts/build_config.py --assets-version <version> --org-id <org>`.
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
NAME = "kazam-estate-assets"
DEFAULT_ASSETS = ROOT / "build" / "estate-assets"

sys.path.insert(0, str(ROOT / "scripts"))
import build_config  # noqa: E402  (also puts src/ on sys.path)


def human(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def build(assets: Path) -> None:
    """Generate the assets into `assets` with scripts/build_assets.py; exit 1 if it fails."""
    if not BUILD.exists():
        sys.exit(f"{BUILD} is missing")
    assets.mkdir(parents=True, exist_ok=True)
    cmd = ["uv", "run", "--with", "numpy", "python", str(BUILD), "--out", str(assets)]
    print("Building:", " ".join(cmd))
    code = subprocess.run(cmd, cwd=ROOT).returncode
    if code != 0:
        sys.exit(f"{BUILD.name} failed (exit {code}): fix the generator(s) above; nothing was uploaded")


def required_files() -> list[str]:
    """Every asset file the default machine config references (props and the two-in-one tool)."""
    config = build_config.build()
    needed = set(build_config.referenced_files(config))
    tool = build_config.tool_file()
    if tool:
        needed.add(tool)
    return sorted(needed)


def check_set(assets: Path, files: list[Path]) -> list[str]:
    """Problems that would break the scene on the machine: missing config files, dangling references."""
    problems = []
    names = {p.name for p in files}
    for f in required_files():
        if f not in names:
            problems.append(f"{f} is referenced by the machine config but is not in {assets}")
    for name, ref in build_config.dangling_refs(assets, [n for n in names if n.endswith(".usda")]):
        problems.append(f"{name} references @{ref}@, which is not a file in {assets}")
    return problems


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
                    help="upload even if config files or referenced files are missing (warn instead)")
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
    tiles = sorted(n for n in names if n.startswith("grass_") and n.endswith(".usda"))
    if not files:
        sys.exit(f"no .usda or .png files in {assets}")
    problems = check_set(assets, files)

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
    print(f"Total: {len(files)} files ({usda} .usda, {png} .png, {len(tiles)} grass files), "
          f"{human(total)} uncompressed, {human(tar_path.stat().st_size)} compressed")
    print("Archive:", tar_path)

    if problems:
        tag = "WARNING" if args.allow_partial else "PROBLEM"
        for p in problems:
            print(f"{tag}: {p}", file=sys.stderr)
        if not args.allow_partial:
            sys.exit(f"refusing to upload: {len(problems)} problem(s) above. "
                     f"Build the full set or pass --allow-partial.")
        print(f"WARNING: continuing with an incomplete asset set because --allow-partial was given",
              file=sys.stderr)
    else:
        print(f"Checked: every file the machine config needs and every @./file@ reference is in the archive")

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
    print('Props then use "usd_path": "${packages.archive.' + NAME + '}/<file>.usda". Regenerate the config with:')
    print(f"    python3 scripts/build_config.py --assets-version {args.version} --org-id {args.org_id} --check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
