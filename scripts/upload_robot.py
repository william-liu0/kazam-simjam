#!/usr/bin/env python3
"""Generate the Kazam mower and upload it as the Viam File (archive package) kazam-mower-urdf.

    python3 scripts/upload_robot.py --org-id <your org id> --version 0.0.2
    python3 scripts/upload_robot.py --org-id <your org id> --version 0.0.2 --dry-run

It runs scripts/gen_mower.py into a temporary folder outside the repo, packs kazam_mower.urdf and
meshes/*.obj at the root of a .tar.gz, and runs:

    viam packages upload --org-id <org> --name kazam-mower-urdf --version <version> --type archive --path <tar>

Then it prints the "packages" entry to paste into the machine config. Each version can be
uploaded once, so use a new version every time. Needs uv and the viam CLI (run `viam login` first).
--dry-run does everything except the upload.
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
GEN = ROOT / "scripts" / "gen_mower.py"
NAME = "kazam-mower-urdf"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--org-id", required=True, help="the organisation that will own the File")
    ap.add_argument("--version", required=True, help="the File version, for example 0.0.2")
    ap.add_argument("--size", choices=["xl", "m60"], default="xl")
    ap.add_argument("--dry-run", action="store_true", help="build the archive but do not upload it")
    args = ap.parse_args()

    if not shutil.which("uv"):
        sys.exit("uv is not installed: https://docs.astral.sh/uv/")
    if not args.dry_run and not shutil.which("viam"):
        sys.exit("the viam CLI is not installed: https://docs.viam.com/cli/overview/#install")

    work = Path(tempfile.mkdtemp(prefix="kazam-upload-"))
    out = work / "robot"
    gen = ["uv", "run", "--with", "numpy", "--with", "trimesh", "python", str(GEN),
           "--size", args.size, "--out", str(out), "--build-stamp", args.version, "--no-preview"]
    print("Generating:", " ".join(gen))
    subprocess.run(gen, check=True, stdout=subprocess.DEVNULL)

    urdf = out / "kazam_mower.urdf"
    meshes = sorted((out / "meshes").glob("*.obj"))
    if not urdf.exists() or not meshes:
        sys.exit(f"gen_mower.py did not write kazam_mower.urdf and meshes/*.obj into {out}")

    tar_path = work / f"{NAME}-{args.version}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(urdf, arcname="kazam_mower.urdf")
        for m in meshes:
            tar.add(m, arcname=f"meshes/{m.name}")
    with tarfile.open(tar_path) as tar:
        print("Archive:", tar_path)
        for n in tar.getnames():
            print("   ", n)

    upload = ["viam", "packages", "upload", "--org-id", args.org_id, "--name", NAME,
              "--version", args.version, "--type", "archive", "--path", str(tar_path)]
    if args.dry_run:
        print("Dry run, not uploading. Would run:", " ".join(upload))
    else:
        print("Uploading:", " ".join(upload))
        subprocess.run(upload, check=True)

    entry = {"name": NAME, "package": f"{args.org_id}/{NAME}", "type": "archive", "version": args.version}
    print('\nPut this in the "packages" list of the machine config (replace the old kazam-mower-urdf entry):')
    print(json.dumps(entry, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
