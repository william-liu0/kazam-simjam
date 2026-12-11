#!/usr/bin/env python3
"""Generate every Kazam estate asset (USD ASCII + PNG textures) into one flat directory.

    uv run --with numpy python scripts/build_assets.py                    # all generators -> build/estate-assets
    uv run --with numpy python scripts/build_assets.py --only grass --only zz_estate
    uv run --with numpy python scripts/build_assets.py --out /some/dir --preview
    uv run --with numpy python scripts/build_assets.py --no-validate      # skip usdchecker

Every scripts/assets/gen_*.py is imported in sorted file-name order and its build(out_dir) (or generate(out_dir))
is called; it writes its files into out_dir and returns a manifest entry, a dict whose "files" lists what it
wrote. gen_zz_estate.py sorts last on purpose: it composes estate.usda from what the others wrote, and reads
the bounding boxes in manifest.json, which is rewritten after every generator.

manifest.json: {"package", "asset_version", "generators": {"gen_grass": <entry>, ...}, "files": [...]}. With
--only, the entries of the generators that did not run are kept from the previous manifest.

Each .usda a generator lists is checked with /usr/bin/usdchecker when that tool exists. Outside Omniverse it
cannot resolve OmniPBR.mdl, so a failure whose only errors mention OmniPBR or mdl is reported as a note, not an
error. --preview renders build/estate-assets/preview/*.png of the estate with /usr/bin/usdrecord (preview/ is a
subfolder, so scripts/upload_assets.py does not pack it).

Exit status 1 when any generator fails or raises, lists a file it did not write, or a file fails validation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = ROOT / "scripts" / "assets"
DEFAULT_OUT = ROOT / "build" / "estate-assets"
USDCHECKER = Path("/usr/bin/usdchecker")
USDRECORD = Path("/usr/bin/usdrecord")
ESTATE_GEN = "gen_zz_estate"
# An error line that mentions one of these is the known OmniPBR / MDL false alarm outside Omniverse.
_MDL_RE = re.compile(r"omnipbr|\bmdl\b", re.IGNORECASE)

for _p in (ROOT / "src", ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def discover() -> list[Path]:
    return sorted(GEN_DIR.glob("gen_*.py"))


def select(gens: list[Path], only: list[str] | None) -> list[Path]:
    """--only accepts grass, gen_grass or gen_grass.py; unknown names are an error."""
    if not only:
        return gens
    by_key = {}
    for g in gens:
        by_key[g.stem] = g
        by_key[g.stem[len("gen_"):]] = g
        by_key[g.name] = g
    unknown = [n for n in only if n not in by_key]
    if unknown:
        raise SystemExit(f"--only: no generator named {', '.join(unknown)} "
                         f"(have: {', '.join(g.stem[4:] for g in gens)})")
    wanted = {by_key[n] for n in only}
    return [g for g in gens if g in wanted]


def load(path: Path):
    """Import a generator by file path. It is registered in sys.modules first: dataclasses need that."""
    name = f"kazam_assets_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def _jsonable(o):
    if hasattr(o, "item"):          # numpy scalars
        return o.item()
    if hasattr(o, "tolist"):        # numpy arrays
        return o.tolist()
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def read_manifest(out: Path) -> dict:
    path = out / "manifest.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
    except Exception:
        return {}
    return data if isinstance(data, dict) and isinstance(data.get("generators"), dict) else {}


def write_manifest(out: Path, generators: dict) -> None:
    try:
        from kazam import estate
        package, version = estate.ASSET_PACKAGE, estate.ASSET_VERSION
    except Exception:  # pragma: no cover - estate.py being edited
        package, version = "kazam-estate-assets", None
    files = sorted(p.name for p in out.iterdir() if p.is_file() and p.suffix in (".usda", ".png"))
    data = {"package": package, "asset_version": version, "generators": generators, "files": files}
    tmp = out / "manifest.json.tmp"
    tmp.write_text(json.dumps(data, indent=1, default=_jsonable) + "\n")
    tmp.replace(out / "manifest.json")


def run_generator(path: Path, out: Path) -> tuple[dict | None, str | None]:
    """(entry, error). Any exception or SystemExit from the generator is an error, not a crash."""
    try:
        mod = load(path)
        fn = getattr(mod, "build", None) or getattr(mod, "generate", None)
        if not callable(fn):
            return None, "has no build(out_dir) or generate(out_dir)"
        entry = fn(out)
    except SystemExit as exc:
        return None, f"exited ({exc.code})"
    except KeyboardInterrupt:
        raise
    except BaseException:
        return None, "raised:\n" + traceback.format_exc(limit=6)
    if entry is None:
        entry = {}
    if not isinstance(entry, dict):
        return None, f"returned {type(entry).__name__}, not a dict manifest entry"
    files = entry.get("files")
    if files is None:
        entry["files"] = files = []
    if not isinstance(files, (list, tuple)):
        return {**entry, "files": []}, "returned a 'files' entry that is not a list"
    missing = [f for f in files if not (out / str(f)).is_file()]
    if missing:
        return entry, f"lists files it did not write: {', '.join(map(str, missing))}"
    if not files:
        print(f"    note: {path.name} returned no files")
    return entry, None


def check_usd(path: Path) -> tuple[str, str]:
    """('ok' | 'note' | 'error', message) from usdchecker."""
    try:
        done = subprocess.run([str(USDCHECKER), str(path)], capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return "error", "usdchecker timed out"
    if done.returncode == 0:
        return "ok", ""
    text = (done.stdout or "") + (done.stderr or "")
    errors = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(("Error", "ERROR"))]
    if errors and all(_MDL_RE.search(e) for e in errors):
        return "note", f"{len(errors)} OmniPBR/MDL error(s), expected outside Omniverse"
    detail = errors or [ln.strip() for ln in text.splitlines() if ln.strip()][-5:]
    return "error", "\n        ".join(detail[:12]) or f"usdchecker exited {done.returncode}"


def validate(out: Path, files: list[str]) -> list[str]:
    """usdchecker every .usda in files; returns the failures."""
    usda = sorted({f for f in files if f.endswith(".usda")})
    if not usda:
        return []
    if not USDCHECKER.exists():
        print(f"\nnote: {USDCHECKER} not found, the .usda files were not validated")
        return []
    print(f"\nValidating {len(usda)} .usda file(s) with {USDCHECKER} ...")
    failures, notes = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = dict(zip(usda, pool.map(lambda f: check_usd(out / f), usda)))
    for f in usda:
        status, msg = results[f]
        if status == "error":
            failures.append(f"{f}: {msg}")
            print(f"    FAIL  {f}\n        {msg}")
        elif status == "note":
            notes.append(f)
    if notes:
        print(f"    note: OmniPBR.mdl / mdl sourceType unresolvable outside Omniverse (known false alarm) in: "
              f"{', '.join(notes)}")
    print(f"    {len(usda) - len(failures)}/{len(usda)} passed")
    return failures


def preview(out: Path) -> list[Path]:
    """Render the estate from its overview camera and from the config's fixed cameras with usdrecord."""
    if not USDRECORD.exists():
        print(f"note: {USDRECORD} not found, no preview")
        return []
    if not (out / "estate.usda").is_file():
        print("note: no estate.usda, no preview")
        return []
    mod = sys.modules.get(f"kazam_assets_{ESTATE_GEN}") or load(GEN_DIR / f"{ESTATE_GEN}.py")
    made = []
    try:
        cameras = mod.plan(out)[2]
        png = mod.render_preview(out, cameras)
        if png:
            made.append(Path(png))
    except Exception as exc:
        print(f"note: estate overview preview failed: {exc}")
    try:
        from kazam import estate
        cams = getattr(estate, "CAMERAS", {}) or {}
    except Exception:
        cams = {}
    for key, spec in cams.items():
        if not isinstance(spec, dict) or "position" not in spec or "target" not in spec:
            continue
        try:
            stage = mod.write_preview_stage(out, spec["position"], spec["target"], float(spec.get("fov_deg", 60.0)),
                                            name=f"cam_{key}")
            png = stage.with_suffix(".png")
            cmd = [str(USDRECORD), "--camera", "overview", "--imageWidth", "1280", "--complexity", "low",
                   str(stage), str(png)]
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
            if done.returncode == 0 and png.is_file():
                made.append(png)
            else:
                print(f"note: usdrecord failed for {key}: {(done.stderr or done.stdout).strip()[-300:]}")
        except Exception as exc:
            print(f"note: preview for camera {key} failed: {exc}")
    return made


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory (default build/estate-assets)")
    ap.add_argument("--only", action="append", metavar="NAME",
                    help="run only this generator (grass, gen_grass or gen_grass.py); repeatable")
    ap.add_argument("--no-validate", action="store_true", help="skip usdchecker")
    ap.add_argument("--preview", action="store_true", help="render preview/*.png of the estate with usdrecord")
    ap.add_argument("--list", action="store_true", help="list the generators and exit")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(line_buffering=True)

    gens = discover()
    if args.list:
        print("\n".join(g.name for g in gens))
        return 0
    if not gens:
        print(f"no generators in {GEN_DIR}", file=sys.stderr)
        return 1
    chosen = select(gens, args.only)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    old = read_manifest(out)
    entries = dict(old.get("generators", {})) if args.only else {}
    failures: list[str] = []
    written: list[str] = []
    t_all = time.time()
    for g in chosen:
        print(f"[{g.stem}] building ...")
        t0 = time.time()
        entry, err = run_generator(g, out)
        dt = time.time() - t0
        if entry is not None:
            entries[g.stem] = entry
            written += [str(f) for f in entry.get("files", [])]
        if err:
            failures.append(f"{g.name} {err}")
            print(f"[{g.stem}] FAILED after {dt:.1f} s: {err}")
        else:
            print(f"[{g.stem}] {len(entry.get('files', []))} file(s) in {dt:.1f} s")
        try:
            write_manifest(out, entries)    # every step: gen_zz_estate reads the bounding boxes
        except Exception as exc:
            failures.append(f"manifest.json: {exc}")
    print(f"\n{len(chosen) - len([f for f in failures if not f.startswith('manifest')])}/{len(chosen)} generator(s) "
          f"ok, {len(set(written))} file(s) written in {time.time() - t_all:.1f} s to {out}")

    if not args.no_validate:
        failures += [f"validation: {v}" for v in validate(out, written)]
    if args.preview:
        for png in preview(out):
            print(f"preview: {png}")

    if failures:
        print(f"\nFAILED: {len(failures)} problem(s):", file=sys.stderr)
        for f in failures:
            print(f"  - {f.splitlines()[0]}", file=sys.stderr)
        return 1
    print("build_assets: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
