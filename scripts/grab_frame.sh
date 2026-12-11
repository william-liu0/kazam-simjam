#!/bin/bash
# One frame from a camera on a Viam machine part, saved as an image file. Needs the viam CLI (viam login).
#
#   scripts/grab_frame.sh <part id> <camera name> <output file without extension>
#   scripts/grab_frame.sh 725a5b9a-... chase-cam /tmp/chase      # writes /tmp/chase.jpg
#
# Cameras of this entry: scene-cam (overview), chase-cam (behind the mower), hero-cam (by the sidewalk),
# eye-left and eye-right (what the mower sees).
set -euo pipefail
if [ $# -ne 3 ]; then
  sed -n 2,8p "$0"
  exit 2
fi
PART=$1
CAMERA=$2
OUT=$3
viam machines part run --part="$PART" --method='viam.component.camera.v1.CameraService.GetImages' \
  --data="{\"name\":\"$CAMERA\"}" > "$OUT.reply" 2> "$OUT.err" || { cat "$OUT.err"; exit 1; }
python3 - "$OUT" <<'PY'
import base64
import json
import os
import sys

stem = sys.argv[1]
reply = json.load(open(stem + ".reply"))
images = reply.get("images") or []
if not images:
    sys.exit(f"no image in the reply: {str(reply)[:200]}")
data = base64.b64decode(images[0]["image"])
ext = "png" if data[:4] == b"\x89PNG" else "jpg"
open(f"{stem}.{ext}", "wb").write(data)
for leftover in (stem + ".reply", stem + ".err"):
    os.remove(leftover)
print(f"{stem}.{ext}", len(data), "bytes")
PY
