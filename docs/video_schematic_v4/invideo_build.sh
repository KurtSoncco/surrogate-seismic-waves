#!/usr/bin/env bash
# ==============================================================================
# SeisOperatorV3 (arch_version="v4") — Brand-New invideo Project (No Narration)
# ==============================================================================
# Verified CLI verbs:
#   invideo project new --title ... --json
#   invideo edit new <project-url> --name ... --width 1920 --height 1080 --json
#   invideo asset upload <project-url> <file> --wait --json
#   invideo edit show <edit-url> --json
#   invideo edit change <edit-url> --token <token> --operations @ops.json
#
# Purely visual 16:9 schematic — NO narration, NO AI generation, 0 credits spent.
# ==============================================================================

set -euo pipefail

INVIDEO="${INVIDEO:-$HOME/.local/bin/invideo}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATES_DIR="$SCRIPT_DIR/plates"
PROJECT_TITLE="${PROJECT_TITLE:-SeisOperatorV3 v4 Schematic (16:9 Visual)}"
EDIT_NAME="${EDIT_NAME:-v4 Spatial Variability Cut 1}"

echo "==> 1. Verifying invideo auth..."
"$INVIDEO" auth status

echo "==> 2. Using or creating 16:9 project: $PROJECT_TITLE"
if [[ -z "${PROJ_URL:-}" ]]; then
  PROJ_JSON=$("$INVIDEO" project new --title "$PROJECT_TITLE" --json)
  echo "$PROJ_JSON"
  PROJ_URL=$(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
def find_url(obj):
    if isinstance(obj, dict):
        for k in ("url", "project_url", "href"):
            if isinstance(obj.get(k), str) and obj[k].startswith("http"):
                return obj[k]
        for v in obj.values():
            r = find_url(v)
            if r: return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_url(v)
            if r: return r
    return ""
print(find_url(d))
' "$PROJ_JSON")
fi

if [[ -z "$PROJ_URL" ]]; then
  echo "ERROR: Could not extract project URL."
  exit 1
fi
echo "Project URL: $PROJ_URL"

echo "==> 3. Using or creating 1920x1080 (16:9) timeline edit..."
if [[ -z "${EDIT_URL:-}" ]]; then
  EDIT_JSON=$("$INVIDEO" edit new "$PROJ_URL" \
    --name "$EDIT_NAME" \
    --width 1920 \
    --height 1080 \
    --json)
  echo "$EDIT_JSON"
  EDIT_URL=$(python3 -c '
import json, sys
d = json.loads(sys.argv[1])
def find_url(obj):
    if isinstance(obj, dict):
        for k in ("url", "edit_url", "href"):
            if isinstance(obj.get(k), str) and obj[k].startswith("http"):
                return obj[k]
        for v in obj.values():
            r = find_url(v)
            if r: return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_url(v)
            if r: return r
    return ""
print(find_url(d))
' "$EDIT_JSON")
fi

if [[ -z "$EDIT_URL" ]]; then
  echo "ERROR: Could not extract edit URL."
  exit 1
fi
echo "Edit URL: $EDIT_URL"

echo "==> 4. Building 84.0s visual beat schedule..."
MANIFEST="$SCRIPT_DIR/timeline_manifest.json"
python3 - <<'PY' "$PLATES_DIR" "$MANIFEST"
import json, sys
from pathlib import Path

plates_dir = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])

# (scene_slug, n_beats, seconds_per_beat)
schedule = [
    ("s01_problem", 4, 3.0),          # 0:00-0:12 (12s)
    ("s02_pretrain_s0", 4, 3.0),      # 0:12-0:24 (12s)
    ("s03_invariants_gate", 4, 3.0),  # 0:24-0:36 (12s)
    ("s04_cno_v4_backbone", 4, 3.5),  # 0:36-0:50 (14s)
    ("s05_joint_xf_sheet", 4, 3.5),   # 0:50-1:04 (14s)
    ("s06_warped_readout", 4, 3.0),   # 1:04-1:16 (12s) <-- MODULAR A1-A4 SLOT
    ("s07_closing", 2, 4.0),          # 1:16-1:24 ( 8s)
]

items = []
t = 0.0
for slug, n_beats, sec in schedule:
    for b in range(1, n_beats + 1):
        fpath = plates_dir / f"{slug}_b{b:02d}.png"
        assert fpath.exists(), f"Missing {fpath}"
        items.append({
            "scene": slug,
            "beat": b,
            "file": str(fpath),
            "start_s": round(t, 3),
            "duration_s": sec,
        })
        t += sec

manifest_path.write_text(json.dumps({
    "aspect_ratio": "16:9",
    "narration": False,
    "duration_seconds": round(t, 3),
    "clips": items,
}, indent=2) + "\n")
print(f"Wrote {manifest_path} ({len(items)} plates, {t:.1f}s total)")
PY

echo "==> 5. Uploading all 26 plates to the edit bin (FREE)..."
ASSETS_JSON="$SCRIPT_DIR/uploaded_assets.json"
python3 - <<'PY' "$INVIDEO" "$EDIT_URL" "$MANIFEST" "$ASSETS_JSON"
import json, subprocess, sys
from pathlib import Path

invideo, edit_url, manifest_p, assets_p = sys.argv[1:5]
clips = json.loads(Path(manifest_p).read_text())["clips"]

uploaded = []
for idx, c in enumerate(clips, 1):
    f = c["file"]
    print(f"  [{idx:02d}/{len(clips)}] uploading {Path(f).name}...", flush=True)
    proc = subprocess.run(
        [invideo, "asset", "upload", edit_url, f, "--json"],
        stdout=subprocess.PIPE,
        stderr=None,  # stream stderr directly so any CLI error is visible
        text=True,
    )
    if proc.returncode != 0:
        print(f"\nUpload failed (exit {proc.returncode}). Checking 'invideo asset upload --help':", flush=True)
        subprocess.run([invideo, "asset", "upload", "--help"], check=False)
        sys.exit(proc.returncode)
    resp = json.loads(proc.stdout)
    # If upload returned a job/status URL, wait for it to finish
    job_url = resp.get("job_url") or resp.get("status_url")
    if isinstance(job_url, str) and job_url.startswith("http"):
        st = subprocess.run([invideo, "status", job_url, "--wait", "--json"], capture_output=True, text=True)
        if st.returncode == 0 and st.stdout.strip():
            resp = json.loads(st.stdout)
    uploaded.append({"clip": c, "response": resp})

Path(assets_p).write_text(json.dumps(uploaded, indent=2) + "\n")
print(f"Saved upload responses to {assets_p}")
PY

echo "==> 6. Reading timeline state_token & fps..."
SHOW_JSON=$("$INVIDEO" edit show "$EDIT_URL" --json)
echo "$SHOW_JSON" > "$SCRIPT_DIR/edit_show.json"

OPS_JSON="$SCRIPT_DIR/timeline_ops.json"
STATE_TOKEN=$(python3 - <<'PY' "$SCRIPT_DIR/edit_show.json" "$ASSETS_JSON" "$OPS_JSON"
import json, sys
from pathlib import Path

show = json.loads(Path(sys.argv[1]).read_text())
uploaded = json.loads(Path(sys.argv[2]).read_text())
ops_out = Path(sys.argv[3])

def find_key(obj, keys):
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k]:
                return obj[k]
        for v in obj.values():
            r = find_key(v, keys)
            if r is not None: return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, keys)
            if r is not None: return r
    return None

token = find_key(show, ("state_token", "token")) or ""
fps = find_key(show, ("fps", "rate", "frame_rate"))
try:
    fps = float(fps) if fps else 30.0
except Exception:
    fps = 30.0

ops = []
cursor_f = 0
for item in uploaded:
    c = item["clip"]
    resp = item["response"]
    asset_ref = find_key(resp, ("media_id", "asset_id", "bin_id", "id", "url"))
    dur_f = int(round(c["duration_s"] * fps))
    ops.append({
        "op": "place_media",
        "asset": asset_ref,
        "track": "V1",
        "at_f": cursor_f,
        "duration_f": dur_f,
        "ripple": False,
    })
    cursor_f += dur_f

ops_out.write_text(json.dumps(ops, indent=2) + "\n")
print(token)
PY
)

echo "==> 7. Placing 26 plates onto track V1 (dry-run check first)..."
if [[ -n "$STATE_TOKEN" ]]; then
  if "$INVIDEO" edit change "$EDIT_URL" --token "$STATE_TOKEN" --operations "@$OPS_JSON" --dry-run; then
    echo "Dry-run passed! Applying timeline edit..."
    "$INVIDEO" edit change "$EDIT_URL" --token "$STATE_TOKEN" --operations "@$OPS_JSON"
    echo ""
    echo "SUCCESS! Open your new 16:9 schematic project here:"
    echo "  Project URL : $PROJ_URL"
    echo "  Edit URL    : $EDIT_URL"
  else
    echo ""
    echo "Dry-run flagged an op schema difference (your 26 plates ARE already uploaded!)."
    echo "  Project URL : $PROJ_URL"
    echo "  Edit URL    : $EDIT_URL"
    echo "Run 'invideo edit change --help' or open $EDIT_URL in the browser to inspect."
  fi
else
  echo "Plates uploaded to $PROJ_URL (edit: $EDIT_URL). Inspect $SCRIPT_DIR/edit_show.json for state_token."
fi
