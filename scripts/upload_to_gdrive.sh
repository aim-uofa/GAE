#!/usr/bin/env bash
# Upload packaged GAE Release Bundle (weights + acceptance demo + source tarball) to Google Drive.
#
# Target Drive Folder:
#   https://drive.google.com/drive/folders/1pC8me6Xfeq8vf7BWphOlQskpQEf2NWSI?usp=drive_link
#
# Supported Auth Methods (choose either):
#   1. rclone (recommended):
#        rclone config create gdrive drive
#        bash scripts/upload_to_gdrive.sh /home/tiger/GAE_Release_Bundle
#   2. Google Service Account JSON (share the Drive folder with the service account email):
#        GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json \
#          bash scripts/upload_to_gdrive.sh /home/tiger/GAE_Release_Bundle

set -euo pipefail

BUNDLE_DIR="${1:-/home/tiger/GAE_Release_Bundle}"
FOLDER_ID="${GDRIVE_FOLDER_ID:-1pC8me6Xfeq8vf7BWphOlQskpQEf2NWSI}"

if [[ ! -d "${BUNDLE_DIR}" ]]; then
  echo "ERROR: Bundle directory not found: ${BUNDLE_DIR}" >&2
  exit 1
fi

if command -v rclone >/dev/null 2>&1 && rclone listremotes 2>/dev/null | grep -q "^gdrive:"; then
  echo "[rclone] Uploading ${BUNDLE_DIR} -> gdrive folder ${FOLDER_ID}..."
  rclone copy "${BUNDLE_DIR}" "gdrive:" \
    --drive-root-folder-id "${FOLDER_ID}" \
    --progress --transfers 4 --checkers 8
  echo "Upload complete: https://drive.google.com/drive/folders/${FOLDER_ID}"
  exit 0
fi

if [[ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" && -f "${GOOGLE_APPLICATION_CREDENTIALS}" ]]; then
  echo "[google-api-python-client] Uploading ${BUNDLE_DIR} -> Drive folder ${FOLDER_ID}..."
  python3 -u - "${BUNDLE_DIR}" "${FOLDER_ID}" <<'PYEOF'
import mimetypes, os, sys
from pathlib import Path
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

bundle_dir = Path(sys.argv[1])
root_folder_id = sys.argv[2]

creds = service_account.Credentials.from_service_account_file(
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"],
    scopes=["https://www.googleapis.com/auth/drive"],
)
service = build("drive", "v3", credentials=creds)

folder_cache = {bundle_dir: root_folder_id}

def ensure_folder(rel_dir: Path) -> str:
    if rel_dir in folder_cache:
        return folder_cache[rel_dir]
    parent_id = ensure_folder(rel_dir.parent)
    q = f"name='{rel_dir.name}' and '{parent_id}' in parents and mimeType='application/vnd.google-apps.folder' and trashed=false"
    res = service.files().list(q=q, fields="files(id)", supportsAllDrives=True, includeItemsFromAllDrives=True).execute()
    if res.get("files"):
        fid = res["files"][0]["id"]
    else:
        meta = {"name": rel_dir.name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]}
        fid = service.files().create(body=meta, fields="id", supportsAllDrives=True).execute()["id"]
    folder_cache[rel_dir] = fid
    return fid

for path in sorted(bundle_dir.rglob("*")):
    if not path.is_file():
        continue
    parent_id = ensure_folder(path.parent)
    mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    media = MediaFileUpload(str(path), mimetype=mime, chunksize=32 * 1024 * 1024, resumable=True)
    meta = {"name": path.name, "parents": [parent_id]}
    print(f"Uploading {path.relative_to(bundle_dir)} ({path.stat().st_size / 1024**2:.1f} MB)...", flush=True)
    req = service.files().create(body=meta, media_body=media, fields="id", supportsAllDrives=True)
    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            print(f"  {int(status.progress() * 100)}%", flush=True)
print(f"All files uploaded to https://drive.google.com/drive/folders/{root_folder_id}")
PYEOF
  exit 0
fi

cat <<EOF
No Google Drive credentials detected on this machine.
To upload ${BUNDLE_DIR} directly to https://drive.google.com/drive/folders/${FOLDER_ID}:

Option 1 (rclone - fastest):
  curl https://rclone.org/install.sh | sudo bash
  rclone config create gdrive drive
  bash scripts/upload_to_gdrive.sh "${BUNDLE_DIR}"

Option 2 (Service Account JSON):
  pip install google-api-python-client google-auth
  GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json bash scripts/upload_to_gdrive.sh "${BUNDLE_DIR}"

Option 3 (Web Drag-and-Drop):
  Download /home/tiger/GAE_Release_Bundle (or /mnt/hdfs/__MERLIN_USER_DIR__/gae_icml2026_results/GAE_Release_Bundle)
  and drag directly into https://drive.google.com/drive/folders/${FOLDER_ID}
EOF
exit 2
