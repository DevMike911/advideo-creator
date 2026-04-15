"""Google Drive upload engine — service-account-based, chunked resumable upload."""

import json
import os
from pathlib import Path

from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# drive.file scope is sufficient: app can manage only the files it creates.
SCOPES = ["https://www.googleapis.com/auth/drive.file"]

CHUNK_SIZE = 10 * 1024 * 1024  # 10 MB resumable chunks

_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".srt": "application/x-subrip",
    ".vtt": "text/vtt",
    ".json": "application/json",
}


def _guess_mime(suffix: str) -> str:
    return _MIME_TYPES.get(suffix.lower(), "application/octet-stream")


class DriveUploader:
    """Upload local files to Google Drive via a service account.

    Reads GOOGLE_SERVICE_ACCOUNT_JSON (path to SA key) and DRIVE_OUTPUT_FOLDER_ID
    (default destination) from the environment. The target folder must be shared
    with the service account's client_email as Editor.
    """

    def __init__(self) -> None:
        self._service = None
        self._sa_email: str | None = None
        self._load_error: str | None = None
        sa_path = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
        if not sa_path:
            return
        if not Path(sa_path).exists():
            self._load_error = f"Service account file not found: {sa_path}"
            return
        try:
            creds = service_account.Credentials.from_service_account_file(sa_path, scopes=SCOPES)
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
            info = json.loads(Path(sa_path).read_text())
            self._sa_email = info.get("client_email")
        except Exception as e:
            self._load_error = f"Failed to load service account: {e}"
            self._service = None

    @property
    def is_configured(self) -> bool:
        return self._service is not None

    @property
    def service_account_email(self) -> str | None:
        return self._sa_email

    @property
    def default_folder_id(self) -> str | None:
        return os.getenv("DRIVE_OUTPUT_FOLDER_ID") or None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def ensure_subfolder(self, parent_id: str, name: str) -> str:
        """Find or create a subfolder named `name` under `parent_id`. Returns its ID."""
        if not self._service:
            raise RuntimeError("Drive uploader not configured.")
        safe_name = name.replace("'", "\\'")
        q = (
            f"'{parent_id}' in parents "
            f"and name = '{safe_name}' "
            f"and mimeType = 'application/vnd.google-apps.folder' "
            f"and trashed = false"
        )
        resp = self._service.files().list(
            q=q,
            fields="files(id,name)",
            pageSize=1,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
        ).execute()
        files = resp.get("files", [])
        if files:
            return files[0]["id"]
        meta = {
            "name": name,
            "mimeType": "application/vnd.google-apps.folder",
            "parents": [parent_id],
        }
        folder = self._service.files().create(
            body=meta, fields="id", supportsAllDrives=True,
        ).execute()
        return folder["id"]

    def upload(
        self,
        file_path: str,
        folder_id: str | None = None,
        name: str | None = None,
    ) -> dict:
        """Resumable upload of a local file. Returns {file_id, name, size, view_url, mime_type, folder_id}."""
        if not self._service:
            raise RuntimeError(
                "Drive uploader not configured. Set GOOGLE_SERVICE_ACCOUNT_JSON "
                "in .env and share DRIVE_OUTPUT_FOLDER_ID with the service account."
            )
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        target_folder = folder_id or self.default_folder_id
        if not target_folder:
            raise RuntimeError(
                "No Drive folder ID provided. Pass folder_id or set DRIVE_OUTPUT_FOLDER_ID."
            )

        upload_name = name or path.name
        file_meta = {"name": upload_name, "parents": [target_folder]}
        mimetype = _guess_mime(path.suffix)

        media = MediaFileUpload(
            str(path), mimetype=mimetype, chunksize=CHUNK_SIZE, resumable=True,
        )
        request = self._service.files().create(
            body=file_meta,
            media_body=media,
            fields="id,name,size,webViewLink,mimeType",
            supportsAllDrives=True,
        )

        response = None
        while response is None:
            _, response = request.next_chunk()

        size = int(response.get("size", 0)) if response.get("size") else path.stat().st_size
        return {
            "file_id": response.get("id"),
            "name": response.get("name"),
            "size": size,
            "view_url": response.get("webViewLink"),
            "mime_type": response.get("mimeType"),
            "folder_id": target_folder,
        }
