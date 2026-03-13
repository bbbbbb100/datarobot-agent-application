# Copyright 2025 DataRobot, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import io
import logging
from typing import Any

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaIoBaseUpload

logger = logging.getLogger(__name__)


def _build_drive_service(access_token: str) -> Any:
    """Build an authenticated Google Drive v3 service."""
    if not access_token or not access_token.strip():
        raise ValueError("Google access token is required but was empty.")
    credentials = Credentials(token=access_token)
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def _download_file_bytes(service: Any, file_id: str, mime_type: str) -> bytes:
    """Download a single file's raw bytes from Google Drive."""
    if mime_type.startswith("application/vnd.google-apps"):
        export_response = (
            service.files()
            .export(fileId=file_id, mimeType="text/plain")
            .execute()
        )
        if isinstance(export_response, bytes):
            return export_response
        return str(export_response).encode("utf-8")

    request = service.files().get_media(fileId=file_id)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buffer.getvalue()


def fetch_file_by_name(
    file_name: str,
    access_token: str,
) -> str:
    """Search a user's Google Drive for *file_name* and return its text content.

    Parameters
    ----------
    file_name:
        Exact file name to search for (e.g. ``PRD_Template_Revised.md``).
    access_token:
        A valid Google OAuth2 access token with Drive read scope.

    Returns
    -------
    str
        The UTF-8 text content of the file.

    Raises
    ------
    FileNotFoundError
        If no file with the given name is found in Google Drive.
    ValueError
        If the access token is empty.
    """
    service = _build_drive_service(access_token)

    query = f"name = '{file_name}' and trashed = false"
    response = (
        service.files()
        .list(q=query, fields="files(id, name, mimeType)", pageSize=5)
        .execute()
    )
    files = response.get("files", [])
    if not files:
        raise FileNotFoundError(
            f"No file named '{file_name}' found in Google Drive."
        )

    file_id: str = files[0]["id"]
    mime_type: str = files[0].get("mimeType", "")
    logger.info(
        "Found Google Drive file: name=%s id=%s mime=%s",
        files[0]["name"],
        file_id,
        mime_type,
    )

    return _download_file_bytes(service, file_id, mime_type).decode("utf-8")


def fetch_folder_files(
    folder_name: str,
    access_token: str,
) -> list[dict[str, Any]]:
    """Return all files from a named Google Drive folder.

    Each returned dict has keys ``name`` (str) and ``content`` (bytes).

    Parameters
    ----------
    folder_name:
        The name of the Google Drive folder to search for.
    access_token:
        A valid Google OAuth2 access token with Drive read scope.

    Raises
    ------
    FileNotFoundError
        If no folder with the given name is found in Google Drive.
    """
    service = _build_drive_service(access_token)

    # Find the folder by name
    folder_query = (
        f"name = '{folder_name}' "
        "and mimeType = 'application/vnd.google-apps.folder' "
        "and trashed = false"
    )
    folder_response = (
        service.files()
        .list(q=folder_query, fields="files(id, name)", pageSize=5)
        .execute()
    )
    folders = folder_response.get("files", [])
    if not folders:
        raise FileNotFoundError(
            f"No folder named '{folder_name}' found in Google Drive."
        )

    folder_id: str = folders[0]["id"]
    logger.info("Found Google Drive folder: name=%s id=%s", folder_name, folder_id)

    # List all non-trashed files inside the folder
    files_query = f"'{folder_id}' in parents and trashed = false"
    results: list[dict[str, Any]] = []
    page_token: str | None = None

    while True:
        list_kwargs: dict[str, Any] = {
            "q": files_query,
            "fields": "nextPageToken, files(id, name, mimeType)",
            "pageSize": 100,
        }
        if page_token:
            list_kwargs["pageToken"] = page_token

        file_response = service.files().list(**list_kwargs).execute()
        for f in file_response.get("files", []):
            # Skip sub-folders
            if f.get("mimeType") == "application/vnd.google-apps.folder":
                continue
            try:
                content = _download_file_bytes(
                    service, f["id"], f.get("mimeType", "")
                )
                results.append({"name": f["name"], "content": content})
                logger.info("Downloaded: %s (%d bytes)", f["name"], len(content))
            except Exception:
                logger.warning("Failed to download file: %s", f["name"], exc_info=True)

        page_token = file_response.get("nextPageToken")
        if not page_token:
            break

    return results


def upload_file(
    file_name: str,
    content: str,
    access_token: str,
    mime_type: str = "text/markdown",
) -> dict[str, str]:
    """Upload a file to the user's Google Drive root.

    Parameters
    ----------
    file_name:
        The name for the uploaded file.
    content:
        The UTF-8 text content to upload.
    access_token:
        A valid Google OAuth2 access token with Drive write scope.
    mime_type:
        MIME type for the uploaded file. Defaults to ``text/markdown``.

    Returns
    -------
    dict
        A dict with keys ``id``, ``name``, and ``webViewLink``.
    """
    service = _build_drive_service(access_token)

    file_metadata: dict[str, Any] = {"name": file_name}

    media = MediaIoBaseUpload(
        io.BytesIO(content.encode("utf-8")),
        mimetype=mime_type,
        resumable=True,
    )

    created_file = (
        service.files()
        .create(
            body=file_metadata,
            media_body=media,
            fields="id, name, webViewLink",
        )
        .execute()
    )

    logger.info(
        "Uploaded file to Google Drive: name=%s id=%s",
        created_file.get("name"),
        created_file.get("id"),
    )

    return {
        "id": created_file["id"],
        "name": created_file["name"],
        "webViewLink": created_file.get("webViewLink", ""),
    }
