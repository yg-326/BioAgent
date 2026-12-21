"""One authorized download boundary for local FileResponse and Nginx internal redirects."""

from pathlib import Path
from urllib.parse import quote

from fastapi.responses import FileResponse, Response

from resources import ResourceNotFound
from storage import resolve_storage_path


def download(request, path: Path, *, filename: str, media_type: str):
    shared = request.app.state.services
    path = resolve_storage_path(path)
    root = resolve_storage_path(shared.storage.root)
    if not path.is_relative_to(root):
        raise ResourceNotFound("Download is outside the artifact volume")
    headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    if media_type == "text/html":
        headers["Content-Security-Policy"] = "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
    original = FileResponse(path, media_type=media_type, filename=filename, headers=headers)
    if not shared.settings.accel_downloads:
        return original
    # The caller has already checked identity, revision and the file hash. No
    # client path or header can choose this target. Nginx mounts ONLY this root.
    headers["Content-Disposition"] = original.headers["content-disposition"]
    headers["X-Accel-Redirect"] = "/_protected_files/" + quote(path.relative_to(root).as_posix(), safe="/")
    response = Response(media_type=media_type, headers=headers)
    del response.headers["content-length"]
    return response
