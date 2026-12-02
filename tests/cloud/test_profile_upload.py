"""Cloud profile upload must not mutate the local profile (#2666)."""

import io
import os
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from crawl4ai.browser_profiler import BrowserProfiler
from crawl4ai.cloud.cli import profiles_cmd

PROFILE_NAME = "upload_src"
CACHE_BYTES = b"cache-must-remain"
PREFS_TEXT = '{"keep": true}'
COOKIES_BYTES = b"session-cookies"


def _snapshot(profile: Path) -> dict:
    files = {}
    for path in profile.rglob("*"):
        if path.is_file():
            files[str(path.relative_to(profile))] = path.read_bytes()
    return files


def _archive_files(payload: bytes) -> dict:
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            extracted = tar.extractfile(member)
            files[member.name] = extracted.read() if extracted is not None else b""
    return files


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def local_profile(tmp_path, monkeypatch):
    base = tmp_path / "c4home"
    monkeypatch.setenv("CRAWL4_AI_BASE_DIRECTORY", str(base))
    profile = base / ".crawl4ai" / "profiles" / PROFILE_NAME
    (profile / "Network").mkdir(parents=True)
    (profile / "Network" / "Cookies").write_bytes(COOKIES_BYTES)
    (profile / "Preferences").write_text(PREFS_TEXT)
    (profile / "Cache").mkdir()
    (profile / "Cache" / "data_0").write_bytes(CACHE_BYTES)
    return profile


def _ok_response():
    response = type("Response", (), {})()
    response.status_code = 200

    def _json():
        return {"id": "prof_test"}

    response.json = _json
    return response


def _invoke(runner, args, post_side_effect, shrink_side_effect=None):
    created = []
    real_mkdtemp = tempfile.mkdtemp

    def _track_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    patches = [
        patch(
            "crawl4ai.cloud.cli.require_auth",
            return_value=("test-key", "https://cloud.example"),
        ),
        patch("crawl4ai.cloud.cli.httpx.post", side_effect=post_side_effect),
        patch("crawl4ai.cloud.cli.tempfile.mkdtemp", side_effect=_track_mkdtemp),
    ]
    if shrink_side_effect is not None:
        # A real function binds as a method. A MagicMock side_effect would drop self.
        patches.append(patch.object(BrowserProfiler, "shrink", new=shrink_side_effect))

    started = [p.start() for p in patches]
    try:
        result = runner.invoke(profiles_cmd, ["upload", PROFILE_NAME, *args])
    finally:
        for p in patches:
            p.stop()
    return result, started[1], created


def _capture_upload():
    captured = {}

    def _post(url, headers=None, files=None, data=None, timeout=None, **kwargs):
        _filename, fileobj, _content_type = files["file"]
        captured["payload"] = fileobj.read()
        captured["data"] = data
        captured["url"] = url
        return _ok_response()

    return captured, _post


class TestCloudProfileUpload:
    def test_shrink_upload_leaves_original_profile_unchanged(
        self, runner, local_profile
    ):
        before = _snapshot(local_profile)
        captured, post = _capture_upload()
        shrink_calls = []
        real_shrink = BrowserProfiler.shrink

        def _spy(self, profile_name_or_path, *args, **kwargs):
            shrink_calls.append((profile_name_or_path, kwargs))
            return real_shrink(self, profile_name_or_path, *args, **kwargs)

        result, post_mock, created = _invoke(runner, [], post, shrink_side_effect=_spy)

        assert result.exit_code == 0, result.output
        assert post_mock.call_count == 1
        assert _snapshot(local_profile) == before
        assert (local_profile / "Cache" / "data_0").read_bytes() == CACHE_BYTES

        assert len(shrink_calls) == 1
        target, kwargs = shrink_calls[0]
        assert os.path.isabs(target)
        assert Path(target).resolve() != local_profile.resolve()
        assert kwargs.get("dry_run") is False

        archived = _archive_files(captured["payload"])
        assert "Cache/data_0" not in archived
        assert archived["Preferences"] == PREFS_TEXT.encode()
        assert archived["Network/Cookies"] == COOKIES_BYTES
        assert captured["data"] == {"name": PROFILE_NAME}
        assert all(not Path(path).exists() for path in created)

    def test_shrink_error_aborts_upload_and_keeps_original(self, runner, local_profile):
        before = _snapshot(local_profile)
        captured, post = _capture_upload()
        real_shrink = BrowserProfiler.shrink

        def _shrink_then_raise(self, profile_name_or_path, *args, **kwargs):
            real_shrink(self, profile_name_or_path, *args, **kwargs)
            raise RuntimeError("shrink exploded")

        result, post_mock, created = _invoke(
            runner, [], post, shrink_side_effect=_shrink_then_raise
        )

        assert result.exit_code != 0, result.output
        assert post_mock.call_count == 0
        assert "payload" not in captured
        assert _snapshot(local_profile) == before
        assert (local_profile / "Cache" / "data_0").read_bytes() == CACHE_BYTES
        assert all(not Path(path).exists() for path in created)

    def test_shrink_removal_errors_abort_upload(self, runner, local_profile):
        before = _snapshot(local_profile)
        captured, post = _capture_upload()

        def _shrink_reports_errors(self, profile_name_or_path, *args, **kwargs):
            return {
                "removed": [],
                "kept": ["Preferences", "Network"],
                "bytes_freed": 0,
                "size_before": 46,
                "size_after": 46,
                "errors": ["Cache: Permission denied"],
            }

        result, post_mock, created = _invoke(
            runner,
            [],
            post,
            shrink_side_effect=_shrink_reports_errors,
        )

        assert result.exit_code != 0, result.output
        assert post_mock.call_count == 0
        assert "payload" not in captured
        assert "Permission denied" in result.output
        assert _snapshot(local_profile) == before
        assert all(not Path(path).exists() for path in created)

    def test_no_shrink_uploads_original_contents_without_shrinking(
        self, runner, local_profile
    ):
        before = _snapshot(local_profile)
        captured, post = _capture_upload()
        shrink_calls = []
        real_shrink = BrowserProfiler.shrink

        def _spy(self, profile_name_or_path, *args, **kwargs):
            shrink_calls.append(profile_name_or_path)
            return real_shrink(self, profile_name_or_path, *args, **kwargs)

        result, post_mock, created = _invoke(
            runner,
            ["--no-shrink"],
            post,
            shrink_side_effect=_spy,
        )

        assert result.exit_code == 0, result.output
        assert shrink_calls == []
        assert post_mock.call_count == 1
        assert _snapshot(local_profile) == before
        archived = _archive_files(captured["payload"])
        assert archived["Cache/data_0"] == CACHE_BYTES
        assert archived["Preferences"] == PREFS_TEXT.encode()
        assert archived["Network/Cookies"] == COOKIES_BYTES
        assert all(not Path(path).exists() for path in created)
