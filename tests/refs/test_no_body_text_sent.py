"""Confidentiality guard: manuscript body text is never sent to reference APIs."""
from pathlib import Path

import pytest

from snifftest.refs.verify import NoReferencesSectionError, verify_file
from snifftest.sniff import run_sniff


class _ExplodingClient:
    def __getattr__(self, name):
        raise AssertionError("HTTP client must not be used")


BODY = (
    "# A Synthetic Paper\n\n"
    "This confidential paragraph describes an unpublished method in enough detail "
    "that it must never leave the machine (2024).\n\n"
    "A second confidential paragraph with more unpublished detail, mentioning 2021.\n"
)


def test_manuscript_without_heading_is_refused(tmp_path: Path):
    m = tmp_path / "manuscript.md"
    m.write_text(BODY)
    with pytest.raises(NoReferencesSectionError):
        verify_file(m, client=_ExplodingClient())


def test_references_named_file_is_accepted_whole(tmp_path: Path):
    r = tmp_path / "references.txt"
    r.write_text("")
    report = verify_file(r, client=_ExplodingClient())
    assert report["total"] == 0


def test_sniff_online_skips_refs_without_section(tmp_path: Path, monkeypatch):
    (tmp_path / "manuscript.md").write_text(BODY)
    import snifftest.sniff as sn

    monkeypatch.setattr(sn, "PoliteHttpClient", lambda *a, **k: _ExplodingClient())
    result = run_sniff(tmp_path, online=True)
    refs = [s for s in result["stages"] if s["name"] == "refs"][0]
    assert refs["status"] == "SKIPPED"
    assert refs["details"]["reason"] == "no_references_section"


@pytest.mark.parametrize("name", ["preferences.txt", "bibliophile_notes.md", "draft_refactor.txt", "manuscript.pdf.txt"])
def test_substring_names_are_not_trusted(tmp_path: Path, name: str):
    m = tmp_path / name
    m.write_text(BODY)
    with pytest.raises(NoReferencesSectionError):
        verify_file(m, client=_ExplodingClient())
