"""Fully offline tests for snifftest.refs extraction, resolution, scoring, retraction, and CLI."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from snifftest.cli import main as cli_main
from snifftest.harvest.http import FixtureStore, PoliteHttpClient
from snifftest.refs import (
    VERDICT_DOI_DEAD,
    VERDICT_MISMATCH,
    VERDICT_NOT_FOUND,
    VERDICT_RESOLVED,
    VERDICT_RETRACTED,
    check_retraction,
    extract_entries,
    extract_references,
    find_arxiv,
    find_doi,
    format_markdown_report,
    load_retraction_watch,
    verify_file,
    verify_reference,
    verify_text,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _offline_client() -> PoliteHttpClient:
    store = FixtureStore.load(FIXTURES_DIR)
    return PoliteHttpClient(
        use_cache=False,
        fixture_store=store,
        fixture_mode="replay",
    )


# ---------------------------------------------------------------------------
# Extraction & identifier parsing tests
# ---------------------------------------------------------------------------


def test_extract_entries_numbered_and_isolates_body_text():
    doc = textwrap.dedent("""\
        # Synthetic Methods Draft

        This unpublished body paragraph mentions secret equation x = 42 and
        cites [1] and [2]. Body text must never be extracted as a reference.

        ## References

        [1] Watson, J. D., & Crick, F. H. C. (1953). Molecular structure of nucleic acids:
        a structure for deoxyribose nucleic acid. Nature, 171, 737-738.
        https://doi.org/10.1038/171737a0
        [2] Shannon, C. E. (1948). A mathematical theory of communication.
        Bell System Technical Journal, 27(3), 379-423.
        https://doi.org/10.1002/j.1538-7305.1948.tb01338.x
    """)

    refs = extract_references(doc)
    assert len(refs) == 2
    assert all("secret equation" not in r.raw for r in refs)
    assert refs[0].style == "numbered"
    assert refs[0].doi == "10.1038/171737a0"
    assert refs[1].doi == "10.1002/j.1538-7305.1948.tb01338.x"


def test_extract_entries_recovers_wrapped_pdftotext_author_year_and_glued_doi():
    raw = textwrap.dedent("""\
        Introductory prose mentioning (2020) results.

        References
        Watson, J. D., & Crick, F. H. C. (1953). Molecular structure of nucleic
        acids: a structure for deoxyribose nucleic acid. Nature, 171, 737-738.
        DOI: 10.1038/171737a0Shannon, C. E. (1948). A mathematical theory of
        communication. Bell System Technical Journal, 27, 379-423.
        17
        \fVaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N.,
        Kaiser, L., & Polosukhin, I. (2017). Attention Is All You Need.
        arXiv preprint arXiv:1706.03762, https://doi.org/10.48550/arXiv.1706.03762
    """)

    entries = extract_entries(raw)
    assert len(entries) == 3
    assert find_doi(entries[0]) == "10.1038/171737a0"
    assert entries[1].startswith("Shannon, C. E. (1948)")
    assert find_arxiv(entries[2]) == "1706.03762"


def test_find_doi_handles_parentheses_line_wraps_and_tab_artifacts():
    # Balanced parentheses inside Lancet DOI must be preserved
    assert (
        find_doi("Wakefield et al. (1998). https://doi.org/10.1016/S0140-6736(97)11096-0.")
        == "10.1016/S0140-6736(97)11096-0"
    )
    # Line-wrapped doi. org/ with %09 artifact
    assert (
        find_doi("See https://doi. org/ 10.1038/ 171737a0%09 for details.")
        == "10.1038/171737a0"
    )
    assert find_arxiv("https://doi.org/10.48550/arXiv.1706.03762v7") == "1706.03762v7"


def test_extract_bibtex_including_malformed_entry():
    bib = textwrap.dedent("""\
        @article{watson1953,
          author = {Watson, J. D. and Crick, F. H. C.},
          title = {Molecular Structure of Nucleic Acids},
          journal = {Nature},
          year = {1953},
          volume = {171},
          doi = {10.1038/171737a0}
        }
        @article{broken_entry,
          author = {Incomplete},
          title = {Missing closing brace
    """)
    refs = extract_references(bib)
    assert len(refs) == 2
    assert refs[0].cite_key == "watson1953"
    assert refs[0].doi == "10.1038/171737a0"
    assert refs[0].malformed is False
    assert refs[1].cite_key == "broken_entry"
    assert refs[1].malformed is True
    assert "unclosed" in (refs[1].malformed_reason or "")


# ---------------------------------------------------------------------------
# Verification verdicts using live-recorded & schema-recorded fixtures
# ---------------------------------------------------------------------------


def test_verify_resolved_landmark_crossref_and_arxiv():
    client = _offline_client()

    # 1. Watson & Crick 1953 (live-recorded Crossref)
    r_wc = verify_reference(
        "Watson, J. D., & Crick, F. H. C. (1953). Molecular Structure of Nucleic Acids: "
        "A Structure for Deoxyribose Nucleic Acid. Nature, 171, 737-738. "
        "https://doi.org/10.1038/171737a0",
        client,
    )
    assert r_wc.verdict == VERDICT_RESOLVED
    assert r_wc.resolver == "crossref"
    assert r_wc.scores.title_score is not None and r_wc.scores.title_score >= 0.9
    assert r_wc.scores.author_score == 1.0
    assert r_wc.scores.year_match is True
    assert r_wc.scores.overall_score >= 0.9

    # 2. Shannon 1948 (live-recorded Crossref)
    r_sh = verify_reference(
        "[2] Shannon, C. E. (1948). A Mathematical Theory of Communication. "
        "Bell System Technical Journal, 27(3), 379-423. "
        "doi:10.1002/j.1538-7305.1948.tb01338.x",
        client,
    )
    assert r_sh.verdict == VERDICT_RESOLVED
    assert r_sh.scores.author_score == 1.0

    # 3. Vaswani et al. 2017 via arXiv primary registry (abbreviated with et al.)
    r_ax = verify_reference(
        "Vaswani, A., et al. (2017). Attention Is All You Need. "
        "arXiv preprint arXiv:1706.03762. https://doi.org/10.48550/arXiv.1706.03762",
        client,
    )
    assert r_ax.verdict == VERDICT_RESOLVED
    assert r_ax.resolver == "arxiv"
    assert r_ax.resolved_id == "arXiv:1706.03762"
    assert r_ax.scores.author_score == 1.0

    # 4. arXiv later-publication-year tolerance (published in conference/journal later)
    r_ax_later = verify_reference(
        "Vaswani, A., Shazeer, N., ... Polosukhin, I. (2018). Attention Is All You Need. "
        "NeurIPS Proceedings. arXiv:1706.03762",
        client,
    )
    assert r_ax_later.verdict == VERDICT_RESOLVED
    assert r_ax_later.scores.year_match is True


def test_verify_mismatch_hallucinated_authors_wrong_year_wrong_title():
    client = _offline_client()

    # Real Nature 1953 DOI welded to fabricated authors, wrong year, and wrong title
    res = verify_reference(
        "Smith, J., & Doe, A. (2021). Deep Spectral Hashing for Synthetic Graphs. "
        "Nature, 599, 100-110. https://doi.org/10.1038/171737a0",
        client,
    )
    assert res.verdict == VERDICT_MISMATCH
    assert any("AUTHOR MISMATCH" in f for f in res.flags)
    assert any("year mismatch" in f for f in res.flags)
    assert any("title mismatch" in f for f in res.flags)
    assert any("volume mismatch" in f for f in res.flags)
    assert res.scores.overall_score < 0.3


def test_verify_bibliographic_search_resolves_and_catches_wrong_authors():
    client = _offline_client()

    # Live-recorded Crossref bibliographic search for DOI-less Benjamini & Hochberg 1995
    ok = verify_reference(
        "Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: "
        "a practical and powerful approach to multiple testing. "
        "Journal of the Royal Statistical Society: Series B, 57(1), 289-300.",
        client,
    )
    assert ok.verdict == VERDICT_RESOLVED
    assert ok.resolved_id == "bib->doi:10.1111/j.2517-6161.1995.tb02031.x"

    # Anti-false-positive guards in _select_best_bib_candidate:
    # reject book review / wrong-year reprint, but catch hallucinated authors on exact title+year+vol
    from snifftest.refs.resolve import WorkMetadata, _select_best_bib_candidate

    book_review_cand = WorkMetadata(
        title="Shadows of the Mind: A Search for the Missing Science of Consciousness",
        authors=["Odifreddi"],
        year=1996,
        volume="61",
        venue="Journal of Symbolic Logic",
        doi="10.2307/2275870",
        source="crossref",
        work_type="journal-article",
    )
    reprint_cand = WorkMetadata(
        title="Differential Geometrical Methods in Statistics",
        authors=["Amari"],
        year=2012,
        volume="28",
        venue="Lecture Notes in Statistics",
        doi="10.1007/978-1-4612-5056-2",
        source="crossref",
        work_type="book",
    )
    assert (
        _select_best_bib_candidate(
            [book_review_cand],
            "Penrose, R. (1994). Shadows of the Mind: A Search for the Missing Science of Consciousness. Oxford University Press.",
        )
        is None
    )
    assert (
        _select_best_bib_candidate(
            [reprint_cand],
            "Amari, S. (1985). Differential Geometrical Methods in Statistics. Berlin: Springer.",
        )
        is None
    )

    real_article = WorkMetadata(
        title="Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing",
        authors=["Benjamini", "Hochberg"],
        year=1995,
        volume="57",
        venue="Journal of the Royal Statistical Society: Series B",
        doi="10.1111/j.2517-6161.1995.tb02031.x",
        source="crossref",
        work_type="journal-article",
    )
    caught = _select_best_bib_candidate(
        [real_article],
        "Fabricated, X., & Ghost, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. JRSS-B, 57, 289-300.",
    )
    assert caught is not None
    assert caught.authors == ["Benjamini", "Hochberg"]


def test_verify_doi_dead_live_recorded():
    client = _offline_client()
    res = verify_reference(
        "Fictional, A. (2024). Totally Nonexistent Synthetic Paper. "
        "Journal of Imaginary Results, 1, 1-10. "
        "https://doi.org/10.9999/snifftest.nonexistent.0001",
        client,
    )
    assert res.verdict == VERDICT_DOI_DEAD
    assert res.extracted_doi == "10.9999/snifftest.nonexistent.0001"
    assert any("does not resolve" in f for f in res.flags)


def test_verify_retracted_crossref_openalex_and_retraction_watch_csv(tmp_path):
    client = _offline_client()

    # 1. Live-recorded Crossref `updated-by` Retraction Watch record on retracted Lancet paper
    r_cr = verify_reference(
        "Wakefield, A. J., Murch, S. H., Anthony, A., et al. (1998). "
        "Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive "
        "developmental disorder in children. The Lancet, 351, 637-641. "
        "https://doi.org/10.1016/S0140-6736(97)11096-0",
        client,
    )
    assert r_cr.verdict == VERDICT_RETRACTED
    assert r_cr.retraction is not None
    assert r_cr.retraction["status"] == "retracted"
    assert any("RETRACTED" in f for f in r_cr.flags)

    # 2. OpenAlex fallback `is_retracted=true`
    r_oa = verify_reference(
        "Hopper, G. (2019). Synthetic Retracted Study Flagged Only in OpenAlex. "
        "Journal of Synthetic Tests, 5, 1-10. doi:10.9999/snifftest.oa.retracted",
        client,
    )
    assert r_oa.verdict == VERDICT_RETRACTED
    assert r_oa.resolver == "openalex"

    # 3. Opt-in local Retraction Watch CSV overrides clean Crossref metadata
    rw_csv = tmp_path / "rw.csv"
    rw_csv.write_text(
        "OriginalPaperDOI,RetractionNature,Reason,RetractionDOI,RetractionDate\n"
        "10.1038/171737a0,Retraction,Synthetic test reason,10.9999/rw.notice,2026-01-01\n",
        encoding="utf-8",
    )
    rw_index = load_retraction_watch(rw_csv)
    assert rw_index is not None
    r_rw = verify_reference(
        "Watson, J. D., & Crick, F. H. C. (1953). Molecular Structure of Nucleic Acids. "
        "Nature, 171, 737-738. doi:10.1038/171737a0",
        client,
        rw_index=rw_index,
    )
    assert r_rw.verdict == VERDICT_RETRACTED
    assert r_rw.retraction["source"] == "retraction-watch-csv"

    # 4. Expression of concern -> MISMATCH; non-retraction corrigendum -> RESOLVED with note
    r_eoc = verify_reference(
        "Gauss, C. (2021). Synthetic Expression of Concern Benchmark Study. "
        "Synthetic Benchmark Letters, 9. doi:10.9999/snifftest.concern.0001",
        client,
    )
    assert r_eoc.verdict == VERDICT_MISMATCH
    assert any("EXPRESSION OF CONCERN" in f for f in r_eoc.flags)

    r_cor = verify_reference(
        "Euler, L. (2020). Synthetic Corrected Benchmark Study on Numerical Quadrature. "
        "Synthetic Computation Journal, 12. doi:10.9999/snifftest.corrected.0001",
        client,
    )
    assert r_cor.verdict == VERDICT_RESOLVED
    assert any("correction/erratum" in n for n in r_cor.notes)


def test_verify_openalex_fallback_and_not_found_and_malformed():
    client = _offline_client()

    # Crossref returns 404 -> falls back cleanly to OpenAlex
    r_fb = verify_reference(
        "Lovelace, A., & Turing, A. (2022). Synthetic Sparse Covariance Estimation Under Bounded Noise. "
        "Journal of Synthetic Methods, 14, 1-20. doi:10.9999/snifftest.openalex.only",
        client,
    )
    assert r_fb.verdict == VERDICT_RESOLVED
    assert r_fb.resolver == "openalex"
    assert r_fb.metadata["oa_url"] == "https://example.org/oa/synthetic-sparse-cov.pdf"

    # DOI resolves at doi.org (200) but absent from Crossref and OpenAlex -> NOT_FOUND
    r_nometa = verify_reference(
        "Noether, E. (2023). Synthetic DOI Resolving Without Crossref Record. "
        "doi:10.9999/snifftest.resolves.nometadata",
        client,
    )
    assert r_nometa.verdict == VERDICT_NOT_FOUND
    assert any("resolves at doi.org" in f for f in r_nometa.flags)

    # Unknown arXiv ID -> NOT_FOUND
    r_bad_ax = verify_reference(
        "Unknown, A. (2025). Nonexistent Preprint. arXiv:9999.99999",
        client,
    )
    assert r_bad_ax.verdict == VERDICT_NOT_FOUND

    # Malformed / truncated / empty lines -> NOT_FOUND with malformed flag (zero HTTP calls)
    before_calls = len(client.request_log)
    r_short = verify_reference("???", client)
    r_empty = verify_reference("   ", client)
    assert r_short.verdict == VERDICT_NOT_FOUND
    assert any("malformed" in f for f in r_short.flags)
    assert r_empty.verdict == VERDICT_NOT_FOUND
    assert len(client.request_log) == before_calls


def test_check_retraction_relation_field():
    info = check_retraction(
        {"DOI": "10.9999/rel", "relation": {"is-retracted-by": [{"id": "10.9999/notice"}]}}
    )
    assert info is not None
    assert info.status == "retracted"
    assert info.notice_doi == "10.9999/notice"


def test_refs_cli_e2e_offline_json_markdown_and_exit_codes(tmp_path, capsys):
    doc = tmp_path / "synthetic_refs.md"
    doc.write_text(
        textwrap.dedent("""\
            Body text that must never be sent to any API.

            ## References

            [1] Watson, J. D., & Crick, F. H. C. (1953). Molecular Structure of Nucleic Acids: A Structure for Deoxyribose Nucleic Acid. Nature, 171, 737-738. https://doi.org/10.1038/171737a0
            [2] Fictional, A. (2024). Totally Nonexistent Synthetic Paper. Journal of Imaginary Results, 1, 1-10. https://doi.org/10.9999/snifftest.nonexistent.0001
            [3] Wakefield, A. J., et al. (1998). Ileal-lymphoid-nodular hyperplasia, non-specific colitis, and pervasive developmental disorder in children. The Lancet, 351, 637-641. https://doi.org/10.1016/S0140-6736(97)11096-0
        """),
        encoding="utf-8",
    )
    json_out = tmp_path / "report.json"

    rc = cli_main(
        [
            "refs",
            str(doc),
            "--fixture-file",
            str(FIXTURES_DIR),
            "--no-cache",
            "--json-out",
            str(json_out),
            "--check",
        ]
    )
    captured = capsys.readouterr().out
    assert rc == 1  # DOI_DEAD and RETRACTED trigger --check failure
    assert "It stinks!" in captured
    assert "| 1 | **RESOLVED**" in captured
    assert "| 2 | **DOI_DEAD**" in captured
    assert "| 3 | **RETRACTED**" in captured

    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["schema"] == "snifftest-refs/1"
    assert saved["dead_end"] is True
    assert saved["summary"]["RESOLVED"] == 1
    assert saved["summary"]["DOI_DEAD"] == 1
    assert saved["summary"]["RETRACTED"] == 1

    # Clean list returns exit code 0 under --check
    clean_file = tmp_path / "clean_refs.txt"
    clean_file.write_text(
        "Watson, J. D., & Crick, F. H. C. (1953). Molecular Structure of Nucleic Acids. "
        "Nature, 171, 737-738. doi:10.1038/171737a0\n",
        encoding="utf-8",
    )
    rc_clean = cli_main(
        [
            "refs",
            str(clean_file),
            "--refs-lines",
            "--fixture-file",
            str(FIXTURES_DIR),
            "--no-cache",
            "--json",
            "--check",
        ]
    )
    out_clean = json.loads(capsys.readouterr().out)
    assert rc_clean == 0
    assert out_clean["dead_end"] is False
    assert out_clean["summary"]["RESOLVED"] == 1


def test_format_markdown_report_renders_table():
    client = _offline_client()
    rep = verify_text(
        "Watson, J. D., & Crick, F. H. C. (1953). Molecular Structure of Nucleic Acids. "
        "Nature, 171, 737-738. doi:10.1038/171737a0",
        mode="lines",
        client=client,
        source="inline-test",
    )
    md = format_markdown_report(rep)
    assert "# SniffTest Reference Verification" in md
    assert "**RESOLVED**" in md
    assert "RESOLVED=1" in md
