"""Fully offline tests for snifftest.harvest and snifftest prior-art."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from snifftest.cli import main as cli_main
from snifftest.harvest import (
    BiorxivSource,
    FixtureStore,
    HarvestRecord,
    PoliteHttpClient,
    append_jsonl,
    deduplicate_records,
    harvest_queries,
    parse_query_text,
    rank_prior_art,
    read_jsonl,
    run_prior_art,
    write_jsonl,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _offline_client() -> PoliteHttpClient:
    store = FixtureStore.load(FIXTURES_DIR)
    return PoliteHttpClient(
        use_cache=False,
        fixture_store=store,
        fixture_mode="replay",
    )


def test_harvest_multi_source_deduplicates_and_writes_jsonl(tmp_path):
    client = _offline_client()
    records, warnings = harvest_queries(
        ["false discovery rate multiple testing"],
        sources=("openalex", "arxiv", "semantic_scholar"),
        max_results=5,
        client=client,
    )
    assert warnings == []
    assert len(records) >= 3

    # Benjamini & Hochberg (1995) appears in both live OpenAlex and S2 schema fixtures;
    # deduplication must keep one unified record for its DOI.
    bh_matches = [
        r for r in records if r.doi and r.doi.lower() == "10.1111/j.2517-6161.1995.tb02031.x"
    ]
    assert len(bh_matches) == 1
    assert bh_matches[0].year == 1995
    assert bh_matches[0].oa_url is not None

    # arXiv preprint record is present with OA PDF URL
    arxiv_recs = [r for r in records if r.arxiv_id == "2101.00001"]
    assert len(arxiv_recs) == 1
    assert arxiv_recs[0].is_oa is True
    assert arxiv_recs[0].oa_url == "https://arxiv.org/pdf/2101.00001.pdf"

    # JSONL write / read / append round-trip
    corpus_path = tmp_path / "corpus.jsonl"
    written = write_jsonl(records, corpus_path)
    assert written == len(records)
    loaded = read_jsonl(corpus_path)
    assert len(loaded) == len(records)
    assert loaded[0].title == records[0].title

    extra = HarvestRecord(
        id="doi:10.9999/extra",
        title="Synthetic Extra Record",
        authors=["Ada Lovelace"],
        year=2025,
        doi="10.9999/extra",
        source="openalex",
    )
    merged_count = append_jsonl([records[0], extra], corpus_path)
    assert merged_count == len(records) + 1


def test_biorxiv_source_filters_preprints_offline():
    client = _offline_client()
    src = BiorxivSource(client, server="biorxiv")
    recs = src.search(
        "false discovery rate",
        max_results=10,
        from_date="2026-01-01",
        to_date="2026-01-31",
    )
    assert len(recs) == 1
    assert recs[0].doi == "10.1101/2026.01.10.999999"
    assert recs[0].is_oa is True
    assert recs[0].oa_url.endswith(".full.pdf")


def test_deduplicate_records_merges_richer_fields():
    r1 = HarvestRecord(
        id="doi:10.1000/abc",
        title="Test Method",
        authors=["Alice"],
        doi="10.1000/abc",
        abstract="",
        oa_url=None,
        source="crossref",
        matched_queries=["q1"],
    )
    r2 = HarvestRecord(
        id="doi:10.1000/ABC",
        title="Test Method",
        authors=["Alice", "Bob"],
        year=2020,
        doi="10.1000/ABC",
        abstract="Detailed abstract about the method.",
        oa_url="https://example.org/oa/abc.pdf",
        is_oa=True,
        citation_count=42,
        source="openalex",
        matched_queries=["q2"],
    )
    merged = deduplicate_records([r1, r2])
    assert len(merged) == 1
    assert merged[0].oa_url == "https://example.org/oa/abc.pdf"
    assert merged[0].abstract == "Detailed abstract about the method."
    assert merged[0].citation_count == 42
    assert merged[0].matched_queries == ["q1", "q2"]


def test_parse_query_text_handles_keywords_equations_and_length_cap():
    plain = textwrap.dedent("""\
        # Method Equivalence Query
        keywords: ridge regression, L2 regularization, Tikhonov penalty
        equation: min_w ||Xw - y||_2^2 + \\lambda \\ell_2(w)
        exclude: deep reinforcement learning
    """)
    parsed = parse_query_text(plain)
    assert parsed.search_queries
    assert all(len(q) <= 120 for q in parsed.search_queries)
    assert "ridge regression" in parsed.keywords
    assert "regularization" in parsed.equation_terms
    assert "deep reinforcement learning" in parsed.exclude_terms

    # JSON format also supported
    as_json = parse_query_text(
        json.dumps(
            {
                "queries": ["false discovery rate multiple testing"],
                "keywords": ["false discovery rate", "step-up", "p-value"],
                "equations": ["p_(k) <= (k/m) q"],
            }
        )
    )
    assert as_json.search_queries == ["false discovery rate multiple testing"]
    assert "false discovery rate" in as_json.keywords


def test_prior_art_ranks_expected_methods_offline(tmp_path):
    query_file = tmp_path / "ridge_query.txt"
    query_file.write_text(
        textwrap.dedent("""\
            query: ridge regression L2 regularization
            keywords: ridge regression, L2 regularization, Tikhonov, margin loss
            equation: \\arg\\min_w ||Xw - y||^2 + \\lambda \\ell_2(w)
        """),
        encoding="utf-8",
    )
    corpus_out = tmp_path / "neighbourhood.jsonl"
    client = _offline_client()

    report = run_prior_art(
        query_file,
        sources=("openalex", "arxiv", "semantic_scholar"),
        max_results=5,
        top_k=5,
        client=client,
        corpus_out=corpus_out,
    )

    assert report["schema"] == "snifftest-prior-art/1"
    assert report["total_harvested"] >= 3
    assert corpus_out.is_file()
    candidates = report["candidates"]
    assert len(candidates) >= 2
    # Top candidates must include title, year, doi/arxiv_id, oa_url, and descending scores
    scores = [c["score"] for c in candidates]
    assert scores == sorted(scores, reverse=True)
    top_titles = " ".join(c["title"].lower() for c in candidates[:3])
    assert "ridge regression" in top_titles

    # Verify exclusion term demotes matching paper
    q_ex = parse_query_text("keywords: ridge regression\nexclude: margin loss")
    recs = read_jsonl(corpus_out)
    ranked_ex = rank_prior_art(recs, q_ex, top_k=10)
    margin_ranks = [c["rank"] for c in ranked_ex if "margin loss" in c["title"].lower()]
    hoerl_ranks = [c["rank"] for c in ranked_ex if "hoerl" in " ".join(c["authors"]).lower()]
    if margin_ranks and hoerl_ranks:
        assert hoerl_ranks[0] < margin_ranks[0]


def test_cli_harvest_and_prior_art_e2e_offline(tmp_path, capsys):
    corpus_path = tmp_path / "cli_corpus.jsonl"
    rc_h = cli_main(
        [
            "harvest",
            "false discovery rate multiple testing",
            "--sources",
            "openalex,arxiv,semantic_scholar",
            "--max-results",
            "5",
            "--out",
            str(corpus_path),
            "--fixture-file",
            str(FIXTURES_DIR),
            "--no-cache",
            "--json",
        ]
    )
    h_out = json.loads(capsys.readouterr().out)
    assert rc_h == 0
    assert h_out["schema"] == "snifftest-harvest/1"
    assert h_out["total"] >= 3
    assert corpus_path.is_file()
    assert len(read_jsonl(corpus_path)) == h_out["total"]

    qfile = tmp_path / "fdr_query.txt"
    qfile.write_text(
        "query: false discovery rate multiple testing\n"
        "keywords: false discovery rate, multiple testing, Benjamini-Hochberg, p-value\n"
        "equation: p_(k) <= (k / m) * alpha\n",
        encoding="utf-8",
    )
    pa_json = tmp_path / "prior_art.json"
    rc_p = cli_main(
        [
            "prior-art",
            str(qfile),
            "--sources",
            "openalex,arxiv,semantic_scholar",
            "--max-results",
            "5",
            "--top",
            "5",
            "--fixture-file",
            str(FIXTURES_DIR),
            "--no-cache",
            "--json-out",
            str(pa_json),
            "--markdown",
        ]
    )
    md_out = capsys.readouterr().out
    assert rc_p == 0
    assert "# SniffTest Prior-Art Candidates" in md_out
    pa_data = json.loads(pa_json.read_text(encoding="utf-8"))
    assert pa_data["schema"] == "snifftest-prior-art/1"
    assert len(pa_data["candidates"]) >= 3
    assert any(
        c.get("doi") == "10.1111/j.2517-6161.1995.tb02031.x"
        for c in pa_data["candidates"]
    )
