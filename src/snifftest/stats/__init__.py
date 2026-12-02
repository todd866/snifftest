"""Forensic statistics package (`snifftest.stats`).

Public exports grouped by module:
  - Granularity: `grim`, `grim_column`, `grim_row`, `grim_percentage`,
    `grimmer`, `infer_column_dp`
  - Reconstruction: `sprite`
  - Binary data: `debit`
  - Inferential recomputation: `check_ttest_paired`, `check_ttest_independent`,
    `sample_size_from_t`, `check_anova_oneway`, `check_anova_twoway`,
    `check_chi_squared`, `check_correlation_stat`, `check_regression_stats`,
    `check_odds_risk_ratio`, `check_permutation_p_floor`
  - Reporting & structural integrity: `check_sd_se_confusion`, `quick_sd_check`,
    `check_sd_positive`, `check_frozen_sds`, `variance_ratio_test`,
    `effect_size_consistency`, `check_change_arithmetic`, `correlation_bound`,
    `check_contingency_table`, `check_mean_median_consistency`,
    `check_correlation_matrix_psd`, `check_subgroup_aggregate`,
    `parse_relative_change_claim`, `check_relative_change`,
    `check_mean_sd_ci`, `check_pre_post_column_swap`
  - Raw-data verification: `load_reported_spec`, `check_raw_rows`, `check_raw_data`
  - Digits: `stalt`, `benfords_law`
  - Baseline randomization: `carlisle_stouffer_fisher`
  - Column-transform forensics: `as_fraction`, `load_grouped_csv`,
    `extract_column`, `test_pair`, `spread`, `check_columns_rows`,
    `check_columns_csv`
  - APA text extraction: `extract_reported_tests`, `recompute_p`,
    `parse_reported_p`, `reported_p_verdict`, `check_reported_tests`
  - Report contract & batch runner: `VERDICTS`, `CHECK_REFS`, `verdict_of`,
    `verdict_from_result`, `make_finding`, `finding_from_result`,
    `build_report`, `has_hard_inconsistency`, `format_markdown_table`,
    `csv_to_table_spec`, `run_table_checks`
"""

from __future__ import annotations

from .baseline import carlisle_stouffer_fisher
from .columns import (
    MIN_N_FOR_RELATION,
    as_fraction,
    check_columns_csv,
    check_columns_rows,
    extract_column,
    load_grouped_csv,
    spread,
    test_pair,
)
from .debit import debit
from .digits import benfords_law, stalt
from .granularity import (
    grim,
    grim_column,
    grim_percentage,
    grim_row,
    grimmer,
    infer_column_dp,
)
from .rawcheck import (
    check_raw_data,
    check_raw_rows,
    load_reported_spec,
)
from .recompute import (
    check_anova_oneway,
    check_anova_twoway,
    check_chi_squared,
    check_correlation_stat,
    check_odds_risk_ratio,
    check_permutation_p_floor,
    check_regression_stats,
    check_ttest_independent,
    check_ttest_paired,
    sample_size_from_t,
)
from .report import (
    CHECK_REFS,
    VERDICTS,
    build_report,
    csv_to_table_spec,
    finding_from_result,
    format_markdown_table,
    has_hard_inconsistency,
    make_finding,
    run_table_checks,
    verdict_from_result,
    verdict_of,
)
from .reporting import (
    check_change_arithmetic,
    check_contingency_table,
    check_correlation_matrix_psd,
    check_frozen_sds,
    check_mean_median_consistency,
    check_mean_sd_ci,
    check_pre_post_column_swap,
    check_relative_change,
    check_sd_positive,
    check_sd_se_confusion,
    check_subgroup_aggregate,
    correlation_bound,
    effect_size_consistency,
    parse_relative_change_claim,
    quick_sd_check,
    variance_ratio_test,
)
from .sprite import sprite
from .text import (
    ALPHA,
    check_reported_tests,
    extract_reported_tests,
    parse_reported_p,
    recompute_p,
    reported_p_verdict,
)

__all__ = [
    # granularity
    "infer_column_dp",
    "grim",
    "grim_column",
    "grim_row",
    "grim_percentage",
    "grimmer",
    # sprite & debit
    "sprite",
    "debit",
    # recompute
    "check_ttest_paired",
    "check_ttest_independent",
    "sample_size_from_t",
    "check_anova_oneway",
    "check_anova_twoway",
    "check_chi_squared",
    "check_correlation_stat",
    "check_regression_stats",
    "check_odds_risk_ratio",
    "check_permutation_p_floor",
    # reporting
    "check_sd_se_confusion",
    "quick_sd_check",
    "check_sd_positive",
    "check_frozen_sds",
    "variance_ratio_test",
    "effect_size_consistency",
    "check_change_arithmetic",
    "correlation_bound",
    "check_contingency_table",
    "check_mean_median_consistency",
    "check_correlation_matrix_psd",
    "check_subgroup_aggregate",
    "parse_relative_change_claim",
    "check_relative_change",
    "check_mean_sd_ci",
    "check_pre_post_column_swap",
    # rawcheck
    "load_reported_spec",
    "check_raw_rows",
    "check_raw_data",
    # digits & baseline
    "stalt",
    "benfords_law",
    "carlisle_stouffer_fisher",
    # columns
    "MIN_N_FOR_RELATION",
    "as_fraction",
    "load_grouped_csv",
    "extract_column",
    "test_pair",
    "spread",
    "check_columns_rows",
    "check_columns_csv",
    # text
    "ALPHA",
    "extract_reported_tests",
    "recompute_p",
    "parse_reported_p",
    "reported_p_verdict",
    "check_reported_tests",
    # report
    "VERDICTS",
    "CHECK_REFS",
    "verdict_of",
    "verdict_from_result",
    "make_finding",
    "finding_from_result",
    "build_report",
    "has_hard_inconsistency",
    "format_markdown_table",
    "csv_to_table_spec",
    "run_table_checks",
]
