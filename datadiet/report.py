from pathlib import Path

from datadiet.analysis import AnalysisResult
from datadiet.benchmark import BenchmarkResult
from datadiet.dedupe import DedupeResult
from datadiet.optimize import OptimizationResult
from datadiet.prune import PruneResult


def format_report(path: str | Path, result: DedupeResult) -> str:
    """Format an analysis result for display in a terminal."""
    return "\n".join(
        [
            "DataDiet Analysis",
            "--------------------------------",
            f"File: {path}",
            "",
            f"Documents:       {result.total}",
            f"Unique:          {result.unique}",
            f"Duplicates:      {result.duplicates}",
            f"Duplicate rate:  {result.duplicate_rate:.1%}",
        ]
    )


def format_analysis_report(path: str | Path, result: AnalysisResult) -> str:
    """Format streaming analysis statistics."""
    lines = [
        "DataDiet Analysis",
        "--------------------------------",
        f"File: {path}",
        "",
        f"Documents:          {result.documents}",
        f"Unique examples:    {result.unique_examples}",
        f"Exact duplicates:   {result.exact_duplicates}",
        f"Near duplicates:    {result.near_duplicates}",
        f"Redundancy rate:    {result.duplicate_rate:.1%}",
        f"Approx. tokens:     {result.approximate_tokens:,}",
        f"Characters:         {result.characters:,}",
    ]
    if result.blank_rows or result.invalid_rows:
        lines.extend(
            [
                "",
                f"Blank rows:         {result.blank_rows}",
                f"Invalid rows:       {result.invalid_rows}",
            ]
        )
    if result.conflicting_label_groups:
        lines.extend(
            [
                "",
                f"Label conflicts:    {result.conflicting_label_groups} text group(s)",
                f"Conflict rows:      {result.conflicting_label_rows}",
            ]
        )
    if len(result.labels) > 1 or "All documents" not in result.labels:
        lines.extend(["", "Labels:"])
        width = max((len(label) for label in result.labels), default=0)
        lines.extend(
            f"  {label:<{width}}  {count:,}"
            for label, count in result.labels.items()
        )
    return "\n".join(lines)


def format_prune_report(result: PruneResult) -> str:
    """Format a pruning result and its complete removal accounting."""
    lines = [
        "DataDiet Pruning",
        "--------------------------------",
        f"Input documents:       {result.input_documents}",
        f"Candidate documents:   {result.candidate_documents}",
        f"Output documents:      {result.output_documents}",
        f"Exact duplicates cut:  {result.exact_duplicates_removed}",
        f"Near duplicates cut:   {result.near_duplicates_removed}",
        f"Budget sampling cut:   {result.sampled_documents_removed}",
        f"Total reduction:       {result.reduction_rate:.1%}",
    ]
    if result.conflicting_label_groups:
        lines.extend(
            [
                "",
                f"Label conflicts kept: {result.conflicting_label_groups} text group(s)",
                f"Conflict rows kept:   {result.conflicting_label_rows}",
            ]
        )
    lines.extend(
        [
            "",
            f"Dataset:  {result.output_path}",
            f"Manifest: {result.manifest_path}",
        ]
    )
    return "\n".join(lines)


def format_benchmark_report(result: BenchmarkResult) -> str:
    """Format the held-out reference comparison."""
    return "\n".join(
        [
            "DataDiet Reference Benchmark",
            "--------------------------------",
            f"Full training rows:    {result.full_training_documents}",
            f"Subset training rows:  {result.subset_training_documents}",
            f"Validation rows:       {result.validation_documents}",
            "",
            "Metric          Full      Subset    Delta",
            f"Accuracy        {result.full_accuracy:>6.1%}    "
            f"{result.subset_accuracy:>6.1%}   {result.accuracy_delta:+.1%}",
            f"Macro F1        {result.full_macro_f1:>6.1%}    "
            f"{result.subset_macro_f1:>6.1%}   {result.macro_f1_delta:+.1%}",
            "",
            "Reference model: hashed unigram/bigram multinomial Naive Bayes",
            "Validate the chosen subset again with the real target model.",
        ]
    )


def format_optimization_report(result: OptimizationResult) -> str:
    """Format the candidate-size search and selected result."""
    lines = [
        "DataDiet Optimization",
        "--------------------------------",
        f"Metric:       {result.metric}",
        f"Tolerance:    {result.tolerance:.1%}",
        "",
        "Target    Rows    Reduction    Score    Delta    Pass",
    ]
    lines.extend(
        f"{trial.target_ratio:>5.0%}  {trial.output_documents:>7,}  "
        f"{trial.reduction_rate:>9.1%}  {trial.subset_score:>7.1%}  "
        f"{trial.score_delta:>+7.1%}    {'yes' if trial.meets_tolerance else 'no'}"
        for trial in result.trials
    )
    lines.extend(
        [
            "",
            f"Selected rows:       {result.output_documents:,}",
            f"Selected reduction:  {result.reduction_rate:.1%}",
            f"Selected score:      {result.selected_score:.1%}",
            f"Full-data score:     {result.full_score:.1%}",
        ]
    )
    lines.append(f"Held-out eval rows:   {result.validation_documents:,}")
    if result.used_full_training_fallback:
        lines.append("No candidate passed; the full training partition was preserved.")
    lines.extend(
        [
            "",
            f"Dataset:  {result.output_path}",
            f"Manifest: {result.manifest_path}",
            "",
            "Validate this candidate with the real target model before training.",
        ]
    )
    return "\n".join(lines)
