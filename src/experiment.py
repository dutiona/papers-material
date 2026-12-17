"""Experiment runner: end-to-end BEAM typed-routing pilot.

Orchestrates: load data → ingest into all stores → for each question,
run both conditions (typed routing + flat baseline) → score → report.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from baseline.store import FlatStore
from classifier.router import RouterMode
from config import Config
from dataset.loader import load_beam
from evaluation.llm import generate_answer, score_answer
from evaluation.types import ExperimentReport, TrialResult
from routing.ingest import ingest_conversation_flat, ingest_conversation_kb, ingest_conversation_me
from routing.kb_store import KBStore
from routing.me_store import MEStore
from routing.router import retrieve_flat, retrieve_typed

logger = logging.getLogger(__name__)


def run_experiment(
    *,
    cfg: Config | None = None,
    split: str = "100K",
    max_conversations: int | None = None,
    router_mode: RouterMode = RouterMode.ORACLE,
    top_k: int = 10,
) -> ExperimentReport:
    """Run the full BEAM typed-routing pilot experiment.

    Args:
        cfg: Experiment configuration.
        split: BEAM dataset split ("100K", "500K", "1M").
        max_conversations: Limit conversations (for smoke tests).
        router_mode: ORACLE (ground truth) or HEURISTIC.
        top_k: Number of chunks to retrieve per query.

    Returns:
        ExperimentReport with all trial results.
    """
    c = cfg or Config()
    if top_k <= 0 or (max_conversations is not None and max_conversations <= 0):
        raise ValueError("Counts must be positive")
    c.results_dir.mkdir(parents=True, exist_ok=True)
    c.data_dir.mkdir(parents=True, exist_ok=True)
    # Each invocation owns its files, including failed runs.
    with TemporaryDirectory(dir=c.data_dir) as data:
        local = replace(c, data_dir=Path(data))
        with KBStore(local.kb_db_path, cfg=local) as kb, FlatStore(local.flat_db_path) as flat:
            me = MEStore(local.me_db_path, cfg=local)
            report = _run(local, kb, me, flat, split, max_conversations, router_mode, top_k)
    folder = Path(mkdtemp(prefix="run-", dir=c.results_dir))
    _save_report(report, folder)
    logger.info("Completed run in %s", folder)
    return report


def _run(
    c: Config,
    kb: KBStore,
    me: MEStore,
    flat: FlatStore,
    split: str,
    max_conversations: int | None,
    router_mode: RouterMode,
    top_k: int,
) -> ExperimentReport:
    # ── Step 1: Load dataset ──────────────────────────────────────
    logger.info("Loading BEAM dataset (split=%s)...", split)
    conversations = load_beam(split)
    if max_conversations:
        conversations = conversations[:max_conversations]
    logger.info("Using %d conversations", len(conversations))

    # ── Step 2: Ingest into all stores ────────────────────────────
    logger.info("Ingesting into stores...")
    for i, conv in enumerate(conversations):
        t0 = time.time()
        kb_stats = ingest_conversation_kb(conv, kb)
        me_count = ingest_conversation_me(conv, me)  # Accumulates, doesn't write yet.
        flat_count = ingest_conversation_flat(conv, flat)
        elapsed = time.time() - t0
        logger.info(
            "  Conv %s (%d/%d): KB=%s, ME_pending=%d, flat=%d [%.1fs]",
            conv.conversation_id,
            i + 1,
            len(conversations),
            kb_stats,
            me_count,
            flat_count,
            elapsed,
        )

    # ME requires a single batch-ingest --create call (CLI read-only limitation).
    logger.info("Flushing ME store (single batch-ingest call)...")
    me_total = me.flush()
    expected = sum(len(conv.all_turns) for conv in conversations)
    if expected == 0 or me_total != expected or flat.count() != expected:
        raise RuntimeError(f"Expected {expected} turns, got ME={me_total}, flat={flat.count()}")
    # KB chunks are content-addressed, so repeated text shares a chunk.
    distinct = len({t.content for conv in conversations for t in conv.all_turns})
    if kb.chunk_count() != distinct:
        raise RuntimeError(f"Expected {distinct} distinct KB chunks, got {kb.chunk_count()}")

    logger.info(
        "Ingestion complete: KB=%d chunks/%d conclusions, ME=%d facts, flat=%d chunks",
        kb.chunk_count(),
        kb.conclusion_count(),
        me_total,
        flat.count(),
    )

    # ── Step 3: Run trials ────────────────────────────────────────
    trials: list[TrialResult] = []
    all_questions = [q for conv in conversations for q in conv.experiment_questions]
    keys = {(q.conversation_id, q.category, q.question) for q in all_questions}
    if not keys or len(keys) != len(all_questions):
        raise ValueError("Empty or duplicate trial keys")
    for i, question in enumerate(all_questions, 1):
        logger.info("Q %d/%d [%s]", i, len(all_questions), question.category.value)
        typed, route = retrieve_typed(question, kb=kb, me=me, router_mode=router_mode, top_k=top_k)
        control = retrieve_flat(question, flat=flat, top_k=top_k)
        for condition, context in (("typed", typed), ("flat", control)):
            answer = generate_answer(question.question, context, cfg=c)
            score, justification = score_answer(
                question.question, question.ideal_answer, answer, question.category, cfg=c
            )
            trials.append(
                TrialResult(
                    question_text=question.question,
                    ideal_answer=question.ideal_answer,
                    generated_answer=answer,
                    retrieved_context=context[:500],
                    category=question.category,
                    route=route,
                    conversation_id=question.conversation_id,
                    condition=condition,
                    score=score,
                    justification=justification,
                )
            )
    return ExperimentReport(trials=trials)


def _save_report(report: ExperimentReport, results_dir: Path) -> None:
    """Save experiment results to JSON."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # Summary.
    summary = {
        "mean_by_category": report.mean_by_category(),
        "mean_by_condition": report.mean_by_condition(),
        "mean_by_category_and_condition": report.mean_by_category_and_condition(),
        "total_trials": len(report.trials),
    }
    summary_path = results_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info("Summary saved to %s", summary_path)

    # Full trial data.
    trials_data = [
        {
            "question": t.question_text,
            "ideal_answer": t.ideal_answer,
            "generated_answer": t.generated_answer,
            "category": t.category.value,
            "route": t.route.value,
            "conversation_id": t.conversation_id,
            "condition": t.condition,
            "score": t.score,
            "justification": t.justification,
        }
        for t in report.trials
    ]
    trials_path = results_dir / "trials.json"
    trials_path.write_text(json.dumps(trials_data, indent=2))
    logger.info("Full trials saved to %s", trials_path)


# ── CLI entry point ───────────────────────────────────────────────


def main() -> None:
    """Run from command line: PYTHONPATH=src uv run python -m experiment"""
    import argparse

    parser = argparse.ArgumentParser(description="BEAM typed-routing pilot experiment")
    parser.add_argument("--split", default="100K", choices=["100K", "500K", "1M"])
    parser.add_argument(
        "--max-conversations", type=int, default=None, help="Limit conversations (for smoke tests)"
    )
    parser.add_argument("--router", default="oracle", choices=["oracle", "heuristic"])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-5s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = Config()
    report = run_experiment(
        cfg=cfg,
        split=args.split,
        max_conversations=args.max_conversations,
        router_mode=RouterMode(args.router),
        top_k=args.top_k,
    )

    # Print summary table.
    print("\n" + "=" * 60)
    print("BEAM Typed-Routing Pilot — Results")
    print("=" * 60)
    results = report.mean_by_category_and_condition()
    for cat, scores in results.items():
        delta = scores["typed"] - scores["flat"]
        print(
            f"  {cat:30s}  typed={scores['typed']:.3f}  flat={scores['flat']:.3f}  Δ={delta:+.3f}"
        )
    overall = report.mean_by_condition()
    delta_overall = overall["typed"] - overall["flat"]
    print(
        f"  {'OVERALL':30s}  typed={overall['typed']:.3f} "
        f" flat={overall['flat']:.3f}  Δ={delta_overall:+.3f}"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()
