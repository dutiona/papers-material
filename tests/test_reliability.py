import json
from subprocess import CompletedProcess

import pytest

from dataset.types import ChatTurn, QuestionCategory
from evaluation.llm import _parse_score_response, score_answer
from routing.me_store import MEStore, _parse_time_anchor


@pytest.mark.parametrize(
    ("rc", "out"),
    [(1, ""), (0, "not json"), (0, '{"total_ingested":0,"failed_batches":1,"total_skipped":1}')],
)
def test_failed_ingest_never_looks_like_a_result(tmp_path, monkeypatch, rc, out):
    me = MEStore(tmp_path / "me.db")
    me.ingest_turns([ChatTurn("note", 1, "1", "q", "user", "April-1")], "c")
    monkeypatch.setattr(
        "routing.me_store.subprocess.run", lambda *a, **k: CompletedProcess([], rc, out, "broken")
    )
    with pytest.raises(RuntimeError):
        me.flush()


def test_explicit_year_and_calendar_validation():
    assert _parse_time_anchor("February-28-2023") == "2023-02-28T00:00:00Z"
    assert _parse_time_anchor("February-29-2023") is None
    assert _parse_time_anchor("December-32") is None


def test_numeric_text_is_not_a_judgment():
    assert _parse_score_response("On day 3 the response stopped")[1].startswith("PARSE_ERROR")


def test_failed_judge_is_invalid(monkeypatch):
    monkeypatch.setattr("evaluation.llm._chat", lambda *a, **kw: "")
    with pytest.raises(RuntimeError):
        score_answer("q", "a", "test", QuestionCategory.TEMPORAL_REASONING)


def test_query_failure_is_not_empty(tmp_path, monkeypatch):
    me = MEStore(tmp_path / "me.db")
    monkeypatch.setattr(
        "routing.me_store.subprocess.run", lambda *a, **k: CompletedProcess([], 1, "", "failed")
    )
    with pytest.raises(RuntimeError):
        me.query("abc")


def test_experiment_does_not_score_model_outage(tmp_path, monkeypatch):
    import experiment
    from config import Config
    from dataset.types import Conversation, ProbingQuestion

    cat = QuestionCategory.CONTRADICTION_RESOLUTION
    conv = Conversation(
        "a",
        "test",
        "test",
        [[ChatTurn("signal", 1, "1", "q", "user", "")]],
        {cat: [ProbingQuestion("signal?", "yes", cat, "a")]},
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experiment, "load_beam", lambda split: [conv])
    monkeypatch.setattr(MEStore, "flush", lambda self: 1)

    def fail(*a, **kw):
        raise RuntimeError("outage")

    monkeypatch.setattr(experiment, "generate_answer", fail)
    with pytest.raises(RuntimeError, match="outage"):
        experiment.run_experiment(cfg=Config())
    assert not list(tmp_path.rglob("summary.json"))


@pytest.mark.parametrize("problem", ["missing", "duplicate", "error", "scale", "blank"])
def test_significance_rejects_invalid_pairs(problem, tmp_path):
    from analysis.significance import run

    trials = [
        dict(
            category="temporal_reasoning",
            question="q",
            conversation_id="c",
            condition=a,
            score=1.0,
            generated_answer="answer",
        )
        for a in ["typed", "flat"]
    ]
    if problem == "duplicate":
        trials += trials
    if problem == "missing":
        trials.pop()
    if problem == "error":
        trials[0]["justification"] = "PARSE_ERROR"
    if problem == "blank":
        trials[0]["generated_answer"] = "  "
    if problem == "scale":
        trials[0]["score"] = 1.5
    f = tmp_path / "inputs.json"
    f.write_text(json.dumps(trials))
    with pytest.raises(ValueError):
        run(f, tmp_path / "stats.json")
    assert not (tmp_path / "stats.json").exists()


def test_runs_preserve_archive_and_prior_outputs(tmp_path, monkeypatch):
    import experiment
    from dataset.types import Conversation, ProbingQuestion

    cat = QuestionCategory.CONTRADICTION_RESOLUTION
    conv = Conversation(
        "a",
        "test",
        "test",
        [[ChatTurn("signal", 1, "1", "q", "user", "")]],
        {cat: [ProbingQuestion("signal?", "yes", cat, "a")]},
    )
    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "results"
    archive.mkdir()
    (archive / "trials.json").write_text("archive")
    monkeypatch.setattr(experiment, "load_beam", lambda split: [conv])
    monkeypatch.setattr(MEStore, "flush", lambda self: 1)
    monkeypatch.setattr(experiment, "generate_answer", lambda *a, **kw: "answer")
    monkeypatch.setattr(experiment, "score_answer", lambda *args, **kw: (1.0, "ok"))
    for _ in range(2):
        result = experiment.run_experiment()
        assert len(result.trials) == 2
    assert (archive / "trials.json").read_text() == "archive"
    reports = list(archive.glob("run-*/trials.json"))
    assert len(reports) == 2
    for path in reports:
        assert {r["condition"] for r in json.loads(path.read_text())} == {"typed", "flat"}
    assert not list(tmp_path.rglob("*.db"))


def test_judge_recovers_on_second_attempt(monkeypatch):
    replies = iter(["reasoning about day 2", "SCORE: 3\nJUSTIFICATION: Minor omission."])
    monkeypatch.setattr("evaluation.llm._chat", lambda *a, **kw: next(replies))
    assert score_answer("q", "a", "answer", QuestionCategory.TEMPORAL_REASONING) == (
        0.75,
        "Minor omission.",
    )


@pytest.mark.parametrize(
    ("content", "reason"), [("", "stop"), ("   ", "stop"), ("partial", "length"), (None, "length")]
)
def test_incomplete_answer_retries_once(monkeypatch, caplog, content, reason):
    import httpx

    from evaluation.llm import generate_answer

    budgets = []

    def completion(url, json, **kwargs):
        budgets.append(json["max_tokens"])
        text, finish = (content, reason) if len(budgets) == 1 else ("17 days", "stop")
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"message": {"content": text}, "finish_reason": finish}],
                "usage": {"completion_tokens": 1024},
            },
        )

    monkeypatch.setattr(httpx, "post", completion)
    assert generate_answer("when?", "excerpt") == "17 days"
    assert budgets == [1024, 2048]
    assert f"finish_reason={reason}" in caplog.text and "completion_tokens=1024" in caplog.text


def test_answer_repeated_failure_stops(monkeypatch):
    import httpx

    from evaluation.llm import generate_answer

    calls = []

    def completion(url, **kwargs):
        calls.append(url)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
        )

    monkeypatch.setattr(httpx, "post", completion)
    with pytest.raises(RuntimeError, match="finish_reason=length"):
        generate_answer("when?", "excerpt")
    assert len(calls) == 2
