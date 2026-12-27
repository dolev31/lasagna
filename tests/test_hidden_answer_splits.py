"""A split whose answers are hidden is never scored as if it had them.

Some benchmarks keep their test answers for a leaderboard: KILT leaves them
empty, TriviaQA writes ``<unk>``, MS MARCO ships none. ``test`` is the split a
run used when none was named, so ``lasagna benchmark run triviaqa`` scored
every answer against the string ``<unk>`` and reported the numbers (dolev31/
lasagna#119). Now an adapter says which of its splits keep their answers; a run
that is not told a split starts from the adapter's default (``test``, unless
hidden, then ``validation``), and a run asked for a hidden split stops before
any task, naming the split to use.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from lasagna import cli
from lasagna.knowledge_evaluation_sdk.benchmarks import benchmark_registry
from lasagna.knowledge_evaluation_sdk.experiment import (
    BenchmarkSpec,
    Experiment,
    ExperimentConfig,
    PipelineSweepSpec,
)

# Measured on the data the loader fetches (dolev31/lasagna#119): the sampled
# `test` questions of each carry no answer, or `<unk>` in its place.
HIDDEN_TEST_ANSWERS = (
    "kilt/nq",
    "kilt/triviaqa",
    "triviaqa",
    "ms_marco",
    "hotpotqa",
    "wiki_multihop",
)
# Their datasets have no `test` split at all: the loader refuses it.
NO_TEST_SPLIT = ("musique", "natural_questions", "squad_v2", "2wikimultihopqa")


class _Stop(Exception):
    pass


@pytest.mark.parametrize("name", HIDDEN_TEST_ANSWERS)
def test_an_adapter_says_its_test_answers_are_hidden(name):
    assert "test" in benchmark_registry.get(name).hidden_answer_splits()


@pytest.mark.parametrize("name", ["bamboogle", "popqa", "smoke", "squad_v2", "natural_questions"])
def test_a_benchmark_with_its_answers_hides_none(name):
    assert benchmark_registry.get(name).hidden_answer_splits() == []


def test_a_hidden_split_is_one_the_adapter_offers():
    """A declaration naming a split nobody can ask for would never fire."""
    for name in benchmark_registry.names():
        adapter = benchmark_registry.get(name)
        offered = adapter.available_splits()
        for split in adapter.hidden_answer_splits():
            assert split in offered, f"{name} hides {split!r} but offers {offered}"


def test_musique_offers_only_the_splits_its_dataset_has():
    """dgslibisey/MuSiQue has train and validation; the loader refused `test`."""
    assert benchmark_registry.get("musique").available_splits() == ["train", "validation"]


@pytest.mark.parametrize("name", NO_TEST_SPLIT)
def test_a_benchmark_without_a_test_split_does_not_offer_one(name):
    assert "test" not in benchmark_registry.get(name).available_splits()


@pytest.mark.parametrize("name", HIDDEN_TEST_ANSWERS + NO_TEST_SPLIT)
def test_a_run_that_names_no_split_starts_from_one_with_answers(name):
    assert benchmark_registry.get(name).default_split() == "validation"


@pytest.mark.parametrize("name", ["bamboogle", "popqa", "smoke", "beir/scifact"])
def test_every_other_default_is_what_it_was(name):
    assert benchmark_registry.get(name).default_split() == "test"


def _experiment(name, **spec):
    return Experiment(
        config=ExperimentConfig(
            name="hidden-answers",
            benchmarks=[BenchmarkSpec(name=name, **spec)],
            pipeline=PipelineSweepSpec(base_profile="speed"),
        )
    )


@pytest.mark.parametrize("name", HIDDEN_TEST_ANSWERS)
def test_a_sweep_on_a_hidden_split_stops_before_any_task_and_names_the_split(name):
    with pytest.raises(ValueError) as caught:
        _experiment(name, split="test").generate_tasks()
    message = str(caught.value)
    assert name in message and "'test'" in message
    assert "validation" in message


def test_a_sweep_on_the_split_with_answers_makes_its_tasks():
    tasks = _experiment("kilt/nq", split="validation").generate_tasks()
    assert tasks and {task.split for task in tasks} == {"validation"}


def _split_used(monkeypatch, *args):
    from lasagna.knowledge_evaluation_sdk import experiment

    seen = {}

    def fake_experiment(config):
        seen["splits"] = [spec.split for spec in config.benchmarks]
        raise _Stop

    monkeypatch.setattr(experiment, "Experiment", fake_experiment)
    result = CliRunner().invoke(cli.app, ["benchmark", "run", *args])
    return seen.get("splits"), result


@pytest.mark.parametrize("name", HIDDEN_TEST_ANSWERS)
def test_the_cli_with_no_split_runs_on_validation_and_says_so(monkeypatch, name):
    splits, result = _split_used(monkeypatch, name)
    assert splits == ["validation"], result.output
    assert "validation" in result.output and "hidden" in result.output


def test_the_cli_keeps_test_where_it_has_answers(monkeypatch):
    splits, result = _split_used(monkeypatch, "smoke")
    assert splits == ["test"], result.output
    assert "hidden" not in result.output


def test_the_cli_asked_for_a_hidden_split_stops_and_names_the_split(monkeypatch):
    splits, result = _split_used(monkeypatch, "kilt/nq", "--split", "test")
    assert splits is None, "the experiment was built for a split with no answers"
    assert result.exit_code != 0
    assert "validation" in result.output and "hidden" in result.output


def test_the_cli_takes_a_split_that_has_answers_as_it_is(monkeypatch):
    splits, _ = _split_used(monkeypatch, "kilt/nq", "--split", "train")
    assert splits == ["train"]


class _DuckAdapter:
    """What a private-data adapter is: no base class, none of the new methods."""

    def info(self):
        from lasagna.knowledge_evaluation_sdk.benchmarks import BenchmarkInfo
        from lasagna.knowledge_evaluation_sdk.benchmarks._base import (
            BenchmarkCategory,
            BenchmarkEvalMode,
        )

        return BenchmarkInfo(
            name="duck/x",
            description="an adapter written without the split methods",
            category=BenchmarkCategory.SINGLE_HOP,
            eval_mode=BenchmarkEvalMode.RETRIEVAL,
        )

    def available_splits(self):
        return ["test"]

    def available_filters(self):
        return {}


@pytest.fixture
def duck(monkeypatch):
    benchmark_registry.names()  # the built-ins first
    monkeypatch.setitem(benchmark_registry._adapters, "duck/x", _DuckAdapter())
    return "duck/x"


def test_an_adapter_without_the_split_methods_hides_nothing_and_defaults_to_test(duck):
    from lasagna.knowledge_evaluation_sdk.benchmarks._base import (
        default_split_of,
        hidden_answer_splits_of,
    )

    adapter = benchmark_registry.get(duck)
    assert hidden_answer_splits_of(adapter) == []
    assert default_split_of(adapter) == "test"


def test_benchmark_info_and_run_take_an_adapter_without_the_split_methods(monkeypatch, duck):
    info = CliRunner().invoke(cli.app, ["benchmark", "info", duck])
    assert info.exit_code == 0, info.output
    assert "Splits: test" in info.output
    splits, result = _split_used(monkeypatch, duck)
    assert splits == ["test"], result.output
