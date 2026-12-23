"""The starting model is a fixed version of its repository, whose main branch now holds RL-trained weights."""
from conlang_rl.models import DEFAULT_MODEL, run_model, split_model


def test_default_model_is_the_sft_version():
    assert split_model(DEFAULT_MODEL) == ("EastonS/qwen3-1.7b-conlang", "v1-sft")


def test_model_without_a_version_has_no_revision():
    assert split_model("Qwen/Qwen3-0.6B") == ("Qwen/Qwen3-0.6B", None)


def test_local_folder_with_an_at_sign_is_not_split(tmp_path):
    folder = tmp_path / "model@home"
    folder.mkdir()
    assert split_model(str(folder)) == (str(folder), None)


def test_runs_recorded_before_the_pin_use_the_sft_version():
    # their adapters were trained on v1-sft; main already contains run 2's update
    assert run_model({"model": "EastonS/qwen3-1.7b-conlang"}) == DEFAULT_MODEL
    assert run_model({}) == DEFAULT_MODEL


def test_run_model_keeps_other_models_and_explicit_versions():
    assert run_model({"model": "Qwen/Qwen3-0.6B"}) == "Qwen/Qwen3-0.6B"
    assert run_model({"model": "EastonS/qwen3-1.7b-conlang@main"}) == "EastonS/qwen3-1.7b-conlang@main"
