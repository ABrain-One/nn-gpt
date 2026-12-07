"""Dataset selection: prompts built from the real LEMUR database (no mocks).

Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest test/test_max_accuracy_per_dataset.py -s
"""
import sys
import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ab.nn.api as lemur
from ab.nn.util.Const import db_file
from ab.gpt.act.tune.classification.Eval import evaluate_epoch
from ab.gpt.util.Const import new_out_file
from ab.gpt.util.prompt.NNGenPrompt import NNGenPrompt
from ab.gpt.util.data.DatasetCompareBuilder import (
    build_dataset_selection_data,
    compute_max_accuracy_per_dataset,
    format_max_accuracy_table,
)


class PromptTextRenderer:
    def apply_chat_template(self, messages, tokenize=False):
        return "\n".join(
            f"{message['role']}: {message['content']}" for message in messages
        )


def test_missing_database_schema_initialization():
    with TemporaryDirectory() as temp_dir:
        startup_check = r'''
import sys
from pathlib import Path
import ab.nn.util.Const as const

root = Path(sys.argv[1])
const.db_dir = root / "db"
const.db_file = const.db_dir / "ab.nn.db"
const.stat_dir = root / "stat"
const.stat_train_dir = const.stat_dir / "train"
const.stat_nn_dir = const.stat_dir / "nn"
const.stat_run_tflite_fp32_dir = const.stat_dir / "run" / "tflite" / "fp32"
const.stat_run_tflite_int8_dir = const.stat_dir / "run" / "tflite" / "int8"
const.stat_run_pt_dir = const.stat_dir / "run" / "pt"
const.stat_train_dir.mkdir(parents=True)

import ab.nn.api as api
from ab.nn.util.db import Read

assert api.data.__module__ == "ab.nn.api"
assert api.DB_Read.data is Read.data
assert const.db_file.is_file()
assert api.data(task="img-classification").empty
print("API import initialized the isolated database and returned no fabricated rows")
'''
        result = subprocess.run(
            [sys.executable, "-c", startup_check, temp_dir],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "initialized the isolated database" in result.stdout


def test_real_database_generates_generic_prompts():
    assert db_file.is_file(), f"Database was not initialized at {db_file}"
    database_state = (db_file.stat().st_size, db_file.stat().st_mtime_ns)

    real_data = lemur.data(
        only_best_accuracy=True,
        task="img-classification",
        metric="acc",
        epoch=5,
    )
    assert not real_data.empty, "No real image-classification accuracy records found"

    max_accuracy = compute_max_accuracy_per_dataset(real_data, ["dataset"])
    assert max_accuracy, "Could not calculate per-dataset accuracy baselines"
    assert all(value > 0 for value in max_accuracy.values())
    print("\nMax accuracy per dataset at epoch 5 (from the database):")
    print(format_max_accuracy_table(max_accuracy))

    prompt_config = ROOT / "ab/gpt/conf/prompt/train/NN_dataset_compare_code_based.json"
    config = json.loads(prompt_config.read_text())['dataset_comparison']
    assert any(
        item.get('para') == 'datasets' and item.get('value') == 'datasets'
        for item in config['input_list']
    )
    assert config['max_prm'] == ['dataset']
    assert config['output_type'] == 'dataset_selection'
    assert any(
        item.get('para') == 'dataset_details'
        and item.get('value') == 'dataset_details'
        for item in config['input_list']
    )

    generator = NNGenPrompt(
        max_len=8192,
        tokenizer=PromptTextRenderer(),
        prompts_path=prompt_config,
    )
    prompts = generator.get_raw_dataset(
        only_best_accuracy=True,
        n_training_prompts=5,
    )
    assert len(prompts) == 5, f"Expected 5 prompts, generated {len(prompts)}"

    comparison_rows = build_dataset_selection_data(config, data=real_data)
    # Different networks have different numbers of datasets and different best datasets.
    assert comparison_rows['dataset_count'].nunique() > 1
    assert comparison_rows['better_dataset'].nunique() > 1
    print("\nHow often each dataset is the correct answer:")
    print(comparison_rows['better_dataset'].value_counts().to_string())

    # Recompute the target for some networks independently from the raw database rows.
    for _, comparison_row in comparison_rows.head(20).iterrows():
        candidates = comparison_row['datasets'].split(', ')
        assert comparison_row['dataset_count'] == len(candidates) >= 2
        expected_scores = {
            dataset: real_data.loc[
                (real_data['nn'] == comparison_row['nn'])
                & (real_data['dataset'] == dataset),
                'accuracy',
            ].max() / max_accuracy[dataset]
            for dataset in candidates
        }
        assert comparison_row['better_dataset'] == max(expected_scores, key=expected_scores.get)
        for dataset, score in comparison_row['candidate_scores'].items():
            assert abs(score['normalized_accuracy'] - expected_scores[dataset]) < 1e-9
            assert 0 < score['normalized_accuracy'] <= 1 + 1e-9

    for _, prompt_row in prompts.iterrows():
        instruction = prompt_row["instruction"]
        response = prompt_row["response"].strip()
        candidate_line = next(
            line for line in instruction.splitlines()
            if line.startswith("Candidate datasets:")
        )
        candidates = [
            name.strip()
            for name in candidate_line.split(":", 1)[1].split(",")
        ]

        assert len(candidates) >= 2
        assert len(candidates) == len(set(candidates))
        assert set(candidates).issubset(set(real_data['dataset']))
        assert response in candidates

        prompt_header = instruction.split("Neural network code:", 1)[0]
        details = "\n".join(
            line for line in prompt_header.split("Dataset parameters:", 1)[1].splitlines()
            if line.startswith("- ")
        )
        assert len(details.splitlines()) == len(candidates)
        for dataset in candidates:
            assert f"- {dataset}: training images =" in details
        assert "image size =" in details
        assert "channels =" in details
        assert "classes =" in details
        # The answer must not leak: no measured accuracy values in the prompt.
        assert "%" not in prompt_header
        assert "accuracy" not in details
        assert not re.search(r"\b0\.\d{3,}", prompt_header)

        assert not re.search(r"\{[^{}]+\}", prompt_header)
        assert "{better_dataset}" not in response
        assert "dataset_1" not in instruction and "dataset_2" not in instruction
        assert "classification" not in instruction.lower()

    assert database_state == (db_file.stat().st_size, db_file.stat().st_mtime_ns)

    comparison_row = comparison_rows.iloc[0]
    with TemporaryDirectory() as temp_dir:
        model_dir = Path(temp_dir) / "B0"
        model_dir.mkdir()
        (model_dir / new_out_file).write_text(comparison_row["better_dataset"])
        comparison_row.to_pickle(model_dir / "dataframe.df")

        evaluation = evaluate_epoch(Path(temp_dir))

        assert evaluation["total"] == 1
        assert evaluation["correct"] == 1
        assert evaluation["dataset_selection_accuracy"] == 1.0
        assert evaluation["mean_selected_vs_best"] == 1.0
        assert len(evaluation["results"][0]["datasets"]) == comparison_row["dataset_count"]

    print(
        f"\nVerified real-DB prompt generation: {len(prompts)} prompts; "
        f"example instruction has {len(prompts.iloc[0]['instruction'])} characters"
    )


if __name__ == "__main__":
    test_missing_database_schema_initialization()
    test_real_database_generates_generic_prompts()
    print("Real database prompt tests passed")
