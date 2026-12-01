"""Build dataset-selection prompt data from the LEMUR database.

This is the one place that takes information from the database and turns it
into the columns used by the dataset-selection prompt
(conf/prompt/*/NN_dataset_compare_code_based.json).

For every neural network that was trained on at least two datasets:
  * the prompt gets the candidate datasets and their parameters
    (training images, image size, channels, classes) -- NO accuracy values;
  * internally, the normalized accuracy
        normalized_accuracy = accuracy / max accuracy on that dataset
    is computed per candidate, and the dataset with the highest normalized
    accuracy becomes the expected answer (`better_dataset`).
The accuracy values are kept in `candidate_scores` / `score_summary` so they
can be printed and checked. They reach the prompt only if a config explicitly
uses the `dataset_scores` column (e.g. NN_dataset_compare_normalized_acc.json).
"""
import json
from pathlib import Path

import pandas as pd
from pandas import DataFrame

import ab.nn.api as lemur

from ab.gpt.util.Const import DEFAULT_NN_PREFIXES

DATASET_META_PATH = Path(__file__).resolve().parents[2] / 'conf' / 'dataset_meta.json'
DATASET_PARAMETERS = ('num_train_images', 'img_size', 'num_channels', 'num_classes')
CANDIDATE_GROUP_COLUMNS = ['task', 'metric', 'nn', 'epoch']


def load_dataset_metadata(path: Path = DATASET_META_PATH) -> dict:
    return json.loads(Path(path).read_text())


def _grouping_from_config(config: dict) -> list:
    """`max_prm` lists the columns the maximum accuracy is grouped by, e.g. ["dataset"]."""
    grouping = config.get('max_prm') or ['dataset']
    if isinstance(grouping, str):
        grouping = [grouping]
    grouping = list(grouping)
    if 'dataset' not in grouping:
        raise ValueError(f"'max_prm' must contain 'dataset', got {grouping!r}")
    return grouping


def compute_max_accuracy_per_dataset(data: DataFrame, grouping=('dataset',)) -> dict:
    """Return the maximum accuracy in `data` for every group of `grouping` columns.

    With grouping ['dataset'] the result is {dataset: max_accuracy}, e.g.
    {'mnist': 0.994, 'cifar-10': 0.81, ...}. With more columns the keys are tuples.
    """
    grouping = list(grouping)
    missing = set(grouping + ['accuracy']).difference(data.columns)
    if missing:
        raise ValueError(f'Database data is missing columns: {sorted(missing)}')
    maxima = data.groupby(grouping)['accuracy'].max()
    return {key: float(value) for key, value in maxima.items() if pd.notna(value)}


def fetch_dataset_selection_records(config: dict) -> DataFrame:
    """One database call: best accuracy per (task, dataset, metric, nn, epoch)."""
    comparison = config.get('dataset_collection') or {}
    task = config.get('task')
    metric = comparison.get('metric', 'acc')
    epoch = comparison.get('epoch', 5)
    data = lemur.data(only_best_accuracy=True, task=task, metric=metric, epoch=epoch)
    if data.empty:
        raise ValueError(
            f'No database records found for task={task!r}, metric={metric!r}, epoch={epoch!r}'
        )
    return data


def build_dataset_selection_data(config: dict, data: DataFrame = None) -> DataFrame:
    """Return one row per neural network with >= 2 datasets, ready for the prompt.

    Prompt columns:   nn_code, epoch, datasets, dataset_details,
                      dataset_scores (normalized accuracies; only for configs that want them)
    Target column:    better_dataset
    Internal columns: dataset_count, candidate_scores, score_summary
    """
    if data is None:
        data = fetch_dataset_selection_records(config)
    grouping = _grouping_from_config(config)

    # The maximum is taken over ALL networks in the database, before any nn_prefixes filter.
    max_accuracy = compute_max_accuracy_per_dataset(data, grouping)

    nn_prefixes = tuple(config.get('nn_prefixes') or DEFAULT_NN_PREFIXES)
    if nn_prefixes:
        data = data[data['nn'].astype(str).str.startswith(nn_prefixes)]

    metadata = load_dataset_metadata()
    skipped_datasets = set()
    rows = []

    for _, group in data.groupby(CANDIDATE_GROUP_COLUMNS, dropna=False, sort=False):
        candidates = []
        for dataset, dataset_rows in group.groupby('dataset', sort=False):
            meta = metadata.get(dataset)
            if meta is None or any(field not in meta for field in DATASET_PARAMETERS):
                skipped_datasets.add(dataset)
                continue
            first = dataset_rows.iloc[0]
            key = first['dataset'] if len(grouping) == 1 else tuple(first[c] for c in grouping)
            best = max_accuracy.get(key)
            accuracy = dataset_rows['accuracy'].max()
            if pd.isna(accuracy) or best is None or best <= 0:
                continue
            candidates.append({
                'dataset': dataset,
                'accuracy': float(accuracy),
                'max_accuracy': best,
                'normalized_accuracy': float(accuracy) / best,
                'meta': meta,
            })

        if len(candidates) < 2:
            continue

        candidates.sort(key=lambda c: str(c['dataset']))
        best_candidate = max(candidates, key=lambda c: c['normalized_accuracy'])

        row = group.iloc[0].to_dict()
        # These belong to a single dataset of the group and would be misleading here.
        for column in ('dataset', 'accuracy', 'duration'):
            row.pop(column, None)

        row['datasets'] = ', '.join(str(c['dataset']) for c in candidates)
        row['dataset_details'] = '\n'.join(
            f"- {c['dataset']}: training images = {c['meta']['num_train_images']:,}, "
            f"image size = {c['meta']['img_size']}x{c['meta']['img_size']}, "
            f"channels = {c['meta']['num_channels']}, "
            f"classes = {c['meta']['num_classes']}"
            for c in candidates
        )
        row['dataset_scores'] = '\n'.join(
            f"- {c['dataset']}: normalized accuracy = {c['normalized_accuracy']:.4f}"
            for c in candidates
        )
        row['dataset_count'] = len(candidates)
        row['better_dataset'] = best_candidate['dataset']
        row['candidate_scores'] = {
            c['dataset']: {
                'accuracy': c['accuracy'],
                'max_accuracy': c['max_accuracy'],
                'normalized_accuracy': c['normalized_accuracy'],
            }
            for c in candidates
        }
        row['score_summary'] = '\n'.join(
            f"  {c['dataset']:<14} accuracy {c['accuracy'] * 100:6.2f}% / "
            f"max {c['max_accuracy'] * 100:6.2f}% = normalized {c['normalized_accuracy']:.4f}"
            + ('   <- best' if c is best_candidate else '')
            for c in candidates
        )
        rows.append(row)

    if skipped_datasets:
        print(
            f'[WARNING] Skipped datasets without parameters in {DATASET_META_PATH.name}: '
            f'{sorted(map(str, skipped_datasets))}'
        )
    if not rows:
        raise ValueError('No neural networks have at least two datasets with known parameters')

    return DataFrame.from_records(rows)


def format_max_accuracy_table(max_accuracy: dict) -> str:
    return '\n'.join(
        f'  {str(key):<14} {value * 100:6.2f}%' for key, value in sorted(max_accuracy.items(), key=str)
    )
