"""Validate the LLM's selected dataset against the normalized-accuracy target."""
import json, os
from pathlib import Path
import pandas as pd

from ab.gpt.util.Const import new_out_file

import re

def extract_answer(llm_output: str, valid_datasets: list) -> str | None:
    """Find the first valid dataset name mentioned in the LLM output.

    Three passes in order of strictness:
    1. Exact match — handles clean one-word responses.
    2. Whole-word regex — avoids prefix confusion (e.g. "cifar-10" inside "cifar-100").
    3. Normalized whole-word regex — handles hyphens/underscores written as spaces.
    """
    if not llm_output:
        return None
    text = llm_output.strip().lower()

    # Pass 1: exact match
    for ds in valid_datasets:
        if text == ds.lower():
            return ds

    # Pass 2: whole-word regex match
    for ds in valid_datasets:
        if re.search(r'\b' + re.escape(ds.lower()) + r'\b', text):
            return ds

    # Pass 3: normalized whole-word match (hyphens/underscores → spaces)
    text_normalized = text.replace('-', ' ').replace('_', ' ')
    for ds in valid_datasets:
        ds_normalized = ds.lower().replace('-', ' ').replace('_', ' ')
        if re.search(r'\b' + re.escape(ds_normalized) + r'\b', text_normalized):
            return ds

    return None


def evaluate_epoch(models_base_dir: Path) -> dict:
    """
    Compare each selected dataset with the database-derived best_dataset target.
    Writes one evaluation result per model and returns aggregate exact-match stats.
    """
    results = []

    for model_id in sorted(os.listdir(models_base_dir)):
        model_dir = models_base_dir / model_id
        if not model_dir.is_dir():
            continue

        out_file = model_dir / new_out_file
        df_file  = model_dir / 'dataframe.df'

        if not out_file.exists():
            print(f'  [DatasetSelectionEval] No output file for {model_id}, skipping.')
            continue
        if not df_file.exists():
            print(f'  [DatasetSelectionEval] No dataframe.df for {model_id}, skipping.')
            continue

        try:
            raw_output   = out_file.read_text()
            # Strip prompt leakage: keep only text after the response marker
            for marker in ('### Response:', '<|im_start|>assistant', '<|assistant|>', '[/INST]'):
                if marker in raw_output:
                    raw_output = raw_output.split(marker, 1)[-1]
                    break
            # Strip reasoning block emitted by thinking models (e.g. OlympicCoder, DeepSeek-R1)
            # Keep only text after </think>; if no </think>, use the full output as-is
            if '</think>' in raw_output:
                raw_output = raw_output.split('</think>', 1)[-1]
            llm_output   = raw_output.strip()
            origdf       = pd.read_pickle(df_file)
            ground_truth = origdf.get('better_dataset')
            dataset_list = origdf.get('datasets')
            valid = [
                dataset.strip()
                for dataset in str(dataset_list or '').split(',')
                if dataset.strip()
            ]
            predicted = extract_answer(llm_output, valid)
            correct   = bool(predicted and ground_truth and predicted == ground_truth)

            # How good was the chosen dataset? 1.0 = the best one, 0.0 = no valid answer.
            scores = origdf.get('candidate_scores')
            selected_norm_acc = 0.0
            if isinstance(scores, dict) and predicted in scores:
                best_norm_acc = max(s['normalized_accuracy'] for s in scores.values())
                if best_norm_acc > 0:
                    selected_norm_acc = scores[predicted]['normalized_accuracy'] / best_norm_acc

            per_model = {
                'model_id':     model_id,
                'predicted':    predicted,
                'ground_truth': ground_truth,
                'correct':      correct,
                'selected_vs_best': round(selected_norm_acc, 4),
                'datasets':     valid,
                'raw_output':   llm_output[:200] if llm_output else '',
            }
            results.append(per_model)

            with open(model_dir / 'dataset_selection_eval.json', 'w') as f:
                json.dump(per_model, f, indent=4)

            status = '✓' if correct else '✗'
            print(
                f'  [{status}] {model_id}: predicted={predicted!r}  truth={ground_truth!r}  '
                f'selected/best={selected_norm_acc:.3f}'
            )

        except Exception as e:
            print(f'  [DatasetSelectionEval] Error for {model_id}: {e}')

    total    = len(results)
    n_correct = sum(1 for r in results if r['correct'])
    accuracy = n_correct / total if total > 0 else 0.0

    mean_selected_vs_best = (
        sum(r['selected_vs_best'] for r in results) / total if total > 0 else 0.0
    )

    # accuracy           = share of networks where the LLM picked exactly the best dataset
    # selected_vs_best   = normalized accuracy of the picked dataset / that of the best dataset,
    #                      averaged (1.0 = always best; a near miss still gets partial credit)
    print(
        f'\n  [DatasetSelectionEval] Exact-match selection rate: '
        f'{n_correct}/{total} = {accuracy:.3f}'
    )
    print(
        f'  [DatasetSelectionEval] Mean normalized accuracy of selected / best dataset: '
        f'{mean_selected_vs_best:.3f}'
    )
    return {
        'accuracy': accuracy,
        'dataset_selection_accuracy': accuracy,
        'mean_selected_vs_best': mean_selected_vs_best,
        'correct': n_correct,
        'total': total,
        'results': results,
    }
