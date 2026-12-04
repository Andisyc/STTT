"""Choose a deployment WM using nominal paired responses, not the training objective."""
from __future__ import annotations

import math
from pathlib import Path

from .checkpoint import load_world_model, save_training_checkpoint


def select_response_checkpoint(*, history, output: Path, run_id: str, contract, baseline: Path,
                               baseline_validation, policy_checkpoint: Path, root: Path,
                               seed: int, loss_config):
    from .nominal_response import evaluate_nominal_response

    kwargs = dict(root=root, seed=seed, policy_checkpoint=policy_checkpoint,
                  xy_tolerance=loss_config.get('window_xy_tolerance', .01),
                  yaw_tolerance=loss_config.get('window_yaw_tolerance', .02))
    # selection_score is the worst physical RMSE divided by its prespecified tolerance.
    # The old WM is a comparator, not a reason to relax those tolerances after training.
    eligible = [row for row in history if row['validation']['selection_score'] <= 1.]
    if not eligible:
        raise ValueError('No WM validation candidate meets all physical RMSE tolerances; '
                         'last.pt and candidates retained, no deployment checkpoint selected')

    def measure(path, split):
        result = evaluate_nominal_response(checkpoint=path, split=split, **kwargs)
        if not math.isfinite(result['score']) or result['score'] < 0:
            raise ValueError(f'invalid nominal response score: {path}')
        return result

    def paired(path, split, reference):
        result = measure(path, split)
        def identity(item):
            return item['basis_sha256'], [(c['physical_window_sha256'], c['direction_sha256'], c['forecast_seed'])
                                          for c in item['cases']]
        if identity(result) != identity(reference):
            raise ValueError(f'{split} response measurements do not share source windows and perturbations')
        return result

    baseline_selection = measure(baseline, 'selection')
    scores = []
    for row in eligible:
        step = row['optimizer_steps']
        path = _candidate_path(row, output)
        scored = paired(path, 'selection', baseline_selection)
        scores.append((scored['score'], step, path, scored))
    _, step, path, _ = min(scores, key=lambda item: item[:2])
    winner = load_world_model(path, expected_contract=contract)
    if winner.training_state['run_id'] != run_id or winner.training_state['optimizer_steps'] != step:
        raise ValueError('nominal response winner does not match the validation run/step')
    baseline_report = measure(baseline, 'report')
    report = {'selection_metric': 'nominal_paired_response', 'best_step': step,
              'baseline_validation': baseline_validation,
              'baseline_selection': baseline_selection,
              'candidate_selection': [{'optimizer_steps': s, **metrics} for _, s, _, metrics in scores],
              'baseline_report': baseline_report, 'winner_report': paired(path, 'report', baseline_report)}
    save_training_checkpoint(output / 'best.pt', winner.model, contract, run_id=run_id,
                             training_state={**winner.training_state, **report})
    return report


def _candidate_path(row, output):
    # Relative lookup also works when a run directory moves between machines. Exact
    # resume into a different output directory may still refer to the source run.
    path = Path(row['candidate_checkpoint'])
    local = output / 'response_candidates' / str(row['optimizer_steps']) / 'last.pt'
    return local if local.is_file() else path
