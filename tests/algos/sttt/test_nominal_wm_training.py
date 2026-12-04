"""Nominal training keeps resumable weights separate from deployable response winners."""
import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from test_latent_pretraining import physical_inputs
from unilab.algos.torch.sttt.path_following.pretraining import capture_configuration
from unilab.algos.torch.sttt.world_model.checkpoint import load_world_model, save_training_checkpoint, save_world_model
from unilab.algos.torch.sttt.world_model.response_selection import select_response_checkpoint
from unilab.algos.torch.sttt.world_model.training import train_world_model

ROOT = Path(__file__).resolve().parents[3]


def test_response_winner_is_not_physical_minimum_or_report_minimum(tmp_path, monkeypatch):
    from unilab.algos.torch.sttt.world_model import nominal_response

    policy, contract, model = physical_inputs(tmp_path)
    baseline = save_world_model(tmp_path / 'baseline.pt', model, contract)
    rows = []
    for step, physical in enumerate((0.1, 1.0, 1.01), 1):
        path = tmp_path / 'response_candidates' / str(step) / 'last.pt'
        save_training_checkpoint(path, model, contract, run_id='run', training_state={'run_id': 'run', 'optimizer_steps': step})
        rows.append({'validation': {'selection_score': physical}, 'candidate_checkpoint': str(path), 'optimizer_steps': step})

    calls = []
    def measure(*, checkpoint, split, **kwargs):
        step = 0 if checkpoint == baseline else int(checkpoint.parent.name)
        calls.append((step, split))
        return {'score': ((2., 1., .5, 0.) if split == 'selection' else (1., 0., 3., 0.))[step],
                'basis_sha256': 'shared', 'cases': [{'physical_window_sha256': split, 'direction_sha256': 'd',
                                                     'forecast_seed': kwargs['seed']}]}

    monkeypatch.setattr(nominal_response, 'evaluate_nominal_response', measure)
    report = select_response_checkpoint(history=rows, output=tmp_path, run_id='run', contract=contract,
        baseline=baseline, baseline_validation={'selection_score': .2}, policy_checkpoint=policy,
        root=ROOT, seed=42, loss_config={})
    assert report['best_step'] == 2 and report['winner_report']['score'] == 3.
    assert set(calls) == {(1, 'selection'), (2, 'selection'), (0, 'selection'), (0, 'report'), (2, 'report')}
    deployed = load_world_model(tmp_path / 'best.pt', expected_contract=contract)
    assert deployed.training_state['optimizer_steps'] == 2 and deployed.training_state['baseline_report']['score'] == 1.


def test_nominal_training_retains_exact_resume_without_publishing_ineligible_model(tmp_path):
    policy, contract, model = physical_inputs(tmp_path)
    source = OmegaConf.to_container(capture_configuration(ROOT, policy, source_overrides=[], seed=0),
                                    resolve=True, enum_to_str=True)
    for name in ('train', 'validation'):
        (tmp_path / name / 'capture.json').write_text(json.dumps({'source_config': source, 'episode_ids': [name]}))
    baseline = save_world_model(tmp_path / 'baseline.pt', model, contract)
    training = {'max_updates': 2, 'batch_size': 4, 'microbatch_size': 2, 'validation_every': 1,
                'validation_batches': 2, 'checkpoint_every': 1, 'loss': {'window_xy_tolerance': 1e-6,
                'action_consistency_scale': 1.0}}
    cfg = {'data': {'train_dirs': [str(tmp_path / 'train')], 'validation_dirs': [str(tmp_path / 'validation')]},
           'training': training, 'model': asdict(model.config), 'device': 'cpu', 'seed': 123,
           'policy_checkpoint': str(policy), 'response_selection': {'baseline_checkpoint': str(baseline)}}
    def fit(directory):
        out = tmp_path / directory
        with pytest.raises(ValueError, match='physical RMSE tolerances'):
            train_world_model({**cfg, 'output_dir': str(out)})
        assert not (out / 'best.pt').exists()
        return load_world_model(out / 'last.pt')

    full = fit('full')
    training['max_updates'] = 1
    fit('split')
    training.update(max_updates=2, resume_checkpoint=str(tmp_path / 'split' / 'last.pt'))
    split = fit('split')
    for key, value in full.model.state_dict().items():
        torch.testing.assert_close(value, split.model.state_dict()[key], atol=0., rtol=0.)
    for row in split.training_state['history']:
        assert row['validation']['action_count'] > 0 and row['validation']['action_rmse'] > 0
        assert Path(row['candidate_checkpoint']).is_file()
