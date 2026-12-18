"""Offline paired-WM regressions: native FADA/WM modules, no physics or external weights."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from test_latent_pretraining import physical_inputs

from unilab.algos.torch.distill.fada.checkpoint import _canonical_state_dict_sha256
from unilab.algos.torch.distill.fada.model import FADAArchitectureConfig, FADAPlannerIDMPolicy
from unilab.algos.torch.distill.fada.runtime_policy import FADAFutureQuery
from unilab.algos.torch.sttt.path_following.planner_lora import (
    adapter_parameters,
    inject_planner_lora,
)
from unilab.algos.torch.sttt.path_following.pretraining import capture_configuration
from unilab.algos.torch.sttt.world_model.action_supervision import action_decision_mask
from unilab.algos.torch.sttt.world_model.checkpoint import (
    canonical_contract,
    load_world_model,
    save_world_model,
)
from unilab.algos.torch.sttt.world_model.paired_capture import (
    _calibrate_edit,
    _perturb_commands,
    _track_schedule,
)
from unilab.algos.torch.sttt.world_model.paired_data import (
    factual_batch,
    nominal_sampler,
    prepare_forks,
    take,
)
from unilab.algos.torch.sttt.world_model.paired_edits import (
    apply_edits,
    blank_edit,
    edit_mask,
    initialize_edit,
)
from unilab.algos.torch.sttt.world_model.paired_evaluation import _group_scores
from unilab.algos.torch.sttt.world_model.paired_planner_evaluation import (
    _planner_step,
    _planner_windows,
    _schedule,
    _tracking,
)
from unilab.algos.torch.sttt.world_model.paired_response import (
    paired_predictions,
    paired_response_loss,
)
from unilab.algos.torch.sttt.world_model.paired_training import _rollout, train_arms

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def cpu():
    threads = torch.get_num_threads()
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.set_num_threads(1)
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(145)
            yield
    finally:
        torch.set_num_threads(threads)
        torch.backends.mha.set_fastpath_enabled(fastpath)


@pytest.fixture
def config():
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'conf/sttt')):
        return compose(config_name='paired_world_model_server')


@pytest.fixture
def inputs(tmp_path):
    path, contract, model = physical_inputs(tmp_path)
    # Keep the production attention width and history, but use a smaller network for CPU gradients.
    arch = FADAArchitectureConfig(66, 29, 3, 'g1_fada_state_v2', planner_layers=2, prediction_horizon=3,
                                  idm_encoder_layers=1, idm_decoder_layers=1, feedforward_dim=32)
    policy = FADAPlannerIDMPolicy(arch).eval()
    payload = torch.load(path, weights_only=True)
    payload.update(architecture=asdict(arch), planner_state_dict=policy.planner.state_dict(),
                   idm_state_dict=policy.idm.state_dict(), idm_sha256=_canonical_state_dict_sha256(policy.idm.state_dict()))
    torch.save(payload, path)
    contract['data'].update(history_length=30, window_steps=10)
    contract['source']['checkpoint_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    initial = save_world_model(tmp_path / 'initial.pt', model, contract)
    return path, initial, _rollout(load_world_model(initial), path)


def _rows(policy):
    kind = torch.tensor([0, 3, 1, 3]).repeat_interleave(3)
    n = len(kind)
    origin = torch.arange(4).repeat_interleave(3)
    persistent = origin >= 2
    edits = blank_edit(policy).repeat(n, 2, 1)
    for i, k in enumerate(kind.tolist()):
        mask = edit_mask(policy, k)
        if persistent[i]:
            edits[i, 0, mask] = .01 * (k + 1)
        edits[i, 1] = edits[i, 0] + torch.randn_like(edits[i, 0]) * mask * .02
    return dict(origin=origin, kind=kind, persistent=persistent, edits=edits,
                commands=torch.tensor([.25, 0., .4]).repeat(n, 2, 40, 1),
                obs=torch.randn(4, 30, 66)[origin] * .1, source=torch.zeros(n, 30, 29),
                valid=torch.ones(n, 30, dtype=torch.bool), ego=torch.zeros(n, 30, 3),
                ego_valid=torch.ones(n, 30, 1, dtype=torch.bool), ego_age=torch.zeros(n, 30, 1),
                delta=torch.randn(n, 2, 40, 3) * .002, actions=torch.randn(n, 2, 40, 29) * .01,
                body=torch.randn(n, 2, 40, 66) * .01)


def test_mixed_batch_matches_deployment_lora_values_and_derivatives(inputs):
    _, _, rollout = inputs
    policy = rollout.policy
    native = deepcopy(policy)
    inject_planner_lora(native, rank=2, alpha=2.)
    rows = _rows(policy)
    edits = rows['edits'][[0, 3, 6], 1].requires_grad_()
    obs = rows['obs'][[0, 3, 6]]
    cmd = rows['commands'][:3, 0, :1]
    mask = edit_mask(policy, 3)
    with torch.no_grad():
        original = policy.planner(obs, cmd[:, 0])
        torch.nn.utils.vector_to_parameters(edits[1, mask].detach(), adapter_parameters(native).values())
    expected = native.planner(obs[1:2], cmd[1:2, 0])
    with apply_edits(policy, cmd, edits):
        observed = policy.planner(obs, cmd[:, 0])
    torch.testing.assert_close(observed[1:2], expected, atol=2e-6, rtol=1e-5)
    direction = torch.randn_like(expected)
    grad = torch.autograd.grad((observed[1:2] * direction).sum(), edits)[0]
    ref = torch.autograd.grad((expected * direction).sum(), tuple(adapter_parameters(native).values()))
    torch.testing.assert_close(grad[1, mask], torch.cat([g.flatten() for g in ref]), atol=3e-6, rtol=2e-4)
    assert not grad[[0, 2]].any() and grad[1, mask].norm() > 0
    assert ((observed.detach() - original).abs().amax((1, 2)) > 1e-4).all()
    with pytest.raises(RuntimeError, match='did not consume'):
        with apply_edits(policy, cmd, edits):
            pass
    torch.testing.assert_close(policy.planner(obs, cmd[:, 0]), original, rtol=0, atol=0)


def test_nonzero_base_and_common_random_streams_preserve_physical_horizon_scaling(inputs):
    _, _, rollout = inputs
    rows = take(_rows(rollout.policy), slice(9, 10))
    rows['edits'][:, 1] = rows['edits'][:, 0]
    for key in ('body', 'actions'):
        rows[key][:, 1] = rows[key][:, 0]
    rows['delta'].zero_()
    rows['delta'][:, 1, :, 0] = .01 / 40
    before = torch.get_rng_state()
    with torch.no_grad():
        loss = paired_response_loss(rollout, rows, seed=81, draws=2)
        assert float(loss['ground']) == pytest.approx(1 / 3, rel=1e-5)
        assert float(loss['body']) == float(loss['action']) == 0.
        assert torch.equal(before, torch.get_rng_state())
        _, _, actions = paired_predictions(rollout, rows, seed=81, draws=2, train_wm=False)
        with apply_edits(rollout.policy, rows['commands'][:, 0, :1], rows['edits'][:, 0]):
            first = rollout.policy_step(rows['obs'], rows['source'], rows['valid'], rows['commands'][:, 0, 0])[1]
        torch.testing.assert_close(actions[:, 0, 0], first)
    rows['edits'][:, 1] = 0.
    assert not action_decision_mask(factual_batch(rollout, rows, 0)).any()
    paired_response_loss(rollout, rows, seed=81)['loss'].backward()
    for module in (rollout.model.posterior_net, rollout.model.prior_net, rollout.model.motion_head):
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0 for p in module.parameters())
    assert all(p.grad is None for p in rollout.policy.parameters())


def test_capture_interventions_are_relative_to_current_planner(inputs):
    _, _, r = inputs
    rng = np.random.default_rng(78)
    bounds = torch.tensor([[-1., -1., -1.], [1., 1., 1.]])
    prefix, blocks = _track_schedule(rng, bounds, True)
    assert len(prefix) >= 30 + 80 and len(blocks) == 6
    row = take(_rows(r.policy), slice(0, 1))
    generator = torch.Generator().manual_seed(61)
    for kind in (0, 1, 3):
        current = blank_edit(r.policy)
        command = blocks[0][:1]
        previous = r.policy.planner(row['obs'], command)
        for _ in range(2):
            query = FADAFutureQuery(row['obs'], row['source'], command, row['valid'], previous, r.preprocessing, r.profile)
            current = _calibrate_edit(r.policy, query, current, kind, generator, .04)
            with apply_edits(r.policy, command[None], current[None]):
                changed = r.policy.planner(row['obs'], command)
            assert .015 <= (changed - previous)[..., 6:35].abs().max() / r.position_scale <= .08
            previous = changed
        query = FADAFutureQuery(row['obs'], row['source'], command, row['valid'], previous, r.preprocessing, r.profile)
        alternative = _perturb_commands(r.policy, query, blocks[0], current, bounds, rng, .04)
        torch.testing.assert_close(alternative[-1], blocks[0][-1])
        assert not torch.equal(alternative[0], command[0])


def test_group_selection_balances_rare_conditions_and_shuffles_only_siblings():
    origin = torch.arange(7).repeat_interleave(3)
    kind = torch.tensor([0, 1, 3, 1, 3, 2, 2])[origin]
    persistent = origin >= 3
    truth = torch.randn(len(origin), 3, 3)
    predicted = truth.clone()
    predicted[origin == 4] = 0
    predicted[kind == 2] *= -20
    report, shuffle = _group_scores(predicted, truth, origin, kind, persistent)
    assert report['selection_score'] == pytest.approx(.25)
    assert report['groups']['lora']['persistent']['10']['relative_sse'] == pytest.approx(1.)
    assert (origin[shuffle] == origin).all() and (shuffle != torch.arange(len(origin))).all()


def test_old_captures_rejected_and_only_nominal_training_episodes_mixed(tmp_path, config):
    policy, contract, _ = physical_inputs(tmp_path)
    source = OmegaConf.to_container(capture_configuration(ROOT, policy, source_overrides=[], seed=0),
                                    resolve=True, enum_to_str=True)
    for name in ('train', 'validation'):
        (tmp_path / name / 'capture.json').write_text(json.dumps({'source_config': source, 'episode_ids': [name]}))
    config.paired.nominal_capture_root = str(tmp_path)
    sampler, info = nominal_sampler(config, tmp_path, canonical_contract(contract))
    assert sampler is not None and info['captures'] == 1
    assert all(Path(path).parent.name == 'train' for path, _ in sampler.sample(5).origins)
    config.paired.capture_dir = str(tmp_path)
    (tmp_path / 'manifest.json').write_text(json.dumps({'identity': {'horizon': 40}}))
    with pytest.raises(ValueError, match='capture setup differs'):
        prepare_forks(tmp_path, policy, policy, tmp_path, config.seed, config.paired)


def test_matched_arms_restore_warmup_and_publish_validation_winner(tmp_path, inputs, config):
    policy, initial, r = inputs
    config.device = 'cpu'
    config.training.update(batch_size=2, microbatch_size=1, max_updates=2, validation_every=2, warmup_updates=1)
    config.paired.update(factual_updates=1, evaluation_draws=1)
    train = take(_rows(r.policy), torch.tensor([0, 9]))
    val = _rows(r.policy)
    assert action_decision_mask(factual_batch(r, train, 0)).sum(1).tolist() == [39, 0]
    paths = train_arms(config, policy, initial, train, val, tmp_path, {}, None)
    logs = {}
    for name, path in paths.items():
        saved = load_world_model(path, expected_contract=load_world_model(initial).contract)
        validation = json.loads((path.parent / 'validation.jsonl').read_text())
        assert saved.training_state['best_metric'] == validation['selection_score']
        assert saved.training_state['optimizer_steps'] == validation['step'] == 2
        assert load_world_model(path.parent / 'last.pt').training_state['learner']['optimizer_steps'] == 2
        logs[name] = [json.loads(line) for line in (path.parent / 'train.jsonl').read_text().splitlines()]
    a, b = logs['factual40'], logs['paired40']
    assert a[0] == b[0] and a[1]['edited_factual'] == b[1]['edited_factual']
    assert b[1]['response_loss'] > 0 and b[1]['loss'] == pytest.approx(a[1]['loss'] + b[1]['response_loss'], rel=2e-6)


def test_cross_switch_planner_step_preserves_inactive_coordinates(inputs):
    _, _, r = inputs
    commands = _schedule()
    trace = dict(body=.01 * torch.randn(600, 66), actions=.01 * torch.randn(600, 29),
                 delta=commands * .018, peak_tilt_deg=torch.tensor(0.))
    _, windows, _ = _planner_windows(r, trace, commands)
    assert (windows[:, :, 2].amin(1) * windows[:, :, 2].amax(1) < 0).sum() == 2
    yaw = _tracking(trace, commands)['fast_turn_yaw_deg']
    assert isinstance(yaw, float) and yaw > 0
    for kind in (0, 3):
        current = initialize_edit(r.policy, kind, torch.Generator().manual_seed(12))
        changed, peak = _planner_step(r, trace, commands, current, kind, seed=153, draws=1, limit=.048)
        assert .98 * .048 <= peak <= .048
        mask = edit_mask(r.policy, kind)
        assert not torch.equal(changed[mask], current[mask]) and torch.equal(changed[~mask], current[~mask])
