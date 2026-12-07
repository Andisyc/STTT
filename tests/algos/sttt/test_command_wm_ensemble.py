"""CPU numerical checks of the streaming ensemble, with no simulation or pretrained assets."""
import copy
import io

import pytest
import torch
from torch import nn

from unilab.algos.torch.sttt.path_following.planner_lora import adapter_parameters
from unilab.algos.torch.sttt.world_model.command_wm_ensemble import CommandWMEnsemble


class SmallWM(nn.Module):
    def __init__(self):
        super().__init__()
        self.prior_net = nn.Linear(3, 4)
        self.motion_head = nn.Linear(4, 3)

    def forward(self, x):
        return self.motion_head(self.prior_net(x))


def features(t):
    return torch.tensor([t + .5, .1 - t, 1.])


def fit(ensemble, n, trace):
    def loss(i, sample, generator):
        x = features(sample['t'])
        noise = torch.rand((), generator=generator)
        prediction = ensemble.models[i](x)
        trace.append((i, sample['t'], float(noise)))
        return (prediction - x * noise).square().mean(), {'id': sample['t']}
    return ensemble.fit({'t': n}, loss)


def test_shared_base_independent_priors_and_atomic_publication():
    base = SmallWM()
    rng = torch.get_rng_state()
    ensemble = CommandWMEnsemble(base, seed=42)
    assert torch.equal(torch.get_rng_state(), rng)
    x = features(1)
    nominal = base(x).clone()
    initial = torch.stack([m(x).detach() for m in ensemble.models])
    assert initial.std(0, unbiased=False).min() > 0.
    for m in ensemble.models:
        assert m.motion_head.base.weight is base.motion_head.weight
        assert m.prior_net.base.weight is base.prior_net.weight
        assert all(torch.count_nonzero(p) == 0 for n, p in adapter_parameters(m).items() if 'lora_B' in n)
    ensemble.set_prior_scale(.25)
    torch.testing.assert_close(torch.stack([m.prior_net(x) for m in ensemble.models]),
                               torch.stack([base.prior_net(x) + .25 * m.prior_net.scaling *
                                            (m.prior_net.prior_B @ (m.prior_net.prior_A @ x))
                                            for m in ensemble.models]))
    prior = ensemble.models[0].motion_head.prior_A.clone()
    live = ensemble.inference_copy()
    published = live(x).clone()
    fit(ensemble, 0, [])
    torch.testing.assert_close(live(x), published, rtol=0, atol=0)
    torch.testing.assert_close(base(x), nominal, rtol=0, atol=0)
    torch.testing.assert_close(ensemble.models[0].motion_head.prior_A, prior, rtol=0, atol=0)
    assert not torch.equal(ensemble.models[0](x), live(x))
    ensemble.publish_to(live)
    torch.testing.assert_close(live(x), ensemble.models[0](x), rtol=0, atol=0)
    assert live.prior_net.base.weight is base.prior_net.weight
    assert not any(p.requires_grad for p in live.parameters())


def test_current_plus_history_is_one_mean_adamw_step():
    ensemble = CommandWMEnsemble(SmallWM(), members=2, learning_rate=.01, max_grad_norm=1e5)
    fit(ensemble, 1, [])
    reference = copy.deepcopy(ensemble.models[0])
    params = adapter_parameters(reference)
    opt = torch.optim.AdamW([{'params': [p for n, p in params.items() if n.startswith(group)]}
                            for group in ('prior_net.', 'motion_head.')])
    opt.load_state_dict(copy.deepcopy(ensemble.optimizers[0].state_dict()))
    def measured_loss(m, t):
        return (m(features(t)) - features(t + 1)).square().mean()
    ((measured_loss(reference, 2) + measured_loss(reference, 1)) / 2).backward()
    opt.step()
    rows = ensemble.fit({'t': 2}, lambda i, s, rng: (measured_loss(ensemble.models[i], s['t']), {'id': s['t']}))
    assert [r['id'] for r in rows] == [2, 2]
    for n, p in adapter_parameters(ensemble.models[0]).items():
        torch.testing.assert_close(p, params[n])


def test_resume_replays_member_draws_moments_and_reservoir_exactly():
    base = SmallWM()
    ensemble = CommandWMEnsemble(base, members=3, replay_capacity=3, seed=41, prior_scale=.18)
    for t in range(6):
        fit(ensemble, t, [])
    payload = io.BytesIO()
    torch.save(ensemble.state_dict(), payload)
    payload.seek(0)
    restored = CommandWMEnsemble(base, members=3, replay_capacity=3, seed=971)
    restored.load_state_dict(torch.load(payload, weights_only=True))
    assert restored.prior_scale == .18
    streams = [[], []]
    for t in range(6, 10):
        for ens, trace in zip((ensemble, restored), streams):
            fit(ens, t, trace)
        assert ensemble.reservoir == restored.reservoir
    assert streams[0] == streams[1]
    assert ensemble.seen == restored.seen == 10 and len(ensemble.reservoir) == 3
    # Each member's current row is followed by two strictly older replacement draws.
    histories = []
    for i in range(3):
        draws = [t for member, t, _ in streams[0] if i == member]
        assert draws[::3] == list(range(6, 10))
        histories.append(tuple(zip(draws[1::3], draws[2::3])))
        assert all(max(h) < t for h, t in zip(histories[-1], draws[::3]))
    assert len(set(histories)) > 1
    for m, r in zip(ensemble.models, restored.models):
        torch.testing.assert_close(m(features(2)), r(features(2)), rtol=0, atol=0)


def test_interrupted_member_fit_cannot_publish_or_save_mixed_versions():
    ensemble = CommandWMEnsemble(SmallWM(), members=2)
    checkpoint = copy.deepcopy(ensemble.state_dict())
    live = ensemble.inference_copy()
    x = features(0)
    def interrupted(i, sample, generator):
        if i == 1:
            raise ValueError('bad measurement')
        return ensemble.models[i](x).square().sum(), {}
    with pytest.raises(ValueError, match='bad measurement'):
        ensemble.fit({'t': 0}, interrupted)
    with pytest.raises(RuntimeError, match='incomplete'):
        ensemble.publish_to(live)
    with pytest.raises(RuntimeError, match='incomplete'):
        ensemble.state_dict()
    ensemble.load_state_dict(checkpoint)
    torch.testing.assert_close(ensemble.models[0](x), live(x), rtol=0, atol=0)


def test_calibration_measures_paired_physical_axis_dispersion_and_rejects_no_signal():
    base = SmallWM()
    ensemble = CommandWMEnsemble(base, seed=4)
    x = features(0)
    # A nominal displacement readout with the same physical tolerance ratios on all axes.
    def predict(i):
        response = ensemble.models[i].prior_net(x)[0]
        return response * x.new_tensor([1., -1., 2.])
    result = ensemble.calibrate(predict)
    observed = torch.stack([predict(i) for i in range(4)]).std(0, unbiased=False)
    torch.testing.assert_close(observed, observed.new_tensor(result['motion_std']))
    assert result['in_band'] and all(.5 <= r <= 1. for r in result['tolerance_ratio'])
    with pytest.raises(ValueError, match='measurable'):
        ensemble.calibrate(lambda i: x)
    assert ensemble.prior_scale == result['prior_scale']
    with pytest.raises(ValueError, match='pair'):
        ensemble.calibrate(lambda i: x + i)
    assert ensemble.prior_scale == result['prior_scale']
