"""Offline 2x2 intervention on mean vs C-minus-A joint-velocity feedback at origin 850."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import compare_single_track_wm as exp
from compare_split_action_coverage import fit_arm, training_records
from compare_velocity_readout_wm import readout
from single_track_wm_scoring import _check_pair, _eval_model, _recorded_inputs, window_motion

SOURCE = exp.replay.D / 'split_action_coverage_20261211_221619' / 'result.json'
MODES = ('none', 'mean', 'difference', 'both')


def intervene(pred, real, mode):
    if mode == 'none':
        return pred
    if mode == 'both':
        return real
    mean = (real if mode == 'mean' else pred).mean(0)
    half = (pred if mode == 'mean' else real).diff(dim=0)[0] * .5
    out = torch.stack((mean-half, mean+half))
    torch.testing.assert_close(out.mean(0), mean, rtol=0, atol=2e-7)
    torch.testing.assert_close(out[1]-out[0], 2*half, rtol=0, atol=2e-7)
    return out


@torch.no_grad()
def paired(u, pair, seed, mode, *, velocity_target=None):
    r = u.rollout
    inputs = _recorded_inputs(u, ((pair[0],),))
    commands = inputs.pop('commands')
    phases = inputs.pop('source_phases', None)
    _, dq = readout(r.model)
    real = torch.stack([torch.as_tensor(w.sequence['observations'][:, dq]) for w in pair])
    rng = [u._generator(seed) for _ in pair]
    starts = [r.encode_command_start(**inputs, command=commands[:, 0], generator=g) for g in rng]
    hist = [(s.observation_history, s.action_history, s.history_valid_mask) for s in starts]
    z = [s.latent for s in starts]
    motions, action_err = [], []
    for tick, cmd in enumerate(commands.unbind(1)):
        moves, actions, sources = [], [], []
        for j, w in enumerate(pair):
            u.layout.copy_to_(u._actor, w.theta_exec)
            src, act, move, z[j] = r._imagine_step(z[j], *hist[j], cmd, generator=rng[j])
            sources.append(src)
            actions.append(act)
            moves.append(move)
        motions.append(torch.cat(moves))
        target = pair[1].sequence['actions'][tick] - pair[0].sequence['actions'][tick]
        action_err.append((actions[1]-actions[0]-torch.as_tensor(target)).square().mean().item())
        if tick + 1 < commands.shape[1]:
            body = torch.cat([r.model.decode(latent) for latent in z])
            target_velocity = (real[:, tick+1] if velocity_target is None
                               else velocity_target(tick+1, z, body[:, dq]))
            body[:, dq] = intervene(body[:, dq], target_velocity, mode)
            for j in range(2):
                hist[j] = r.advance_history(*hist[j], body[j:j+1], sources[j], cmd,
                    next_source_phase=None if phases is None else phases[:, tick+1])
    zero = torch.zeros((2, 1), dtype=torch.long)
    endpoints = window_motion(torch.stack(motions, dim=1), zero, zero+len(motions))[:, 0]
    return dict(x_mm=float(1000*(endpoints[1,0]-endpoints[0,0])), action_mse=action_err)


def main():
    torch.set_num_threads(1)
    prev = exp.read_json(SOURCE)
    proto = exp.read_json(exp.ARCHIVE/'protocol.json')
    pair = tuple(exp.replay.window(rows[0]) for rows in exp.load(exp.ARCHIVE/'850.pt'))
    _check_pair([pair[0]], [pair[1]], legacy=pair[0].sequence['observations'].shape[1]==66)
    warm = exp.load(Path(prev['warm']))['wm_adapter']
    train, order = training_records(set(proto['train']+proto['held']), [pair[1].theta_exec])
    assert list(map(list, order)) == prev['order']
    report = dict(source=str(SOURCE), seeds=prev['seeds'], measured_mm=float(1000*(pair[1].measured_delta[0]-pair[0].measured_delta[0])), arms={})
    arms = {}
    report['arms'] = arms
    for arm in ('mix','base'):
        u = fit_arm(proto['files'], warm, train, order, arm)
        ref = next(row for row in prev['arms'][arm]['rows'] if row['origin']==850)
        results = {}
        with _eval_model(u.rollout.model), _eval_model(u.rollout.policy):
            for mode in MODES:
                rows = [paired(u, pair, seed, mode) for seed in prev['seeds']]
                x = np.array([row['x_mm'] for row in rows])
                action = np.sqrt(np.mean([row['action_mse'] for row in rows], axis=0))
                if mode == 'none':
                    np.testing.assert_allclose(x.mean(), ref['closed'][0]*1000, atol=1e-4)
                    np.testing.assert_allclose(action, ref['action_delta_rmse'], atol=1e-6)
                results[mode] = dict(mean_mm=x.mean().item(), positive=int((x>0).sum()),
                                     x_mm=x.tolist(), action_delta_rmse=action.tolist())
        arms[arm] = results
        print(arm, {m:(r['mean_mm'],r['positive']) for m,r in results.items()}, flush=True)
    dest = exp.replay.D / datetime.now().strftime('850_velocity_components_%Y%m%d_%H%M%S')
    dest.mkdir()
    (dest/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(dest, flush=True)


if __name__ == '__main__':
    main()
