import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from test_latent_pretraining import physical_inputs
from unilab.algos.torch.sttt.path_following.pretraining import capture_configuration
from unilab.algos.torch.sttt.world_model.checkpoint import save_world_model
from unilab.algos.torch.sttt.world_model.command_online import CommandOnlineConfig
from unilab.algos.torch.sttt.world_model.command_prior_calibration import calibrate_nominal_prior, resolve_prior_scale


def test_offline_nominal_scale_and_paired_response_use_same_physical_artifact(tmp_path):
    root = Path(__file__).resolve().parents[3]
    policy, contract, model = physical_inputs(tmp_path)
    wm = save_world_model(tmp_path / 'wm.pt', model, contract)
    source = OmegaConf.to_container(capture_configuration(root, policy, source_overrides=[], seed=0),
                                    resolve=True, enum_to_str=True)
    capture = tmp_path / 'validation'
    (capture / 'capture.json').write_text(json.dumps({'source_config': source, 'condition': 'nominal'}))
    cfg = CommandOnlineConfig(algorithm='anchored', wm_ensemble_size=4)
    report = calibrate_nominal_prior(wm, policy, [capture], cfg, windows=2)
    ratios = torch.tensor(report['tolerance_ratio'], dtype=torch.float64)
    assert report['in_band'] == bool(.5**3 <= ratios.prod() <= 1 and ((.25 <= ratios) & (ratios <= 2.)).all())
    assert all(v > 0 for v in report['response_delta_std'])
    wm.with_suffix('.prior.json').write_text(json.dumps(report))
    if report['in_band']:
        assert resolve_prior_scale(wm, cfg) == report['prior_scale']
    else:
        with pytest.raises(ValueError, match='geometric-mean'):
            resolve_prior_scale(wm, cfg)
    for values, allowed in (([1.0932, .4602, .5298], True), ([.24, 1.5, 1.5], False),
                            ([2.01, .6, .6], False), ([.4]*3, False), ([1.1]*3, False),
                            ([.25, .5, 1.], True), ([2., 1., .5], True)):
        wm.with_suffix('.prior.json').write_text(json.dumps(dict(report, tolerance_ratio=values, in_band=not allowed)))
        if allowed:
            assert resolve_prior_scale(wm, cfg) == report['prior_scale']
        else:
            with pytest.raises(ValueError, match='geometric-mean'):
                resolve_prior_scale(wm, cfg)
    with pytest.raises(ValueError, match='differs'):
        resolve_prior_scale(wm, replace(cfg, rollout_seed=1))
    (capture / 'capture.json').write_text(json.dumps({'source_config': source, 'payload_kg': 3}))
    with pytest.raises(ValueError, match='not a nominal capture'):
        calibrate_nominal_prior(wm, policy, [capture], cfg, windows=2)
