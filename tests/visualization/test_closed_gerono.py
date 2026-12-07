import numpy as np

from unilab.algos.torch.sttt.path_following.collection import integrate_command_window
from unilab.assets import ASSETS_ROOT_PATH
from unilab.visualization.demo_commands import FigureEightCommandConfig, FigureEightCommandProgram


def test_training_integral_passes_every_reference_pose_for_three_laps():
    p = FigureEightCommandProgram.from_config(
        FigureEightCommandConfig(source='gerono_reference', width_m=4, height_m=2), ctrl_dt=0.02)
    with np.load(ASSETS_ROOT_PATH / 'demo_commands/gerono_mixup_0kg_long.npz') as data:
        xy, heading = data['reference_points'], data['reference_headings']
        steps = int(data['segment_steps'])
    xy_now, yaw = np.zeros(2), 0.
    times = np.arange(steps + 1) * 20_000_000
    for i in range(3 * (len(xy) - 1)):
        start = i * steps
        commands = np.stack([p.command_at_control_step(start + j) for j in range(steps)])
        dx, dy, dh = integrate_command_window(commands, times)
        c, s = np.cos(yaw), np.sin(yaw)
        xy_now += [c*dx - s*dy, s*dx + c*dy]
        yaw += float(dh)
        index = i % (len(xy) - 1) + 1
        np.testing.assert_allclose(xy_now, xy[index], atol=2e-6, rtol=0)
        assert abs(np.angle(np.exp(1j * (yaw - heading[index])))) < 2e-6
    np.testing.assert_allclose(xy_now, xy[0], atol=2e-6, rtol=0)
