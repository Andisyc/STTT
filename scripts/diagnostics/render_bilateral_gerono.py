"""Plot frozen Gerono trajectories and replay v0 versus bilateral W416 in MuJoCo."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont


NATIVE_RUN = Path(__file__).resolve().parents[2] / "outputs/gerono/reference_native08_20261212_045316"
PANEL_WIDTH, PANEL_HEIGHT, HEADER_HEIGHT = 560, 488, 32
FRAME_COUNT, FRAME_DT = 520, 0.08


def write_xy(path: Path, reference: np.ndarray, trajectories: tuple) -> None:
    fig = Figure(figsize=(8.3, 7), layout="constrained")
    ax = fig.subplots()
    ax.plot(*reference.T, "--", color="#20282d", lw=2, label="Gerono target")
    for xy, label, color, style in trajectories:
        ax.plot(*xy.T, linestyle=style, color=color, lw=1.7, label=label)
        ax.scatter(*xy[-1], color=color, marker="X", s=65, zorder=4, edgecolors="white", linewidths=0.6)
    ax.scatter(*reference[0], marker="o", facecolors="none", edgecolors="black", s=75, zorder=5,
               label="Reset / target finish")
    ax.set(aspect="equal", xlabel="World X (m)", ylabel="World Y (m)",
           title="3 kg Gerono reference | one frozen evaluation lap")
    ax.grid(alpha=0.22)
    ax.legend()
    fig.savefig(path, dpi=175)


def write_video(
    path: Path,
    reference: np.ndarray,
    baseline_xy: np.ndarray,
    final_xy: np.ndarray,
    states: tuple[np.ndarray, np.ndarray],
    actor_version: int,
    label: str,
    frame_count: int,
) -> None:
    model = mujoco.MjModel.from_binary_path(str(NATIVE_RUN / "scene.mjb"))
    state_kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
    frame_times = np.arange(frame_count) * FRAME_DT
    for state in states:
        if len(state) < frame_count or state.shape[1] != mujoco.mj_stateSize(model, state_kind):
            raise ValueError("missing physical replay samples")
        np.testing.assert_allclose(state[:frame_count, 0] - state[0, 0], frame_times, atol=1e-5, rtol=0)
    np.testing.assert_allclose(states[0][:frame_count, 0], states[1][:frame_count, 0], atol=1e-5, rtol=0)

    width, height = PANEL_WIDTH, PANEL_HEIGHT
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    model.vis.quality.offsamples = 1
    model.vis.quality.shadowsize = 1024
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.azimuth, camera.elevation = 90, -88
    paths = (reference, baseline_xy, final_xy)
    low = np.minimum.reduce([xy.min(axis=0) for xy in paths])
    high = np.maximum.reduce([xy.max(axis=0) for xy in paths])
    camera.lookat[:] = [*((low + high) / 2), 0.10]
    span_x, span_y = high - low
    half_fov = np.deg2rad(model.vis.global_.fovy / 2)
    camera.distance = max(6.2, 1.24 * max(span_x * height / width, span_y) / (2 * np.tan(half_fov)) + 0.68)

    # Draw the recorded command reference in world space, not an analytic figure eight.
    target_xy = reference[::20]
    points = np.column_stack((target_xy, np.full(len(target_xy), 0.014)))
    segments = tuple(zip(points[:-1], points[1:]))
    gold = np.array([0.95, 0.74, 0.10, 1.0], dtype=np.float32)
    zero, identity = np.zeros(3), np.eye(3).ravel()
    capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
    background = "#17232d"
    frame = Image.new("RGB", (2 * width, height + HEADER_HEIGHT), background)
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=17)
    small = ImageFont.load_default(size=15)
    draw.text((10, 16), "v0  |  Original baseline", font=font, fill="white", anchor="lm")
    draw.text((width - 10, 16), "Gold: Gerono target", font=small, fill="#e4d071", anchor="rm")
    draw.text((width + 10, 16), f"{label}  |  Bilateral, actor v{actor_version}",
              font=font, fill="white", anchor="lm")

    partial = path.with_suffix(".partial.mp4")
    command = [
        "ffmpeg", "-y", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{frame.width}x{frame.height}",
        "-framerate", f"{1 / FRAME_DT:g}", "-i", "pipe:0", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(partial),
    ]
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                # The terminal sample is the boundary after the last frame, not an extra frame.
                for i in range(frame_count):
                    for panel, state in enumerate(states):
                        mujoco.mj_setState(model, data, state[i], state_kind)
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera=camera)
                        scene = renderer.scene
                        for start, end in segments:
                            geom = scene.geoms[scene.ngeom]
                            mujoco.mjv_initGeom(geom, capsule, zero, zero, identity, gold)
                            mujoco.mjv_connector(geom, capsule, 0.013, start, end)
                            scene.ngeom += 1
                        frame.paste(Image.fromarray(renderer.render()), (panel * width, HEADER_HEIGHT))
                    draw.rectangle((2 * width - 90, 0, 2 * width - 1, HEADER_HEIGHT - 1), fill=background)
                    draw.text((2 * width - 10, 16), f"{frame_times[i]:05.2f} s",
                              font=small, fill="#e4d071", anchor="rm")
                    draw.line((width - 1, 0, width - 1, frame.height - 1), fill="#293946", width=2)
                    encoder.stdin.write(frame.tobytes())
                encoder.stdin.close()
                if encoder.wait():
                    raise subprocess.CalledProcessError(encoder.returncode, command)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", choices=("W208", "W416"), default="W416")
    args = parser.parse_args()
    run_dir, label = args.run_dir, args.checkpoint
    metrics = json.loads((run_dir / f"{label}.json").read_text())
    with (np.load(NATIVE_RUN / "v0.npz") as baseline,
          np.load(NATIVE_RUN / "W208.npz") as native,
          np.load(run_dir / f"{label}.npz") as final):
        reference = final["ref"]
        for recording in (baseline, native):
            np.testing.assert_allclose(recording["ref"], reference, atol=1e-9, rtol=0)
        baseline_xy, final_xy = baseline["pose"][:, :2], final["pose"][:, :2]
        trajectories = [(baseline_xy, "v0 (original baseline)", "#b05023", "-"),
                        (native["pose"][:, :2], "Native 08 W208", "#747881", ":")]
        if label == "W416":
            with np.load(run_dir / "W208.npz") as early:
                trajectories.append((early["pose"][:, :2], "Bilateral W208", "#4571a3", "-"))
        suffix = "" if metrics["completed_lap"] else f", stopped at {metrics['time_s']:.2f}s"
        trajectories.append((final_xy, f"Bilateral {label} (v{metrics['version']}{suffix})", "#147858", "-"))
        states = baseline["phys"], final["phys"]
    plot_path = run_dir / "xy.png"
    video_path = run_dir / f"v0_vs_{label}.mp4"
    write_xy(plot_path, reference, tuple(trajectories))
    print(plot_path, flush=True)
    frame_count = min(FRAME_COUNT, int((len(final_xy)-1) // 4))
    write_video(video_path, reference, baseline_xy, final_xy, states, metrics["version"], label, frame_count)
    # Online and frozen paths answer different questions. Keep the measured window endpoints separate.
    xy = [0j]
    heading = 0.
    with (run_dir / "windows.jsonl").open() as rows:
        for line in rows:
            dx, dy, dyaw = json.loads(line)["measured_delta"]
            xy.append(xy[-1] + complex(dx, dy) * np.exp(1j * heading))
            heading += dyaw
    route = np.asarray(xy)
    fig = Figure(figsize=(8.3, 7), layout="constrained")
    ax = fig.subplots()
    ax.plot(*reference.T, "--", color="black", label="Gerono target")
    ax.plot(route.real[:209], route.imag[:209], label="Calibration lap 1")
    ax.plot(route.real[208:], route.imag[208:], label=f"Calibration lap 2 through W{len(route)-1}")
    ax.scatter(route.real[-1], route.imag[-1], marker="X", label="Last recorded endpoint")
    ax.set(aspect="equal", xlabel="World X (m)", ylabel="World Y (m)", title="Online calibration | measured 10-tick endpoints")
    ax.legend()
    ax.grid(alpha=.22)
    fig.savefig(run_dir / "online_xy.png", dpi=175)
    print(video_path, flush=True)


if __name__ == "__main__":
    main()
