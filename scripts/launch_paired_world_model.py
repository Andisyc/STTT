"""Start the full paired WM comparison with the server's existing resource guard."""

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import launch_latent_pretraining as server
from launch_planner_critics import memory_budget


def _training_command(output: Path) -> list[str]:
    return [
        "env", "NUMEXPR_NUM_THREADS=1", sys.executable, "scripts/train_paired_world_model.py",
        "--config-name", "paired_world_model_server", f"output_dir={output}",
    ]


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    scheduled = any(env.get(k) for k in ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "JOB_ID"))
    gpu = env.get("CUDA_VISIBLE_DEVICES", "" if scheduled else "0").split(",")[0].strip()
    if gpu in ("", "-1"):
        raise RuntimeError("没有可用的 GPU 分配，未启动训练。")
    env.update(
        CUDA_VISIBLE_DEVICES=gpu, PYTHONUNBUFFERED="1",
        PYTHONPATH=os.pathsep.join(filter(None, (str(server.ROOT / "src"), env.get("PYTHONPATH")))),
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    return env


def _backend(cgroup: server.Cgroup, resources: server.Resources, env: dict[str, str]):
    backend = server.choose_backend(cgroup, resources, env)
    if backend == "detached":
        return backend, cgroup.current

    uid = str(os.getuid())
    linger = subprocess.run(
        ["loginctl", "show-user", uid, "-p", "Linger", "--value"], capture_output=True, text=True
    )
    if linger.stdout.strip() != "yes":
        controllers = (cgroup.current / "cgroup.subtree_control").read_text().split()
        if "memory" in controllers and os.access(cgroup.current, os.W_OK):
            return "detached", cgroup.current
        raise RuntimeError("用户服务不能保证登出后继续运行，且无委派内存控制器，未启动训练。")
    manager = subprocess.check_output(
        ["systemctl", "show", f"user@{uid}.service", "-p", "ControlGroup", "--value"], text=True
    )
    return backend, cgroup.locate(manager.strip()) / "app.slice"


def main() -> None:
    parser = argparse.ArgumentParser(description="后台运行 Factual40 和 Paired40 全轮对比。")
    parser.add_argument("--dry-run", action="store_true", help="仅解析正式训练配置，不提交任务。")
    args = parser.parse_args()
    output = server.ROOT / "outputs" / datetime.now().strftime("paired_wm_v2_%Y%m%d_%H%M%S_%f")
    command = _training_command(output)
    env = _environment()
    if args.dry_run:
        subprocess.run([*command, "--cfg", "job", "--resolve"], cwd=server.ROOT, env=env, check=True)
        return

    uv, ionice = shutil.which("uv"), shutil.which("ionice")
    if not uv or not ionice:
        raise RuntimeError("缺少 uv 或 ionice，未启动训练。")
    cgroup, resources = server.inspect_resources()
    if not resources.reserved_cores:
        raise RuntimeError("无法为 SSH 预留完整物理核，未启动训练。")
    backend, destination = _backend(cgroup, resources, env)
    budget = min(resources.memory_bytes, memory_budget(cgroup, destination, resources))
    if budget < 4 * server.GIB:
        raise RuntimeError("预留 SSH 内存后训练预算不足 4 GiB，未启动训练。")
    resources = replace(resources, memory_bytes=budget)
    print(server.launch(command, output, cgroup, resources, backend, env, uv, ionice))
    print(f"GPU: {env['CUDA_VISIBLE_DEVICES']}，SSH 预留 {resources.reserved_cores} 个物理核，"
          f"训练内存上限 {budget / server.GIB:.1f} GiB，禁止训练使用 swap。")
    print(f"查看日志：tail -f {output}.log")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"配对 WM 启动失败：{exc}") from exc
