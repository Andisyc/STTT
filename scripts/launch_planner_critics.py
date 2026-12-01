"""Launch offline twin-Critic pretraining on the single-GPU Linux server."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from launch_latent_pretraining import GIB, ROOT, Cgroup, Resources, inspect_resources


def _published_episodes(directory: Path):
    # A batch may have stopped between two renames. Its summary is the commit marker.
    committed = {}
    for path in directory.expanduser().rglob("episode.pt"):
        batch = path.parent.parent
        if batch not in committed:
            summary = batch / "summary.json"
            record = json.loads(summary.read_text()) if summary.is_file() else {}
            committed[batch] = not record.get("evaluation_config", {}).get("critic_capture") or record["complete"]
        if committed[batch] and path.is_file():
            yield str(path.resolve())


def capture_inputs(train_dir: Path, val_dir: Path, wm_override: Path | None) -> tuple[Path, list[str], list[str]]:
    train, val = (sorted(_published_episodes(d)) for d in (train_dir, val_dir))
    missing = [str(d) for d, files in ((train_dir, train), (val_dir, val)) if not files]
    if missing:
        raise ValueError("缺少 Critic 分支采集 episode.pt：" + "、".join(missing)
                         + "；请先用不同起点采集训练集和验证集。WM 预训练轨迹不是 Critic 归档。")
    if set(train).intersection(val):
        raise ValueError("训练集和验证集包含同一份 episode.pt")

    if wm_override is not None:
        wm = wm_override.expanduser().resolve()
        if not wm.is_file():
            raise ValueError(f"找不到 WM checkpoint：{wm}")
        return wm, train, val

    from unilab.algos.torch.distill.contracts.workflow import file_sha256

    # The evaluator records the exact WM next to each published episode; never select by mtime.
    candidates: set[Path] = set()
    digests: set[str] = set()
    for filename in (*train, *val):
        source = Path(filename).with_name("source.json")
        if not source.is_file():
            raise ValueError(f"缺少模型来源记录：{source}；旧归档可用 --wm-checkpoint 指定原模型")
        identity = json.loads(source.read_text()).get("world_model")
        if not isinstance(identity, dict) or not isinstance(identity.get("path"), str) or not isinstance(identity.get("sha256"), str):
            raise ValueError(f"采集记录缺少 WM 路径或摘要：{source}")
        candidates.add(Path(identity["path"]))
        digests.add(identity["sha256"])
    if len(digests) != 1:
        raise ValueError("训练集和验证集使用了不同的 WM checkpoint，不能混合训练")
    for wm in sorted(candidates):
        if wm.is_file() and file_sha256(wm) in digests:
            return wm, train, val
    raise ValueError("找不到与采集摘要匹配的 WM checkpoint：" + "、".join(map(str, sorted(candidates))))


def service_scope(cgroup: Cgroup, resources: Resources) -> tuple[list[str], Path]:
    uid = os.getuid()
    linger = subprocess.run(["loginctl", "show-user", str(uid), "-p", "Linger", "--value"],
                            capture_output=True, text=True, check=False)
    if linger.stdout.strip() == "yes" and subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", "default.target"], check=False
    ).returncode == 0:
        manager = subprocess.check_output(["systemctl", "show", f"user@{uid}.service", "-p", "ControlGroup", "--value"], text=True)
        dest = cgroup.locate(manager.strip()) / "app.slice"
        options = ["--user", "--slice=app.slice"]
    else:
        dest = cgroup.locate("/system.slice")
        options = ["--system", "--no-ask-password", f"--uid={uid}", f"--gid={os.getgid()}", "--slice=system.slice"]
    if not all(dest.is_relative_to(node) for node in resources.constrained_groups):
        raise RuntimeError("独立服务会离开当前账户的资源限额，未提交")
    return options, dest


def memory_budget(cgroup: Cgroup, dest: Path, resources: Resources) -> int:
    available = resources.available_memory_bytes
    total = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                 if line.startswith("MemTotal:"))
    for node in set(cgroup.ancestors()) | set(Cgroup(cgroup.mount_root, cgroup.mount, dest).ancestors()):
        for name in ("memory.max", "memory.high"):
            path = node / name
            if path.exists() and (cap := path.read_text().strip()) != "max":
                total = min(total, int(cap))
                available = min(available, int(cap) - int((node / "memory.current").read_text()))
    reserve = max(total // 4, min(8 * GIB, total // 2))
    budget = (available - reserve) // (1024**2) * (1024**2)
    if budget <= 0:
        raise RuntimeError("预留 SSH 内存后无可用预算")
    return budget


def main() -> None:
    splits = ROOT / "outputs" / "critic_capture"
    parser = argparse.ArgumentParser(description="读取已采集的两组分支轨迹及其 WM 来源，后台预训练双 Critic。")
    parser.add_argument("--wm-checkpoint", type=Path, help="覆盖采集记录中的 WM 路径（例如归档迁移后）")
    parser.add_argument("--train-dir", type=Path, default=splits / "train")
    parser.add_argument("--validation-dir", type=Path, default=splits / "validation")
    parser.add_argument("--dry-run", action="store_true", help="打印训练命令，不提交后台任务")
    args = parser.parse_args()
    wm, train, val = capture_inputs(args.train_dir, args.validation_dir, args.wm_checkpoint)
    unit = f"sttt-critic-{datetime.now():%Y%m%d-%H%M%S-%f}"
    out = ROOT / "logs" / "critic_pretraining" / unit
    log = out / "train.log"
    def override(key, value):
        return f"{key}={json.dumps(value, ensure_ascii=False)}"
    command = [sys.executable, str(ROOT / "scripts/train_planner_critics.py"),
               "training.batch_size=512", "training.updates=5000", override("wm_checkpoint_path", str(wm)),
               override("data.train_files", train), override("data.validation_files", val),
               override("output_checkpoint_path", str(out / "critic.pt"))]
    if args.dry_run:
        print(shlex.join(command))
        return
    if any(os.environ.get(k) for k in ("SLURM_JOB_ID", "PBS_JOBID", "LSB_JOBID", "JOB_ID")):
        raise RuntimeError("当前处于调度器作业中；不能用独立服务器服务绕过分配")
    cgroup, resources = inspect_resources()
    if not resources.reserved_cores:
        raise RuntimeError("没有多余的物理核可预留给 SSH")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    if gpu.strip() in {"", "-1"}:
        raise RuntimeError("当前会话未获准使用 CUDA 设备")
    for tool in ("systemd-run", "systemctl", "loginctl", "ionice"):
        if not shutil.which(tool):
            raise RuntimeError(f"缺少 {tool}，无法落实后台运行或资源限制")
    scope, dest = service_scope(cgroup, resources)
    budget = memory_budget(cgroup, dest, resources)
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "VIRTUAL_ENV", "LD_LIBRARY_PATH"}
           or k.startswith(("CUDA_", "NVIDIA_"))}
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = str(resources.threads)
    out.mkdir(parents=True, exist_ok=False)
    # The existing Linux worker checks memory.max/swap.max, binds CPUs and lowers priority before exec.
    settings = json.dumps({"fallback": None, "memory_bytes": budget, "cpus": resources.cpus})
    subprocess.run(["systemd-run", *scope, "--service-type=exec", "--collect", f"--unit={unit}",
                    f"--working-directory={ROOT}", "-p", f"MemoryHigh={budget * 9 // 10}",
                    "-p", f"MemoryMax={budget}", "-p", "MemorySwapMax=0", "-p", f"StandardOutput=append:{log}",
                    "-p", "StandardError=inherit", *(f"--setenv={k}={v}" for k, v in env.items()), "--",
                    sys.executable, str(ROOT / "scripts/launch_latent_pretraining.py"), "--_worker", settings,
                    "ionice", "-c", "2", "-n", "7", *command], check=True)
    print(f"已提交 {unit}，预留 {resources.reserved_cores} 个物理核，训练内存上限 {budget / GIB:.1f} GiB。\n日志：{log}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"Critic 启动失败：{exc}") from exc
