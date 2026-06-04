from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
PYTHON_CMD = [PYTHON, "-u"]

MODEL_PRESETS = {
    "resnet18": {
        "backbone": "resnet18",
        "hidden_dim": 256,
        "dropout": 0.30,
        "batch_size": 32,
    },
    "resnet34": {
        "backbone": "resnet34",
        "hidden_dim": 384,
        "dropout": 0.30,
        "batch_size": 24,
    },
    "mobilenet_v3_small": {
        "backbone": "mobilenet_v3_small",
        "hidden_dim": 192,
        "dropout": 0.25,
        "batch_size": 48,
    },
    "efficientnet_b0": {
        "backbone": "efficientnet_b0",
        "hidden_dim": 384,
        "dropout": 0.30,
        "batch_size": 24,
    },
}

DEFAULT_MODELS = ["resnet18", "mobilenet_v3_small", "efficientnet_b0"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train several distortion regressors and run all final analyses in one command."
    )
    parser.add_argument("--suite-name", default=None,
                        help="Output folder name under results/suites. Default: suite_YYYYmmdd_HHMMSS.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        choices=list(MODEL_PRESETS.keys()) + ["all"],
                        help="Models to run. Default: resnet18 mobilenet_v3_small efficientnet_b0.")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Training epochs. Default: 30, because validation usually plateaus around 25-30.")
    parser.add_argument("--early-stop", type=int, default=8)
    parser.add_argument("--unfreeze-at", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto",
                        help="auto, cuda, cpu, etc. For train.py, auto means the --device flag is omitted.")
    parser.add_argument("--n-test", type=int, default=300,
                        help="Number of test samples for evaluate.py and advanced_analysis.py.")
    parser.add_argument("--top-k", type=int, default=6,
                        help="Best/worst examples per side for visual grids.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--skip-train", action="store_true",
                        help="Use existing checkpoints in this suite folder and only run evaluation/analysis.")
    parser.add_argument("--reuse-checkpoint", action="append", default=[],
                        metavar="MODEL=PATH",
                        help="Reuse an existing checkpoint for a model and skip training only for that model.")
    parser.add_argument("--reuse-train-log", action="append", default=[],
                        metavar="MODEL=PATH",
                        help="Optional existing train_log.csv to copy into the suite for a reused model.")
    parser.add_argument("--batch-size-override", action="append", default=[],
                        metavar="MODEL=N",
                        help="Override batch size for one model, e.g. efficientnet_b0=8.")
    parser.add_argument("--skip-evaluate", action="store_true")
    parser.add_argument("--skip-advanced", action="store_true")
    parser.add_argument("--keep-going", action="store_true",
                        help="Continue with other models if one command fails.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without running them.")
    parser.add_argument("--max-train", type=int, default=0,
                        help="Forwarded to train.py for quick smoke runs. 0 means all train samples.")
    parser.add_argument("--max-val", type=int, default=0,
                        help="Forwarded to train.py for quick smoke runs. 0 means all val samples.")
    return parser.parse_args()


def resolve_models(models: list[str]) -> list[str]:
    if "all" in models:
        return list(MODEL_PRESETS.keys())
    result = []
    for model in models:
        if model not in result:
            result.append(model)
    return result


def parse_model_path_map(values: list[str], arg_name: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{arg_name} must use MODEL=PATH format, got: {value}")
        model, raw_path = value.split("=", 1)
        model = model.strip()
        if model not in MODEL_PRESETS:
            raise ValueError(f"Unknown model in {arg_name}: {model}")
        path = Path(raw_path.strip())
        if not path.is_absolute():
            path = ROOT / path
        result[model] = path
    return result


def parse_model_int_map(values: list[str], arg_name: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{arg_name} must use MODEL=N format, got: {value}")
        model, raw_value = value.split("=", 1)
        model = model.strip()
        if model not in MODEL_PRESETS:
            raise ValueError(f"Unknown model in {arg_name}: {model}")
        parsed = int(raw_value.strip())
        if parsed <= 0:
            raise ValueError(f"{arg_name} value must be positive, got: {value}")
        result[model] = parsed
    return result


def reuse_existing_file(src: Path, dst: Path, label: str, dry_run: bool) -> bool:
    print(f"[reuse] {label}: {src} -> {dst}")
    if dry_run:
        return True
    if not src.exists():
        print(f"[WARN] reusable {label} not found: {src}")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def run_command(cmd: list[str], log_path: Path, dry_run: bool, keep_going: bool) -> bool:
    printable = " ".join(f'"{part}"' if " " in part else part for part in cmd)
    print(f"\n$ {printable}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        log_path.write_text(printable + "\n", encoding="utf-8")
        return True

    started = time.time()
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(printable + "\n\n")
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log_file.write(line)
            log_file.flush()
        proc.wait()
        elapsed = time.time() - started
        log_file.write(f"\n[exit_code] {proc.returncode}\n[elapsed_s] {elapsed:.1f}\n")
    if proc.returncode != 0:
        print(f"[FAIL] exit={proc.returncode}; log: {log_path}")
        if not keep_going:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        return False
    print(f"[OK] {log_path}")
    return True


def maybe_device_args(device: str, for_train: bool) -> list[str]:
    if device == "auto" and for_train:
        return []
    return ["--device", device]


def train_command(
    args: argparse.Namespace,
    model_name: str,
    ckpt_dir: Path,
    train_log: Path,
    batch_size_overrides: dict[str, int],
) -> list[str]:
    preset = MODEL_PRESETS[model_name]
    batch_size = batch_size_overrides.get(model_name, int(preset["batch_size"]))
    cmd = [
        *PYTHON_CMD, "scripts/train.py",
        "--data-dir", str(Path(args.data_dir)),
        "--ckpt-dir", str(ckpt_dir),
        "--log-path", str(train_log),
        "--backbone", preset["backbone"],
        "--epochs", str(args.epochs),
        "--early-stop", str(args.early_stop),
        "--unfreeze-at", str(args.unfreeze_at),
        "--lr", str(args.lr),
        "--img-size", str(args.img_size),
        "--batch-size", str(batch_size),
        "--workers", str(args.workers),
        "--hidden-dim", str(preset["hidden_dim"]),
        "--dropout", str(preset["dropout"]),
        "--seed", str(args.seed),
    ]
    if args.max_train:
        cmd += ["--max-train", str(args.max_train)]
    if args.max_val:
        cmd += ["--max-val", str(args.max_val)]
    if args.no_pretrained:
        cmd.append("--no-pretrained")
    cmd += maybe_device_args(args.device, for_train=True)
    return cmd


def evaluate_command(args: argparse.Namespace, checkpoint: Path, out_dir: Path) -> list[str]:
    return [
        *PYTHON_CMD, "scripts/evaluate.py",
        "--data-dir", str(Path(args.data_dir)),
        "--checkpoint", str(checkpoint),
        "--results-dir", str(out_dir),
        "--n-test", str(args.n_test),
        *maybe_device_args(args.device, for_train=False),
    ]


def advanced_command(args: argparse.Namespace, checkpoint: Path, out_dir: Path) -> list[str]:
    return [
        *PYTHON_CMD, "scripts/advanced_analysis.py",
        "--data-dir", str(Path(args.data_dir)),
        "--checkpoint", str(checkpoint),
        "--results-dir", str(out_dir),
        "--n-test", str(args.n_test),
        "--img-size", str(args.img_size),
        "--top-k", str(args.top_k),
        "--seed", str(args.seed),
        *maybe_device_args(args.device, for_train=False),
    ]


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        print(f"[WARN] could not read {path}: {exc}")
        return None


def collect_results(suite_dir: Path, model_names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    param_rows = []
    for model_name in model_names:
        model_dir = suite_dir / model_name
        summary = read_csv_if_exists(model_dir / "advanced" / "summary_metrics.csv")
        if summary is not None:
            dl = summary[summary["method"] == "DL"].copy()
            if not dl.empty:
                row = dl.iloc[0].to_dict()
                row["model"] = model_name
                metric_rows.append(row)

        params = read_csv_if_exists(model_dir / "advanced" / "parameter_errors.csv")
        if params is not None:
            row = {"model": model_name}
            for col in params.columns:
                if col.startswith("abs_err_") or col == "epe":
                    row[f"{col}_mean"] = float(params[col].mean())
            param_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    params = pd.DataFrame(param_rows)
    if not metrics.empty:
        first_cols = ["model", "method"]
        metrics = metrics[first_cols + [c for c in metrics.columns if c not in first_cols]]
    return metrics, params


def plot_model_comparison(metrics: pd.DataFrame, out: Path) -> None:
    if metrics.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    metrics = metrics.sort_values("SSIM_crop_mean", ascending=False)
    x = metrics["model"]
    for ax, col, title, color in [
        (axes[0], "PSNR_crop_mean", "PSNR center crop", "#2563eb"),
        (axes[1], "SSIM_crop_mean", "SSIM center crop", "#16a34a"),
        (axes[2], "MAE_crop_mean", "MAE center crop", "#f97316"),
    ]:
        ax.bar(x, metrics[col], color=color)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_param_comparison(params: pd.DataFrame, out: Path) -> None:
    if params.empty:
        return
    cols = [c for c in params.columns if c.startswith("abs_err_") and c.endswith("_mean")]
    if not cols:
        return
    plot_df = params.set_index("model")[cols]
    fig, ax = plt.subplots(figsize=(12, 5))
    plot_df.plot(kind="bar", ax=ax)
    ax.set_title("Parameter MAE by model")
    ax.set_ylabel("MAE")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def write_suite_manifest(args: argparse.Namespace, suite_dir: Path, model_names: list[str]) -> None:
    manifest = {
        "suite_dir": str(suite_dir),
        "models": model_names,
        "epochs": args.epochs,
        "early_stop": args.early_stop,
        "unfreeze_at": args.unfreeze_at,
        "lr": args.lr,
        "img_size": args.img_size,
        "n_test": args.n_test,
        "device": args.device,
        "no_pretrained": bool(args.no_pretrained),
        "skip_train": bool(args.skip_train),
        "skip_evaluate": bool(args.skip_evaluate),
        "skip_advanced": bool(args.skip_advanced),
        "reuse_checkpoint": list(args.reuse_checkpoint),
        "reuse_train_log": list(args.reuse_train_log),
        "batch_size_override": list(args.batch_size_override),
    }
    (suite_dir / "suite_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    model_names = resolve_models(args.models)
    reuse_checkpoints = parse_model_path_map(args.reuse_checkpoint, "--reuse-checkpoint")
    reuse_train_logs = parse_model_path_map(args.reuse_train_log, "--reuse-train-log")
    batch_size_overrides = parse_model_int_map(args.batch_size_override, "--batch-size-override")
    suite_name = args.suite_name or time.strftime("suite_%Y%m%d_%H%M%S")
    suite_dir = ROOT / "results" / "suites" / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    write_suite_manifest(args, suite_dir, model_names)

    print(f"Suite: {suite_dir}")
    print(f"Models: {', '.join(model_names)}")
    print(f"Epochs: {args.epochs}; n_test: {args.n_test}; device: {args.device}")

    status_rows = []
    for model_name in model_names:
        model_dir = suite_dir / model_name
        ckpt_dir = model_dir / "checkpoints"
        train_log = model_dir / "train_log.csv"
        eval_dir = model_dir / "evaluation"
        advanced_dir = model_dir / "advanced"
        logs_dir = model_dir / "logs"
        checkpoint = ckpt_dir / "best.pt"
        model_dir.mkdir(parents=True, exist_ok=True)

        ok_train = True
        train_source = "trained"
        if model_name in reuse_checkpoints:
            ok_train = reuse_existing_file(reuse_checkpoints[model_name], checkpoint, "checkpoint", args.dry_run)
            train_source = "reused"
            if model_name in reuse_train_logs:
                reuse_existing_file(reuse_train_logs[model_name], train_log, "train_log", args.dry_run)
            (logs_dir / "train.txt").parent.mkdir(parents=True, exist_ok=True)
            (logs_dir / "train.txt").write_text(
                f"Training skipped for {model_name}; reused checkpoint: {reuse_checkpoints[model_name]}\n",
                encoding="utf-8",
            )
        elif not args.skip_train:
            ok_train = run_command(
                train_command(args, model_name, ckpt_dir, train_log, batch_size_overrides),
                logs_dir / "train.txt",
                args.dry_run,
                args.keep_going,
            )
        elif not checkpoint.exists():
            print(f"[WARN] skip-train enabled but checkpoint is missing: {checkpoint}")
            ok_train = False
            train_source = "missing"
        else:
            train_source = "existing_suite"

        ok_eval = True
        if ok_train and not args.skip_evaluate:
            ok_eval = run_command(
                evaluate_command(args, checkpoint, eval_dir),
                logs_dir / "evaluate.txt",
                args.dry_run,
                args.keep_going,
            )

        ok_advanced = True
        if ok_train and not args.skip_advanced:
            ok_advanced = run_command(
                advanced_command(args, checkpoint, advanced_dir),
                logs_dir / "advanced_analysis.txt",
                args.dry_run,
                args.keep_going,
            )

        status_rows.append({
            "model": model_name,
            "train_ok": ok_train,
            "train_source": train_source,
            "evaluate_ok": ok_eval,
            "advanced_ok": ok_advanced,
            "checkpoint": str(checkpoint),
            "train_log": str(train_log),
            "evaluation_dir": str(eval_dir),
            "advanced_dir": str(advanced_dir),
        })

    status = pd.DataFrame(status_rows)
    status.to_csv(suite_dir / "suite_status.csv", index=False)

    metrics, params = collect_results(suite_dir, model_names)
    if not metrics.empty:
        metrics.to_csv(suite_dir / "model_comparison_metrics.csv", index=False)
        plot_model_comparison(metrics, suite_dir / "model_comparison_metrics.png")
    if not params.empty:
        params.to_csv(suite_dir / "model_comparison_param_errors.csv", index=False)
        plot_param_comparison(params, suite_dir / "model_comparison_param_errors.png")

    # Keep a copy of the runner for reproducibility.
    if not args.dry_run:
        shutil.copy2(Path(__file__), suite_dir / "run_experiment_suite.py")

    print("\nDone.")
    print(f"Status: {suite_dir / 'suite_status.csv'}")
    if not metrics.empty:
        print(f"Model metrics: {suite_dir / 'model_comparison_metrics.csv'}")
        print(f"Model plot: {suite_dir / 'model_comparison_metrics.png'}")
    if not params.empty:
        print(f"Parameter errors: {suite_dir / 'model_comparison_param_errors.csv'}")
        print(f"Parameter plot: {suite_dir / 'model_comparison_param_errors.png'}")


if __name__ == "__main__":
    main()
