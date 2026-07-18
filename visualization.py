#!/usr/bin/env python3
# multi_run_eval.py
# Запускает heavy_linemvgnn_fixed.py несколько раз с разными seed,
# парсит вывод, сохраняет логи и строит графики по результатам.
#
# Использование:
# python multi_run_eval.py --script ./heavy_linemvgnn_fixed.py --runs 5 --start-seed 42 --epochs 200 --outdir experiments/run1
#
# Примечание: скрипт ожидает, что в обучающем скрипте есть печать строк:
# "Epoch {i}/{N} | loss {loss:.4f} | val_auc {auc:.4f} | val_f1 {f1:.4f} | time {t:.1f}s"
# и финальная строка:
# "TEST | AUC: {auc:.4f} | F1: {f1:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f}"

import argparse
import subprocess
import shlex
import re
import os
import json
import csv
import sys
import time
from datetime import datetime
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt

# --- Регексы для парсинга ---
RE_EPOCH = re.compile(
    r"Epoch\s+(\d+)\s*/\s*(\d+)\s*\|\s*loss\s*([0-9.eE+-]+)\s*\|\s*val_auc\s*([0-9.eE+-]+)\s*\|\s*val_f1\s*([0-9.eE+-]+)",
    flags=re.IGNORECASE
)
RE_TEST = re.compile(
    r"TEST\s*\|\s*AUC:\s*([0-9.eE+-]+)\s*\|\s*F1:\s*([0-9.eE+-]+)\s*\|\s*Prec:\s*([0-9.eE+-]+)\s*\|\s*Rec:\s*([0-9.eE+-]+)",
    flags=re.IGNORECASE
)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def run_single(script, args_list, seed, run_id, out_dir, timeout=None):
    """
    Запускает скрипт как subprocess, парсит stdout в реальном времени.
    Возвращает dict с метриками и траекторией.
    """
    seed_arg = f"--seed {seed}"
    cmd = f"{sys.executable} {shlex.quote(script)} " + seed_arg + " " + " ".join(args_list)
    logfile = os.path.join(out_dir, f"run_seed_{seed}.log")
    print(f"[run {run_id}] cmd: {cmd}")
    print(f"[run {run_id}] log -> {logfile}")
    with open(logfile, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, universal_newlines=True)
        run_data = {
            "seed": seed,
            "run_id": run_id,
            "epochs": [],
            "val_auc": [],
            "val_f1": [],
            "loss": [],
            "final": None,
            "raw_stdout": []
        }
        start_time = time.time()
        try:
            # читаем построчно
            for line in proc.stdout:
                if line is None:
                    break
                s = line.rstrip("\n")
                # echo в консоль
                print(f"[run {run_id}] {s}")
                lf.write(s + "\n")
                lf.flush()
                run_data["raw_stdout"].append(s)

                # парсим epoch
                m = RE_EPOCH.search(s)
                if m:
                    cur = int(m.group(1))
                    total = int(m.group(2))
                    loss = float(m.group(3))
                    auc = float(m.group(4))
                    f1 = float(m.group(5))
                    run_data["epochs"].append(cur)
                    run_data["loss"].append(loss)
                    run_data["val_auc"].append(auc)
                    run_data["val_f1"].append(f1)
                    continue

                # парсим final test line
                m2 = RE_TEST.search(s)
                if m2:
                    auc = float(m2.group(1))
                    f1 = float(m2.group(2))
                    prec = float(m2.group(3))
                    rec = float(m2.group(4))
                    run_data["final"] = {"auc": auc, "f1": f1, "prec": prec, "rec": rec}
                    # keep going to capture full log
            # wait for process end
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            lf.write("\n[TIMEOUT]\n")
            print(f"[run {run_id}] Timeout expired, killed process.")
        except Exception as e:
            proc.kill()
            lf.write(f"\n[ERROR] {repr(e)}\n")
            print(f"[run {run_id}] Exception: {e}")
        finally:
            end_time = time.time()
            run_data["duration_s"] = end_time - start_time
            # ensure final is present (if not parsed, try to extract from entire log)
            if run_data["final"] is None:
                # try search in whole raw
                for s in reversed(run_data["raw_stdout"]):
                    m2 = RE_TEST.search(s)
                    if m2:
                        auc = float(m2.group(1))
                        f1 = float(m2.group(2))
                        prec = float(m2.group(3))
                        rec = float(m2.group(4))
                        run_data["final"] = {"auc": auc, "f1": f1, "prec": prec, "rec": rec}
                        break
            return run_data

def plot_results(all_runs, out_dir, title_prefix="multi_run"):
    """
    all_runs: list of run_data dicts
    """
    ensure_dir(out_dir)
    # collect final metrics
    rows = []
    for r in all_runs:
        seed = r["seed"]
        run_id = r["run_id"]
        final = r.get("final")
        if final is None:
            rows.append({"seed": seed, "run_id": run_id, "auc": np.nan, "f1": np.nan, "prec": np.nan, "rec": np.nan})
        else:
            rows.append({"seed": seed, "run_id": run_id, "auc": final["auc"], "f1": final["f1"], "prec": final["prec"], "rec": final["rec"]})

    # save CSV
    csv_path = os.path.join(out_dir, f"{title_prefix}_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=["run_id", "seed", "auc", "f1", "prec", "rec"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"run_id": r["run_id"], "seed": r["seed"], "auc": r["auc"], "f1": r["f1"], "prec": r["prec"], "rec": r["rec"]})
    print("Saved CSV:", csv_path)

    # save JSON full
    with open(os.path.join(out_dir, f"{title_prefix}_full.json"), "w", encoding="utf-8") as jf:
        json.dump(all_runs, jf, indent=2, ensure_ascii=False)

    # plot final metrics boxplots
    aucs = np.array([r["auc"] for r in rows], dtype=float)
    f1s = np.array([r["f1"] for r in rows], dtype=float)
    precs = np.array([r["prec"] for r in rows], dtype=float)
    recs = np.array([r["rec"] for r in rows], dtype=float)

    fig, ax = plt.subplots(1, 1, figsize=(8,5))
    ax.boxplot([aucs[~np.isnan(aucs)], f1s[~np.isnan(f1s)], precs[~np.isnan(precs)], recs[~np.isnan(recs)]],
               tick_labels=["AUC", "F1", "Prec", "Rec"])
    ax.set_title("Distribution of final metrics across runs")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, f"{title_prefix}_boxplot_metrics.png")
    fig.savefig(fig_path, dpi=200)
    print("Saved boxplot:", fig_path)
    plt.close(fig)

    # barplot per-run
    seeds = [r["seed"] for r in rows]
    x = np.arange(len(rows))
    width = 0.2
    fig, ax = plt.subplots(1,1, figsize=(max(8, len(rows)*1.2), 5))
    ax.bar(x - 1.5*width, aucs, width, label="AUC")
    ax.bar(x - 0.5*width, f1s, width, label="F1")
    ax.bar(x + 0.5*width, precs, width, label="Prec")
    ax.bar(x + 1.5*width, recs, width, label="Rec")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in seeds], rotation=45)
    ax.set_xlabel("seed")
    ax.set_ylabel("metric")
    ax.set_title("Final metrics per run (by seed)")
    ax.legend()
    plt.tight_layout()
    fig_path = os.path.join(out_dir, f"{title_prefix}_per_run_metrics.png")
    fig.savefig(fig_path, dpi=200)
    print("Saved per-run barplot:", fig_path)
    plt.close(fig)

    # plot convergence curves: val_auc and val_f1 for each run
    plt.figure(figsize=(10,6))
    for r in all_runs:
        if len(r["epochs"])>0:
            plt.plot(r["epochs"], r["val_auc"], label=f"seed {r['seed']}")
    plt.xlabel("epoch")
    plt.ylabel("val_auc")
    plt.title("Validation AUC per epoch (all runs)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    p = os.path.join(out_dir, f"{title_prefix}_val_auc_epochs.png")
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close()
    print("Saved:", p)

    plt.figure(figsize=(10,6))
    for r in all_runs:
        if len(r["epochs"])>0:
            plt.plot(r["epochs"], r["val_f1"], label=f"seed {r['seed']}")
    plt.xlabel("epoch")
    plt.ylabel("val_f1")
    plt.title("Validation F1 per epoch (all runs)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    p = os.path.join(out_dir, f"{title_prefix}_val_f1_epochs.png")
    plt.tight_layout(); plt.savefig(p, dpi=200); plt.close()
    print("Saved:", p)

def main():
    parser = argparse.ArgumentParser(description="Run model multiple times with different seeds and plot results")
    parser.add_argument("--script", type=str, required=True, help="path to training script (python file)")
    parser.add_argument("--runs", type=int, default=5, help="number of runs")
    parser.add_argument("--start-seed", type=int, default=42, help="initial seed")
    parser.add_argument("--step", type=int, default=1, help="step between seeds")
    parser.add_argument("--outdir", type=str, default="multi_runs", help="output directory")
    parser.add_argument("--epochs", type=int, default=None, help="override epochs (passed as --epochs to script)")
    parser.add_argument("--extra-args", type=str, default="", help="extra args to pass to script (string). Example: \"--use-focal --normalize\"")
    parser.add_argument("--timeout", type=int, default=None, help="timeout per run in seconds (optional)")
    args = parser.parse_args()

    ensure_dir(args.outdir)
    runs = args.runs
    seeds = [args.start_seed + i*args.step for i in range(runs)]
    all_runs = []

    # prepare arg list to pass to script (common)
    extra = shlex.split(args.extra_args) if args.extra_args else []
    base_args = []
    if args.epochs is not None:
        base_args += [f"--epochs", str(args.epochs)]
    # make sure script writes test metrics to stdout (it should by default)

    for i, seed in enumerate(seeds):
        run_id = i+1
        run_out = os.path.join(args.outdir, f"run_{run_id}_seed_{seed}")
        ensure_dir(run_out)
        arglist = base_args + extra + [f"--ckpt", os.path.join(run_out, "ckpt.pth")]
        # call run
        print(f"=== RUN {run_id}/{runs} seed={seed} ===")
        rd = run_single(args.script, arglist, seed, run_id, run_out, timeout=args.timeout)
        all_runs.append(rd)
        # small cooldown
        time.sleep(1)

    # after all runs, plot
    plot_results(all_runs, args.outdir, title_prefix="multi_run")
    # save summary JSON
    summary_path = os.path.join(args.outdir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(all_runs, sf, indent=2, ensure_ascii=False)
    print("All done. Outputs in:", args.outdir)

if __name__ == "__main__":
    main()