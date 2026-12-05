"""Code-generation condition: a model writes one program; we run every surface through it.

    python -I -m surfgen.codegen write --client anthropic --model claude-opus-5-5 --effort medium --tag A
    python -I -m surfgen.codegen apply RUN_DIR --samples Sample_23 ...   # run the program on surfaces and score
    python -I -m surfgen.codegen isolation RUN_DIR                       # check stage 1 ignores stage 2 values

--client is cli (Claude Code on a subscription, for pilots), anthropic, openai or gemini.

The program is written once, in an isolated conversation, from parameter definitions and one
example surface's values. It produces two height maps per surface: stage 1 from the height and
functional/volume parameters, stage 2 built on it from all parameters. Output is at the scan's
own size and sampling interval. Model-written code runs in a bubblewrap sandbox: no network,
no home directory, read-only system, one scratch directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import clients, io, params, protocol
from .params import FAMILIES, INFO

STAGE1_FAMILIES = ["height", "functional"]
STAGE2_FAMILIES = ["spatial", "hybrid", "feature"]
EXAMPLE_SAMPLE = "Sample_23"
TIME_LIMIT_MIN = 10
MAX_TEST_RUNS = 5
PRICES = {"claude-sonnet-5-5": (2, 10), "claude-opus-5-5": (4, 20),
          "claude-fable-5-2": (8, 40), "claude-fable-5-1": (10, 50)}  # $/MTok standard, 2026-11-03

SYSTEM_PROMPT = f"""You are writing a program that generates synthetic areal surface height maps. The program will be given ISO 25178-2 surface texture parameters measured from a real surface, along with the measurement grid. It must produce a surface whose parameters, when measured the same way, match the given values as closely as possible. Make the surface however you want.

The program is written once and then run unchanged on many different surfaces, each with its own parameter values and grid. An example from one surface is given below; the program must work for any values. It is run several times on each surface, and each run should give a different surface.

For each surface the program produces two height maps:
Stage 1: made from the height and functional/volume parameters only.
Stage 2: the stage 1 height map, modified so that all the parameters are matched. The two should be recognisably the same surface.

How it is run: Python 3 with numpy and scipy, as `python program.py input.json output_dir`. input.json has the keys rows, cols, dx_um (sampling interval in µm), stage1_params and stage2_params (parameter name to value; stage2_params holds the parameters added at stage 2). The program writes output_dir/stage1.csv and output_dir/stage2.csv, each with rows lines of cols comma-separated heights in µm. It has up to {TIME_LIMIT_MIN} minutes per surface.

You may test before submitting: reply with the complete program in one python code block and it will be run on the example, and whatever it prints will be returned to you. When you are satisfied, reply with the final program in one python code block followed by the word FINAL on its own line. You have at most {MAX_TEST_RUNS} test runs."""


def _names(families):
    return [p for fam in families for p in FAMILIES[fam]]


def _lines(p: dict, families) -> list[str]:
    out = []
    for name in _names(families):
        unit, definition = INFO[name]
        out.append(f"{name} = {p[name]:.4g}{' ' + unit if unit else ''} — {definition}")
    return out


def example_prompt(ref: dict, p: dict) -> str:
    rows, cols = ref["shape"]
    return "\n".join(
        [f"Example grid: {cols} × {rows} points, sampling interval {ref['dx_um']:.4g} µm.", "",
         "Height and functional/volume parameters (stage1_params):"] + _lines(p, STAGE1_FAMILIES)
        + ["", "Spatial, hybrid and feature parameters (stage2_params):"] + _lines(p, STAGE2_FAMILIES))


def surface_input(ref: dict, p: dict) -> dict:
    rows, cols = ref["shape"]
    return {"rows": rows, "cols": cols, "dx_um": ref["dx_um"],
            "stage1_params": {n: p[n] for n in _names(STAGE1_FAMILIES)},
            "stage2_params": {n: p[n] for n in _names(STAGE2_FAMILIES)}}


def target(sample: str):
    ref = io.reference(sample)
    z = params.prepare(ref["z_um"], ref["dx_um"], params.S_FILTER_PIXELS * ref["dx_um"])
    return ref, z, params.compute(z, ref["dx_um"])


# ---------------------------------------------------------------- sandbox

def run_program(program: Path, inp: dict, out_dir: Path, limit_s: int) -> dict:
    """Run a model-written program in a sandbox. Returns exit status, output text and timing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    venv = Path(sys.prefix)
    py_root = Path(os.path.realpath(sys.executable)).parents[2]  # uv's python install directory
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        shutil.copy(program, work / "program.py")
        (work / "input.json").write_text(json.dumps(inp))
        (work / "out").mkdir()
        cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--tmpfs", "/home", "--ro-bind", str(venv), str(venv), "--ro-bind", str(py_root), str(py_root),
               "--bind", str(work), "/tmp/work", "--unshare-net", "--unshare-pid", "--die-with-parent",
               "--chdir", "/tmp/work", str(venv / "bin" / "python"), "-I", "program.py", "input.json", "out"]
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=limit_s)
            code, out, err, timed_out = proc.returncode, proc.stdout, proc.stderr, False
        except subprocess.TimeoutExpired as e:
            code, timed_out = None, True
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        seconds = time.time() - t0
        files = {}
        for s in (1, 2):
            src = work / "out" / f"stage{s}.csv"
            if src.exists():
                shutil.copy(src, out_dir / src.name)
                files[s] = out_dir / src.name
    return {"exit_code": code, "timed_out": timed_out, "seconds": seconds, "stdout": out, "stderr": err, "files": files}


def load_surface(path: Path, rows: int, cols: int):
    """Returns (array, None) or (None, reason)."""
    try:
        z = np.loadtxt(path, delimiter=",", ndmin=2)
    except Exception as e:  # malformed file written by the program
        return None, f"unreadable ({type(e).__name__})"
    if z.shape != (rows, cols):
        return None, f"shape {z.shape[1]} × {z.shape[0]}, expected {cols} × {rows}"
    if not np.isfinite(z).all():
        return None, "contains non-finite values"
    return z, None


def _clip(text: str, n: int = 6000) -> str:
    return text if len(text) <= n else text[:n // 2] + f"\n... [{len(text) - n} characters omitted] ...\n" + text[-n // 2:]


def test_feedback(res: dict, inp: dict) -> str:
    """What the model is told after a test run: its own output and whether the files are well formed."""
    lines = [f"Run time: {res['seconds']:.0f} s." + (f" Stopped at the {TIME_LIMIT_MIN}-minute limit." if res["timed_out"] else
                                                     f" Exit code {res['exit_code']}.")]
    for s in (1, 2):
        if s not in res["files"]:
            lines.append(f"stage{s}.csv: not written.")
        else:
            z, why = load_surface(res["files"][s], inp["rows"], inp["cols"])
            lines.append(f"stage{s}.csv: " + ("written, correct size." if z is not None else why + "."))
    lines += ["", "Printed output:", _clip(res["stdout"]) or "(nothing)"]
    if res["stderr"].strip():
        lines += ["", "Error output:", _clip(res["stderr"])]
    return "\n".join(lines)


# ---------------------------------------------------------------- model conversation

def extract_program(text: str) -> str | None:
    """The last python code block in the reply: if a model revises itself, its last word counts."""
    blocks = re.findall(r"```(?:python|py)[ \t]*\n(.*?)```", text, flags=re.S)  # fences marked as python
    if not blocks:
        blocks = re.findall(r"```[ \t]*\n(.*?)```", text, flags=re.S)             # otherwise unmarked fences
    return blocks[-1] if blocks else None


def declared_final(text: str) -> bool:
    """FINAL counts only as the last line of the reply, as the prompt specifies ("followed by the word FINAL")."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return bool(lines) and lines[-1].strip("*`_ ") == "FINAL"


def _session(conv, message, run_dir: Path, record: dict, inp: dict, first_turn: int = 1, tests_used: int = 0,
             program: Path | None = None):
    """Send `message`, then run the test-and-revise loop until the model declares FINAL or runs out of tests."""
    try:
        for turn in range(first_turn, first_turn + (MAX_TEST_RUNS - tests_used) + 1):
            r = conv.send(message)
            text = r.pop("text")
            (run_dir / f"reply_{turn}.md").write_text(text)
            code = extract_program(text)
            if code:
                program = run_dir / f"program_{turn}.py"
                program.write_text(code)
            final = declared_final(text)
            t = {"turn": turn, **r, "has_program": bool(code), "said_final": final}
            record["turns"].append(t)
            print(f"turn {turn}: output {t['output']} tokens (thinking {t['thinking']}), stop {t['stop_reason']}, "
                  f"program {'yes' if code else 'NO'}, final {final}")
            if r["refused"]:  # recorded, not retried and not routed to another model
                record["refused"] = True
                break
            if final and code:
                record["final"] = True
                break
            left = MAX_TEST_RUNS - tests_used - (turn - first_turn + 1)
            if left < 0:
                break
            if not code:
                message = "No python code block was found in your reply. Reply with the complete program in one python code block."
            else:
                res = run_program(program, inp, run_dir / f"test_{turn}", TIME_LIMIT_MIN * 60)
                message = test_feedback(res, inp)
                t["test"] = {k: res[k] for k in ("exit_code", "timed_out", "seconds")}
                message += (f"\n\nYou have {left} test run{'s' if left != 1 else ''} left." if left else
                            "\n\nYou have no test runs left. Reply with the final program and FINAL.")
            (run_dir / f"feedback_{turn}.txt").write_text(message)
            (run_dir / "record.json").write_text(json.dumps(record, indent=2))
    finally:
        conv.close()
    if program:
        shutil.copy(program, run_dir / "program_final.py")
    n_in = sum(t["input"] for t in record["turns"])
    n_out = sum(t["output"] for t in record["turns"])
    record["tokens"] = {"input": n_in, "output": n_out}
    record["served_models"] = sorted({t["served_model"] for t in record["turns"] if t.get("served_model")})
    if record["model"] in PRICES:
        pin, pout = PRICES[record["model"]]
        record["cost_usd_standard"] = (n_in * pin + n_out * pout) / 1e6
    (run_dir / "record.json").write_text(json.dumps(record, indent=2))
    print(f"run dir: {run_dir}")
    print(f"turns {len(record['turns'])}, final declared: {record['final']}, refused: {record['refused']}, tokens in {n_in} out {n_out}"
          + (f", API cost ${record['cost_usd_standard']:.2f} standard" if "cost_usd_standard" in record else ""))


REPAIR_NOTE = ("Your final program was run and stops with an error. This is its output on the example, as a test run "
               "would have returned it. You may revise the program.")


def repair(a):
    """Give a model the test output of the program it submitted as final, and let it revise.

    Outside the baseline protocol: used when a program submitted without testing fails. The original
    conversation is replayed (prompt, then the model's own reply), followed by the output of its program
    on the example and the usual count of remaining test runs. The original run is left untouched.
    """
    src = Path(a.run_dir)
    rec0 = json.loads((src / "record.json").read_text())
    ref, _, p = target(EXAMPLE_SAMPLE)
    inp = surface_input(ref, p)
    user = example_prompt(ref, p)
    replies = sorted(src.glob("reply_*.md"))
    if len(replies) != 1:
        raise SystemExit("repair expects a run with exactly one reply (a program submitted as final without testing)")
    reply = replies[0].read_text()
    run_dir = src.with_name(src.name + "-fixed")
    run_dir.mkdir()
    shutil.copy(src / "prompt.txt", run_dir / "prompt.txt")
    shutil.copy(replies[0], run_dir / "reply_1.md")
    shutil.copy(src / "program_final.py", run_dir / "program_1.py")
    res = run_program(run_dir / "program_1.py", inp, run_dir / "test_1", TIME_LIMIT_MIN * 60)
    left = MAX_TEST_RUNS - 1
    message = f"{REPAIR_NOTE}\n\n{test_feedback(res, inp)}\n\nYou have {left} test runs left."
    (run_dir / "feedback_1.txt").write_text(message)
    client = a.client
    conv = clients.open_conversation(client, rec0["model"], rec0["effort"], SYSTEM_PROMPT)
    conv.seed(user, reply)  # replay the original exchange
    record = {"model": rec0["model"], "effort": rec0["effort"], "client": conv.label, "tag": rec0.get("tag", "?") + "-fixed",
              "repair_of": src.name, "repair_note": REPAIR_NOTE, "example_sample": EXAMPLE_SAMPLE,
              "time_limit_min": TIME_LIMIT_MIN, "max_test_runs": MAX_TEST_RUNS, "environment": environment(),
              "turns": [dict(rec0["turns"][0], test={k: res[k] for k in ("exit_code", "timed_out", "seconds")})],
              "final": False, "refused": False}
    _session(conv, message, run_dir, record, inp, first_turn=2, tests_used=1, program=run_dir / "program_1.py")


def environment() -> dict:
    """What the programs ran on, for reproducibility."""
    import platform
    import scipy
    cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                if ln.startswith("model name")), platform.processor())
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "cpu": cpu, "cpu_count": os.cpu_count()}


def write(a):
    ref, _, p = target(EXAMPLE_SAMPLE)
    inp = surface_input(ref, p)
    user = example_prompt(ref, p)
    effort_tag = a.effort or "default"
    run_dir = io.RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_codegen_{a.client}_{a.model}_{effort_tag}_{a.tag}"
    run_dir.mkdir(parents=True)
    (run_dir / "prompt.txt").write_text(f"[system]\n{SYSTEM_PROMPT}\n\n[user]\n{user}\n")
    if a.dry_run:
        print((run_dir / "prompt.txt").read_text())
        shutil.rmtree(run_dir)
        return
    conv = clients.open_conversation(a.client, a.model, a.effort, SYSTEM_PROMPT)  # fresh conversation, no memory
    record = {"model": a.model, "effort": a.effort, "client": conv.label, "tag": a.tag,
              "example_sample": EXAMPLE_SAMPLE, "time_limit_min": TIME_LIMIT_MIN, "max_test_runs": MAX_TEST_RUNS,
              "environment": environment(), "turns": [], "final": False, "refused": False}
    _session(conv, user, run_dir, record, inp)


# ---------------------------------------------------------------- stage 1 isolation check

def isolation(a):
    """Does stage 1 depend on the stage 2 parameters? It must not.

    Runs the program on the example with the true stage 2 values and with distorted ones, and
    compares what we measure on the stage 1 surfaces. A shift larger than the spread between
    repeat runs means stage 1 is reading parameters it should not have.
    """
    run_dir = Path(a.run_dir)
    program = run_dir / "program_final.py"
    ref, _, p = target(EXAMPLE_SAMPLE)
    dx = ref["dx_um"]
    normal = surface_input(ref, p)
    distorted = json.loads(json.dumps(normal))
    for name, factor in (("Sal", 5.0), ("Str", 5.0), ("Sdq", 4.0), ("Sdr", 16.0), ("Spd", 0.2), ("Sha", 5.0), ("Sda", 5.0)):
        distorted["stage2_params"][name] *= factor
    distorted["stage2_params"]["Str"] = min(distorted["stage2_params"]["Str"], 1.0)
    distorted["stage2_params"]["Std"] = (distorted["stage2_params"]["Std"] + 90.0) % 180.0
    watch = ["Sq", "Sal", "Str", "Sdq", "Spd"]
    got = {"true stage 2 values": [], "distorted stage 2 values": []}
    for label, inp in zip(got, (normal, distorted)):
        for k in range(a.repeats):
            res = run_program(program, inp, run_dir / "isolation" / f"{label.split()[0]}_{k + 1}", TIME_LIMIT_MIN * 60)
            z, why = (None, "not written") if 1 not in res["files"] else load_surface(res["files"][1], *ref["shape"])
            if z is None:
                print(f"{label}, run {k + 1}: stage 1 failed ({why})")
                continue
            m = params.compute(params.prepare(z, dx, 0.0), dx)
            got[label].append([m[w] for w in watch])
    a_, b_ = (np.array(v, dtype=float) for v in got.values())
    result = {"watched": watch, "runs": {k: np.array(v).tolist() for k, v in got.items()}, "verdict": "inconclusive"}
    if len(a_) >= 2 and len(b_) >= 2:
        within = np.maximum(a_.std(axis=0), b_.std(axis=0)) / np.abs(a_.mean(axis=0))
        shift = np.abs(b_.mean(axis=0) - a_.mean(axis=0)) / np.abs(a_.mean(axis=0))
        flagged = [w for w, sh, wi in zip(watch, shift, within) if sh > max(0.05, 4 * wi)]
        result.update(shift={w: float(x) for w, x in zip(watch, shift)},
                      spread_between_runs={w: float(x) for w, x in zip(watch, within)},
                      verdict="stage 1 depends on stage 2 parameters" if flagged else "stage 1 independent", flagged=flagged)
        print(f"{'measured on stage 1':20s} {'shift when distorted':>22s} {'spread between runs':>21s}")
        for w, sh, wi in zip(watch, shift, within):
            print(f"{w:20s} {100 * sh:21.1f}% {100 * wi:20.1f}%")
    print("verdict:", result["verdict"])
    (run_dir / "isolation.json").write_text(json.dumps(result, indent=2))


# ---------------------------------------------------------------- apply and score

def figure(z_ref, dx, stages, path, title):
    fig, axes = plt.subplots(1, len(stages) + 2, figsize=(4.6 * (len(stages) + 2), 4.2))
    lim = np.percentile(np.abs(z_ref), 99.5)
    for ax, (name, z) in zip(axes, [("measured scan", z_ref)] + [(f"stage {s}", z) for s, z in stages]):
        im = ax.imshow(z, cmap="viridis", vmin=-lim, vmax=lim, extent=[0, z.shape[1] * dx / 1000, z.shape[0] * dx / 1000, 0])
        ax.set(title=f"{name}, {z.shape[1]} × {z.shape[0]}", xlabel="x (mm)", ylabel="y (mm)")
        fig.colorbar(im, ax=ax, label="height (µm)", shrink=0.8)
        f, pw = params.radial_psd(z, dx)
        axes[-1].loglog(f, pw, label=name)
    axes[-1].set(title="radially averaged PSD", xlabel="spatial frequency (1/µm)", ylabel="PSD (µm⁴)")
    axes[-1].grid(alpha=0.3, which="both", lw=0.4)
    axes[-1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def apply(a):
    run_dir = Path(a.run_dir)
    program = run_dir / "program_final.py"
    rec = json.loads((run_dir / "record.json").read_text())
    if not a.samples:
        a.samples = [name for name, row in io.catalog().items() if row.get("priority") == "high"]
    given = {1: _names(STAGE1_FAMILIES), 2: _names(STAGE1_FAMILIES + STAGE2_FAMILIES)}
    out_root = run_dir / "surfaces"
    rows_out, summary = [], []

    # Run the program for every surface and repeat first, several at a time; then score.
    targets = {sample: target(sample) for sample in a.samples}

    def one(job):
        sample, rep = job
        ref, _, p_ref = targets[sample]
        d = out_root / sample / f"run{rep + 1}"
        log = d / "log.txt"
        if log.exists():  # finished earlier: reuse
            first = log.read_text().splitlines()[0].split()
            files = {s: d / f"stage{s}.csv" for s in (1, 2) if (d / f"stage{s}.csv").exists()}
            return job, {"exit_code": first[1], "timed_out": first[3] == "True", "seconds": float(first[5]),
                         "stdout": "", "stderr": "", "files": files, "reused": True}
        res = run_program(program, surface_input(ref, p_ref), d, TIME_LIMIT_MIN * 60)
        log.write_text(f"exit {res['exit_code']} timed_out {res['timed_out']} seconds {res['seconds']:.1f}\n"
                       f"--- stdout\n{res['stdout']}\n--- stderr\n{res['stderr']}")
        return job, res

    from concurrent.futures import ThreadPoolExecutor
    jobs = [(sample, rep) for sample in a.samples for rep in range(a.repeats)]
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        results = dict(pool.map(one, jobs))

    for sample in a.samples:
        ref, z_ref, p_ref = targets[sample]
        dx = ref["dx_um"]
        inp = surface_input(ref, p_ref)
        (out_root / sample).mkdir(parents=True, exist_ok=True)
        np.savetxt(out_root / sample / "measured.csv", z_ref, delimiter=",", fmt="%.6f")
        f, pw = params.radial_psd(z_ref, dx)
        psd_rows = [("measured", 0, fi, pi) for fi, pi in zip(f, pw)]
        for rep in range(a.repeats):
            res = results[(sample, rep)]
            shown, raw = [], {}
            for s in (1, 2):
                entry = {"sample": sample, "run": rep + 1, "stage": s, "seconds": round(res["seconds"], 1), "valid": False}
                z, why = (None, "not written") if s not in res["files"] else load_surface(res["files"][s], *ref["shape"])
                if z is None:
                    entry["failure"] = "timed out" if res["timed_out"] else why
                    summary.append(entry)
                    continue
                raw[s] = z
                zg = params.prepare(z, dx, params.S_FILTER_PIXELS * dx)
                sc = protocol.score(p_ref, params.compute(zg, dx), given[s])
                entry.update(valid=True, psd_log10_rms=protocol.psd_distance(z_ref, dx, zg, dx),
                             within10=sum(v["recovered"] for v in sc["families"].values()),
                             # how closely stage 2 follows stage 1, point for point (reported, not scored)
                             stage1_correlation=(float(np.corrcoef(raw[1].ravel(), z.ravel())[0, 1])
                                                 if s == 2 and 1 in raw else None),
                             families={k: {"median": v["median_rel_error"], "within10": v["recovered"], "n": v["n"]}
                                       for k, v in sc["families"].items()})
                summary.append(entry)
                for name, v in sc["per_param"].items():
                    rows_out.append([sample, rep + 1, s, name, v["target"], v["generated"], v["rel_error"], int(v["provided"])])
                fg, pg = params.radial_psd(zg, dx)
                psd_rows += [(f"stage{s}", rep + 1, fi, pi) for fi, pi in zip(fg, pg)]
                shown.append((s, zg))
            if rep == 0 and shown:
                figure(z_ref, dx, shown, out_root / sample / "comparison.png",
                       f"{sample} ({io.catalog()[sample]['process']}), code written by {rec['model']}, run 1")
            ok = [e for e in summary if e["sample"] == sample and e["run"] == rep + 1]
            print(f"{sample} run {rep + 1}: {res['seconds']:.0f} s; " + "; ".join(
                f"stage {e['stage']} " + (f"{e['within10']}/28 within 10%, PSD {e['psd_log10_rms']:.2f}"
                                           + (f", follows stage 1 r={e['stage1_correlation']:.2f}" if e.get("stage1_correlation") is not None else "")
                                           if e["valid"] else f"FAILED ({e['failure']})")
                for e in ok))
        with open(out_root / sample / "psd.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["surface", "run", "spatial_frequency_per_um", "psd_um4"])
            w.writerows(psd_rows)
    with open(run_dir / "parameters.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "run", "stage", "parameter", "target", "generated", "relative_error", "given_at_this_stage"])
        w.writerows(rows_out)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {run_dir / 'parameters.csv'} and {run_dir / 'summary.json'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="have a model write and test its program")
    w.add_argument("--client", default="cli", choices=clients.CLIENTS,
                   help="cli = Claude Code on a subscription (pilots); the others use API keys")
    w.add_argument("--model", default="claude-opus-5-5")
    w.add_argument("--effort", default=None,
                   help="reasoning effort in the provider's own vocabulary; omit for the provider default")
    w.add_argument("--tag", default="p1", help="label for this program, e.g. p1, p2, p3")
    w.add_argument("--dry-run", action="store_true", help="print the prompt and stop")
    w.set_defaults(func=write)
    r = sub.add_parser("apply", help="run a written program on surfaces and score it")
    r.add_argument("run_dir")
    r.add_argument("--samples", nargs="+", default=None, help="default: the high-priority surfaces in the catalog")
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--jobs", type=int, default=1, help="surfaces to run at once")
    r.set_defaults(func=apply)
    f = sub.add_parser("repair", help="show a model the output of its untested final program and let it revise")
    f.add_argument("run_dir")
    f.add_argument("--client", default="openai", choices=["openai"])
    f.set_defaults(func=repair)
    c = sub.add_parser("isolation", help="check that a program's stage 1 ignores the stage 2 parameters")
    c.add_argument("run_dir")
    c.add_argument("--repeats", type=int, default=3)
    c.set_defaults(func=isolation)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
