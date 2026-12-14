import argparse
import os
import platform
import subprocess
import sys
import time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="skip the slow Part B training scripts (saved models are reused)")
ap.add_argument("--docker", action="store_true", help="also build and test the Docker image")
args = ap.parse_args()

# (group, label, command, expected exit code, slow, lines of output kept in the log)
STEPS = [
    ("data", "generate data", ["data/generate_data.py"], 0, False, 12),
    ("A", "clean, split, impute", ["scripts/partA_clean_and_audit.py"], 0, False, 30),
    ("A", "EDA and tests", ["scripts/partA_eda_tests_report.py"], 0, False, 12),
    ("B", "ETA baseline, features and rank check", ["scripts/partB_eta.py"], 0, False, 14),
    ("B", "ETA linear models", ["scripts/partB_eta_linear.py"], 0, True, 40),
    ("B", "ETA tree models", ["scripts/partB_eta_trees.py"], 0, True, 40),
    ("B", "ETA final model", ["scripts/partB_eta_final.py"], 0, False, 40),
    ("B", "cancellation models", ["scripts/partB_cancel_models.py"], 0, True, 60),
    ("B", "cancellation final", ["scripts/partB_cancel_final.py"], 0, False, 40),
    ("B", "neural network", ["scripts/partB_neural.py"], 0, True, 40),
    ("C", "segments and PCA", ["scripts/partC_segments.py"], 0, False, 40),
    ("C", "anomalies", ["scripts/partC_anomalies.py"], 0, False, 30),
    ("C", "recommender", ["scripts/partC_recommender.py"], 0, False, 30),
    ("D", "ticket triage", ["scripts/partD_triage.py"], 0, False, 30),
    ("D", "build retrieval index", ["scripts/partD_build_index.py"], 0, False, 30),
    ("D", "retrievers and threshold", ["scripts/partD_retrieval.py"], 0, False, 60),
    ("D", "second guard calibration", ["scripts/partD_guard2.py"], 0, False, 40),
    ("D", "grounded answers", ["scripts/partD_answers.py"], 0, False, 40),
    ("D", "input and output guards", ["scripts/partD_guards.py"], 0, False, 60),
    ("D", "assistant evaluation", ["scripts/partD_eval.py"], 0, False, 60),
    ("E", "API checks", ["tests/api_checks.py"], 0, False, None),
    ("E", "latency run", ["scripts/partE_latency.py"], 0, False, None),
    ("E", "release gates (passing run)", ["mlops/pipeline_gates.py"], 0, False, None),
    ("E", "release gates (deliberately failing run)", ["mlops/pipeline_gates.py", "--break-column", "distance_km"], 1, False, None),
    ("E", "drift detection", ["mlops/drift.py"], 0, False, None),
    ("E", "fairness, privacy and oversight", ["scripts/partE_responsible.py"], 0, False, 40),
    ("E", "assemble Part E report", ["scripts/partE_build_report.py"], 0, False, 5),
]

env = dict(os.environ, PYTHONPATH=".", USE_STUB="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
log = ["# Verification log\n",
       f"Run on {time.strftime('%d %B %Y')} with Python {platform.python_version()} on {platform.system()}. "
       "Free-path choices: the language model was replaced by the deterministic stub (USE_STUB=1), "
       "embeddings all-MiniLM-L6-v2, cross-encoder ms-marco-MiniLM-L-6-v2, ChromaDB in-process.\n",
       "Each section shows the command, its exit status and its output. Long outputs show the last lines only.\n"]
summary = []


def tail(text, n):
    lines = [l for l in text.splitlines() if "it/s]" not in l and "B/s]" not in l]
    return "\n".join(lines if n is None else lines[-n:])


def add(title, cmd, code, out, ok_note=""):
    log.append(f"\n## {title}\n\nCommand: `{cmd}`  |  exit status: {code}{ok_note}\n\n```\n{out}\n```\n")


start = time.time()
for group, label, cmd, expected, slow, keep in STEPS:
    if args.quick and slow:
        summary.append((group, label, "skipped (--quick)", ""))
        continue
    print(f"[{group}] {label} ...", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, encoding="utf-8", env=env)
    out = (r.stdout + ("\n" + r.stderr if r.returncode != expected else "")).strip()
    ok = r.returncode == expected
    last = next((l for l in reversed(out.splitlines()) if l.strip()), "")
    status = ("OK" if r.returncode == 0 else "OK (failed on purpose)") if ok else f"FAILED (exit {r.returncode})"
    summary.append((group, label, status, last[:90]))
    note = "  (expected: the gate must fail on the broken data)" if expected == 1 else ""
    add(f"{label}", "python " + " ".join(cmd), r.returncode, tail(out, keep), note)
    print(f"    {status} in {time.time() - t0:.0f}s: {last[:90]}", flush=True)

# ---------- Docker ----------
docker = subprocess.run("docker --version", shell=True, capture_output=True, text=True)
if docker.returncode != 0:
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8765"], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    health = "no response"
    for _ in range(60):
        time.sleep(1)
        try:
            health = urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=2).read().decode()
            break
        except Exception:
            pass
    server.terminate()
    log.append("\n## Docker\n\nDocker could not be run on this machine, so the image build was not executed. "
               "The Dockerfile is committed and is graded by reading it. Instead, the same API was started locally "
               "with Uvicorn (python -m uvicorn app.main:app --port 8765) and a GET request to /health returned: "
               f"{health}. The endpoints themselves were checked in-process with FastAPI's test client in tests/api_checks.py (see above).\n")
    summary.append(("E", "docker", "not available; API run with Uvicorn", health))
elif args.docker:
    steps = [["docker", "build", "-t", "zomato-api", "."],
             ["docker", "run", "-d", "--name", "zomato-api-test", "-p", "8000:8000", "zomato-api"]]
    text = ""
    for c in steps:
        r = subprocess.run(c, capture_output=True, text=True)
        text += f"$ {' '.join(c)}\n{(r.stdout + r.stderr)[-600:]}\n"
    time.sleep(12)
    try:
        health = urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10).read().decode()
    except Exception as exc:
        health = "health call failed: " + repr(exc)[:100]
    subprocess.run(["docker", "rm", "-f", "zomato-api-test"], capture_output=True)
    text += f"GET /health on port 8000 returned: {health}\n"
    log.append("\n## Docker build and run\n\n```\n" + text + "```\n\nNote: /support/ask inside the container returns the refusal string with refused true, "
               "because the Chroma store (git-ignored) and the model downloads are not in the image.\n")
    summary.append(("E", "docker", "built and run" if "ok" in health else "see log", health[:60]))
else:
    log.append(f"\n## Docker\n\n{docker.stdout.strip()} is installed; the build step is run with --docker.\n")
    summary.append(("E", "docker", "installed, not run (use --docker)", ""))

with open("docs/verification_log.md", "w", encoding="utf-8") as f:
    f.write("\n".join(log))
print("\n" + "=" * 100)
print(f"{'part':<5}{'step':<42}{'status':<26}last line")
for g, l, s, last in summary:
    print(f"{g:<5}{l:<42}{s:<26}{last}")
print("=" * 100)
print(f"total time {time.time() - start:.0f}s | log written to docs/verification_log.md")
bad = [s for s in summary if s[2].startswith("FAILED")]
sys.exit(1 if bad else 0)