# Paste this complete file into the existing Colab study cell.
# It also works with the first delivered version of the project.
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

config = json.loads((PROJECT / "configs/experiment.json").read_text())
config.update(ranks=[4, 8, 16], checkpoints=[125, 250],
              batch_size=2, gradient_accumulation_steps=2)
stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
CONFIG_FAST = PROJECT / "configs" / f"experiment_fast_{stamp}.json"
CONFIG_FAST.write_text(json.dumps(config, indent=2), encoding="utf-8")
STUDY = PROJECT / "runs" / f"study_fast_{stamp}"


def run(*args):
    command = [sys.executable, "-u", "-m", *map(str, args)]
    environment = {**os.environ, "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen(command, cwd=PROJECT, env=environment,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
            return_code = process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


print(f"Campagne courte : 3 rangs × 250 étapes = 750 mises à jour.\nDossier : {STUDY}", flush=True)
for rank in config["ranks"]:
    print(f"\nDémarrage du rang {rank}…", flush=True)
    run("zellige_lora.train", "--config", CONFIG_FAST, "--out", STUDY, "--ranks", rank)
print("Six adaptateurs sauvegardés. La cellule suivante peut utiliser STUDY.", flush=True)
