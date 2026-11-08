"""Stream subprocess output into a notebook and stop the child on interruption."""
import os
import subprocess
import sys


def stream_command(command, cwd):
    environment = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    with subprocess.Popen(command, cwd=cwd, env=environment, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", bufsize=1) as process:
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


def run_module(project, *arguments):
    return stream_command([sys.executable, "-u", "-m", *map(str, arguments)], project)
