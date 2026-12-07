"""Run the complete experiment in isolated stages, stopping on the first failure."""
import os
import subprocess
import sys


def main():
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    for stage in [("data",), ("models",), ("evaluate", "validation"), ("evaluate", "test"),
                  ("analysis",), ("verify",), ("exposure",), ("allocation",), ("figures",)]:
        print("Running", " ".join(stage), flush=True)
        subprocess.run([sys.executable, "-m", "study." + stage[0], *stage[1:]], env=env, check=True)


if __name__ == "__main__":
    main()
