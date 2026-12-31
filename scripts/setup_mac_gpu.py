"""Build (or remove) the Mac GPU engines' own environment (readme §1, §5.3).

    python scripts/setup_mac_gpu.py            # about 1 GB with the weights
    python scripts/setup_mac_gpu.py --remove   # back to the engines without it

It goes in <data_dir>/mac_gpu_env and touches nothing else. The app uses it
from the next song on, and falls back to its own engines whenever it fails.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ALLIN1_MLX = "all-in-one-mlx==1.0.14"
# Loads both models once: the weights are downloaded here, not on a first song.
WARM = """
import json, sys
from importlib.metadata import version
sys.path.insert(0, sys.argv[1])
import child
child._demucs(); child._allin1(sys.argv[2])
print(json.dumps({p: version(p) for p in ("demucs-mlx", "all-in-one-mlx", "mlx")}))
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--remove", action="store_true")
    args = ap.parse_args(argv)
    from config import apple_silicon, current_allin1_model
    from mac_gpu import client
    env = client.env_dir()
    if args.remove:
        shutil.rmtree(env, ignore_errors=True)
        print(f"Removed {env}. The app uses its own engines again.")
        return 0
    if not apple_silicon():
        print("These engines need a Mac with Apple Silicon.")
        return 1
    shutil.rmtree(env, ignore_errors=True)
    pip = [str(client.python()), "-m", "pip", "install", "-q"]
    for cmd in ([sys.executable, "-m", "venv", str(env)],
                [*pip, "-r", str(ROOT / "requirements-mac-gpu.txt")],
                [*pip, "--no-deps", ALLIN1_MLX]):
        print("…", " ".join(cmd[-3:]), flush=True)
        subprocess.run(cmd, check=True)
    print("… downloading and loading the models", flush=True)
    done = subprocess.run([str(client.python()), "-c", WARM, str(ROOT / "mac_gpu"),
                           current_allin1_model()],
                          check=True, stdout=subprocess.PIPE, encoding="utf-8")
    # Last, so a setup that stopped half way is never used.
    found = json.loads(done.stdout.strip().splitlines()[-1])
    client.ready_file().write_text(json.dumps(found), encoding="utf-8")
    print("Ready:", ", ".join(f"{k} {v}" for k, v in found.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
