"""Run provenance, stored inside every training script's metrics JSON ("provenance" key):
exact command line, all parsed arguments, git commit (+ whether the tree had uncommitted
changes), library versions and GPU. Lets any result be re-run with the exact same settings."""
import os
import subprocess
import sys
import time

INFO = {}


def _git(*cmd):
    try:
        return subprocess.run(["git", *cmd], cwd=os.path.dirname(os.path.abspath(__file__)),
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def capture(args=None):
    """Call once right after parse_args(); fills and returns provenance.INFO."""
    import numpy, torch
    INFO.clear()
    INFO.update({
        "argv": [os.path.basename(sys.argv[0])] + sys.argv[1:],
        "args": {k: v for k, v in vars(args).items()} if args is not None else {},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    })
    return INFO
