"""Manage a host-only gcloud token refresher for the local Compose stack."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

RUNTIME = Path(__file__).resolve().parents[1] / "runtime"
PID_FILE = RUNTIME / "cloud-auth.pid"
SCRIPT = Path(__file__).resolve()


def refresh(folder):
    try:
        result = subprocess.run(
            ["gcloud", "auth", "print-access-token", "--quiet"],
            check=True, capture_output=True, text=True, timeout=45,
        )
        if not result.stdout.strip():
            raise ValueError("Empty access token")
    except (OSError, subprocess.SubprocessError, ValueError):
        print("Google authorization failed. Check gcloud auth login.", file=sys.stderr, flush=True)
        return False
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as handle:
        handle.write(result.stdout.strip())
    Path(handle.name).replace(folder / "token")
    print("Stepwise runtime Google authorization refreshed.", flush=True)
    return True


def running_pid():
    try:
        pid = int(PID_FILE.read_text())
    except (OSError, ValueError):
        return None
    check = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
    return pid if check.returncode == 0 and f"{SCRIPT} refresh " in check.stdout else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="refresh", choices=["start", "stop", "refresh"])
    parser.add_argument("directory", nargs="?", type=Path)
    args = parser.parse_args()
    folder = args.directory or Path(os.getenv("STEPWISE_AUTH_DIR") or RUNTIME / "auth")
    folder = folder.resolve()
    if args.action == "stop":
        if pid := running_pid():
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        PID_FILE.unlink(missing_ok=True)
        (folder / "token").unlink(missing_ok=True)
        return

    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder.chmod(0o700)
    if args.action == "refresh":
        # The launcher has already refreshed the token before starting the child.
        if args.directory is None:
            refresh(folder)
        while True:
            time.sleep(1200)
            refresh(folder)

    if pid := running_pid():
        command = subprocess.check_output(["ps", "-p", str(pid), "-o", "command="], text=True)
        if not command.rstrip().endswith(f"refresh {folder}"):
            parser.error("Auth directory changed. Stop the previous stack with its original settings.")
    if not refresh(folder):
        return 1
    if not pid:
        with (RUNTIME / "cloud-auth.log").open("a") as log:
            process = subprocess.Popen(
                [sys.executable, str(SCRIPT), "refresh", str(folder)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
            )
        PID_FILE.write_text(f"{process.pid}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
