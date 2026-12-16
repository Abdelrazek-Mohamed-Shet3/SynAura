#!/opt/anaconda3/bin/python3
"""Launch and supervise Cloudflare Quick Tunnel for SynAura (port 8092) without interfering with ngrok."""

from pathlib import Path
import re
import signal
import subprocess
import sys

PROJECT_DIR = Path("/Users/a.sheta/Documents/PROJECTS/SynAura")
URL_FILE = PROJECT_DIR / "artifacts" / "public_url.txt"
LOG_FILE = PROJECT_DIR / "artifacts" / "tunnel.log"
URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")


def main() -> int:
    (PROJECT_DIR / "artifacts").mkdir(parents=True, exist_ok=True)
    cmd = [
        "/opt/homebrew/bin/cloudflared",
        "tunnel",
        "--no-autoupdate",
        "--url",
        "http://127.0.0.1:8092",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def _forward_sig(signum, _frame):
        if proc.poll() is None:
            proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _forward_sig)
    signal.signal(signal.SIGINT, _forward_sig)

    with LOG_FILE.open("w", encoding="utf-8") as log_f:
        assert proc.stdout is not None
        for line in proc.stdout:
            log_f.write(line)
            log_f.flush()
            m = URL_RE.search(line)
            if m:
                URL_FILE.write_text(m.group(0) + "\n", encoding="utf-8")
    return proc.wait()


if __name__ == "__main__":
    raise SystemExit(main())
