"""Start the web app, push the sample list through every step, download the result, stop the app.

A quick end-to-end check that an install works, the same on Windows, macOS and Linux:

    python scripts/smoke_test.py

To check a copy that is already running somewhere, give its address and nothing
is started on this machine:

    python scripts/smoke_test.py --url https://ai-data-governance-engine.onrender.com

Without --url it talks to the app over real HTTP on this machine only. The sample list uses
".example" domains, which the engine never looks up, so the one outside lookup
is a DNS question about the throwaway mail provider that appears in the sample.
It works with no network too. Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

STAGES = ["normalize", "phone", "deduplicate", "validate", "enrich", "classify", "score",
          "compliance", "icp", "lead-to-account", "monitor", "health"]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def call(base: str, path: str, method: str = "GET", timeout: float = 120.0):
    request = urllib.request.Request(base + path, method=method, data=b"" if method == "POST" else None,
                                     headers={"User-Agent": "forge-smoke-test"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.status, response.headers, response.read()


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end check of the web app with the sample list.")
    parser.add_argument("--url", help="Address of a copy that is already running. Left out: start one here.")
    parser.add_argument("--wait", type=float, default=90.0,
                        help="Seconds to wait for the app to answer (a sleeping free-tier host needs about 60)")
    args = parser.parse_args()

    server = None
    if args.url:
        base = args.url.rstrip("/")
    else:
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "engine.web.app:app", "--host", "127.0.0.1", "--port", str(port),
             "--log-level", "warning"],
        )
    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(("PASS  " if ok else "FAIL  ") + label + (f"  ({detail})" if detail else ""))
        if not ok:
            failures.append(label)

    try:
        started = time.time()
        while True:
            if server is not None and server.poll() is not None:
                print("FAIL  the web app stopped while starting. Is the package installed? Try: pip install -e .")
                return 1
            try:
                call(base, "/api/status", timeout=10 if args.url else 2)
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                if time.time() - started > args.wait:
                    print(f"FAIL  the web app at {base} did not answer within {args.wait:.0f} seconds")
                    return 1
                time.sleep(0.5)
        check("web app starts and answers", True, f"{time.time() - started:.1f}s")

        status, _, body = call(base, "/")
        check("home page is served", status == 200 and b"Forge" in body)

        _, _, body = call(base, "/api/load-sample", "POST")
        sample = json.loads(body)
        session = sample["session_id"]
        check("sample list loads", sample["records"] == 200, f"{sample['records']} records")

        for stage in STAGES:
            try:
                _, _, body = call(base, f"/api/{session}/{stage}", "POST")
                result = json.loads(body)
                check(f"step {stage}", result.get("status") == "ok", f"{result.get('elapsed_seconds')}s")
            except urllib.error.HTTPError as exc:
                check(f"step {stage}", False, f"HTTP {exc.code}: {exc.read()[:200]!r}")

        _, headers, body = call(base, f"/api/{session}/download?format=csv")
        rows = list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
        check("cleaned list downloads", "attachment" in headers.get("content-disposition", "") and len(rows) > 0,
              f"{len(rows)} records, {len(rows[0])} columns")
        check("duplicates were merged", 0 < len(rows) < 200, f"200 in, {len(rows)} out")
        check("job titles were standardised", any(row.get("title_standardized") for row in rows))
        check("every record has a score and a tier",
              all(row.get("tier") in ("AI-Ready", "Needs Work", "Not AI-Ready") for row in rows))

        try:
            call(base, "/api/0000000000000000/normalize", "POST")
            check("an unknown session gets a plain 404", False, "no error was raised")
        except urllib.error.HTTPError as exc:
            message = json.loads(exc.read()).get("error", "")
            check("an unknown session gets a plain 404", exc.code == 404 and "Session not found" in message)
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()

    print()
    print("All checks passed." if not failures else f"{len(failures)} check(s) failed: {', '.join(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
