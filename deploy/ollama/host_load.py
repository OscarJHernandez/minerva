#!/usr/bin/env python3
"""Report how busy this machine is, for Minerva's host picker (MINERVA_LLM_HOST_LOAD).

Ollama does not say how busy its machine is: another Ollama on the same machine, a training job or a compile is
invisible to it. This tiny server answers `GET /load` with numbers only:

    {"cpus": 32, "load1": 3.5, "mem_total": 129000000000, "mem_available": 47000000000, "gpu_busy_percent": 12}

`gpu_busy_percent` is the busiest GPU the kernel reports (`/sys/class/drm/card*/device/gpu_busy_percent`, AMD and
Intel Xe; NVIDIA through `nvidia-smi` if it is installed) and is absent when there is none. Nothing else is read or
sent: no process names, users, paths or host names. Standard library only, Linux only.

    python3 host_load.py --bind 0.0.0.0 --port 11500

It has no authentication: bind it only to a trusted network, like Ollama itself.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _meminfo() -> dict[str, int]:
    found: dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                parts = rest.split()
                if key in ("MemTotal", "MemAvailable") and parts:
                    found[key] = int(parts[0]) * 1024
    except (OSError, ValueError):
        pass
    return found


def _gpu_busy() -> float | None:
    values: list[float] = []
    for path in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"):
        try:
            with open(path, encoding="ascii") as handle:
                values.append(float(handle.read().strip()))
        except (OSError, ValueError):
            continue
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.run(  # noqa: S603  (fixed arguments, no input from the request)
                [smi, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            ).stdout
            values += [float(v) for v in out.split() if v.strip()]
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    return max(values) if values else None


def snapshot() -> dict[str, Any]:
    data: dict[str, Any] = {"cpus": os.cpu_count() or 0}
    with contextlib.suppress(OSError):
        data["load1"] = os.getloadavg()[0]
    memory = _meminfo()
    if "MemTotal" in memory and "MemAvailable" in memory:
        data["mem_total"] = memory["MemTotal"]
        data["mem_available"] = memory["MemAvailable"]
    gpu = _gpu_busy()
    if gpu is not None:
        data["gpu_busy_percent"] = gpu
    return data


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/load":
            self.send_error(404)
            return
        body = json.dumps(snapshot()).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return  # nothing is logged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11500)
    args = parser.parse_args()
    ThreadingHTTPServer((args.bind, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
