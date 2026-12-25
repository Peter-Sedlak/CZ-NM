#!/usr/bin/env python3
"""
CZ-NM Studio — Interactive Domain Designer, Global Mesh Configurator & Storage Manager.

Launches a local web UI (http://127.0.0.1:5058) for:
  - Tab 1: Regional / LES / Historic Map Designer (any location on Earth, 5-tier scale-aware physics)
  - Tab 2: Global Cubed-Sphere Designer (C96..C384, coupled 3D ocean, auto asset builder)
  - Tab 3: Storage Paths & GPU Benchmarks (configure cznm_paths.json + RTX 4070 SUPER reference)
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
REGIONAL_DIR = ROOT_DIR / "Regional"
HTML_PATH = ROOT_DIR / "cznm_studio.html"
JOBS_DIR = ROOT_DIR / "custom_jobs"
PATHS_JSON = ROOT_DIR / "cznm_paths.json"
IS_WINDOWS = sys.platform == "win32"

if str(REGIONAL_DIR) not in sys.path:
    sys.path.insert(0, str(REGIONAL_DIR))
from src.platform_paths import default_lbc_root, default_output_root, default_static_cache_root


def _free_gib(p: Path) -> float:
    cur = p
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    try:
        return round(shutil.disk_usage(cur).free / (1024**3), 1)
    except Exception:
        return -1.0


def _detect_gpu_info() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip().splitlines()[0]
        name, tot, free, used, temp = [x.strip() for x in out.split(",")]
        return {
            "detected": True,
            "name": name,
            "total_gib": round(float(tot) / 1024.0, 2),
            "free_gib": round(float(free) / 1024.0, 2),
            "used_gib": round(float(used) / 1024.0, 2),
            "temp_c": int(float(temp)),
        }
    except Exception:
        return {"detected": False, "name": "GPU undetected", "total_gib": 12.0, "free_gib": 10.0, "used_gib": 2.0, "temp_c": 0}


def _scan_parent_ncs() -> list[dict]:
    out_root = default_output_root()
    found = []
    for sub in ("LES", "Historic", "Regional", ""):
        d = (out_root / sub) if sub else out_root
        if not d.exists():
            continue
        for p in d.glob("*.nc"):
            try:
                st = p.stat()
                found.append({
                    "path": str(p),
                    "label": f"[{sub or 'Root'}] {p.name} ({st.st_size / (1024**3):.1f} GB)",
                    "mtime": st.st_mtime,
                })
            except OSError:
                pass
    found.sort(key=lambda x: x["mtime"], reverse=True)
    return found[:40]


def _get_paths_status() -> dict:
    out_r = default_output_root()
    lbc_r = default_lbc_root()
    st_r = default_static_cache_root()
    return {
        "output_root": str(out_r),
        "output_free_gb": _free_gib(out_r),
        "lbc_root": str(lbc_r),
        "lbc_free_gb": _free_gib(lbc_r),
        "static_cache_root": str(st_r),
        "static_free_gb": _free_gib(st_r),
        "config_file": str(PATHS_JSON),
        "config_exists": PATHS_JSON.is_file(),
    }


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html", "/cznm_studio.html"):
            if not HTML_PATH.exists():
                self.send_error(404, "cznm_studio.html not found")
                return
            data = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if self.path == "/api/info":
            now = datetime.now(timezone.utc)
            def_cyc = "12" if (now.hour > 15 or (now.hour == 15 and now.minute >= 30)) else "00"
            prebuilt = [
                int(p.stem.replace("surface_c", ""))
                for p in sorted((ROOT_DIR / "Global" / "output").glob("surface_c*.npz"))
                if p.stem.replace("surface_c", "").isdigit()
            ]
            self._send_json(200, {
                "server": True,
                "is_windows": IS_WINDOWS,
                "root": str(ROOT_DIR),
                "utc_date": now.strftime("%Y%m%d"),
                "default_cycle": def_cyc,
                "gpu": _detect_gpu_info(),
                "prebuilt_global": prebuilt,
                "parent_ncs": _scan_parent_ncs(),
                "paths": _get_paths_status(),
            })
            return
        self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n).decode("utf-8", errors="replace")
        if self.path == "/api/paths":
            try:
                req = json.loads(raw)
                cfg = {}
                for k in ("output_root", "lbc_root", "static_cache_root"):
                    v = str(req.get(k, "")).strip()
                    if v:
                        p = Path(v).expanduser()
                        p.mkdir(parents=True, exist_ok=True)
                        cfg[k] = str(p)
                PATHS_JSON.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
                self._send_json(200, {"ok": True, "paths": _get_paths_status()})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return

        if self.path == "/api/launch":
            try:
                req = json.loads(raw)
                script_text = str(req.get("script_text", "")).strip()
                job_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in str(req.get("job_name", "cznm_job")))[:56] or "cznm_job"
                run_now = bool(req.get("run_now", True))
                if not script_text:
                    self._send_json(400, {"ok": False, "error": "Empty script"})
                    return
                JOBS_DIR.mkdir(parents=True, exist_ok=True)
                ext = ".txt" if IS_WINDOWS else ".sh"
                job_path = JOBS_DIR / f"run_{job_name}{ext}"
                job_path.write_text(script_text.replace("\n", "\r\n") if IS_WINDOWS else (script_text + "\n"), encoding="utf-8")
                if not IS_WINDOWS:
                    os.chmod(job_path, 0o755)
                if run_now:
                    env = os.environ.copy()
                    cmd_lines = []
                    for raw_line in script_text.splitlines():
                        ln = raw_line.strip()
                        if not ln or ln.startswith(("#", "@echo", "set -euo", "pause")):
                            continue
                        if ln.startswith("set ") and "CZNM_BF16_LEVEL=" in ln:
                            env["CZNM_BF16_LEVEL"] = ln.split("=", 1)[1].strip().strip('"')
                            continue
                        if ln.startswith("export ") and "CZNM_BF16_LEVEL=" in ln:
                            env["CZNM_BF16_LEVEL"] = ln.split("=", 1)[1].strip().strip('"')
                            continue
                        cmd_lines.append(ln)
                    if len(cmd_lines) == 1 and cmd_lines[0].lower().startswith("python "):
                        argv = shlex.split(cmd_lines[0], posix=not IS_WINDOWS)
                        argv[0] = sys.executable
                        subprocess.Popen(argv, cwd=str(ROOT_DIR), env=env)
                    elif not IS_WINDOWS:
                        subprocess.Popen(["bash", str(job_path)], cwd=str(ROOT_DIR), env=env)
                    else:
                        # Multi-step jobs: run directly via saved command without spawning cmd.exe /k .bat
                        self._send_json(200, {"ok": True, "saved": str(job_path), "launched": False, "note": "Multi-step command saved; copy and run in your terminal."})
                        return
                self._send_json(200, {"ok": True, "saved": str(job_path), "launched": run_now})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})
            return
        self.send_error(404)


def main():
    p = argparse.ArgumentParser(description="CZ-NM Studio — Interactive Domain & Mesh Designer")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5058)
    p.add_argument("--no_browser", action="store_true")
    args = p.parse_args()

    url = f"http://{args.host}:{args.port}/"
    gpu = _detect_gpu_info()
    paths = _get_paths_status()
    print("=" * 78)
    print(f" CZ-NM STUDIO  ->  {url}")
    print(f" GPU     : {gpu['name']} | {gpu['used_gib']}/{gpu['total_gib']} GiB used ({gpu['free_gib']} GiB free)")
    print(f" Outputs : {paths['output_root']} ({paths['output_free_gb']} GB free)")
    print(f" LBCs    : {paths['lbc_root']} ({paths['lbc_free_gb']} GB free)")
    print(f" Statics : {paths['static_cache_root']} ({paths['static_free_gb']} GB free)")
    print(" Keep this window open while using Studio (Ctrl+C to stop).")
    print("=" * 78, flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nCZ-NM Studio stopped.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
