"""Serve the pinned d1-Omni controller locally for one experiment."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

CONTROLLER = {
    "repo": "LiquidAI/d1-omni-600M-GGUF",
    "revision": "0439714",
    "directory": "LiquidAI-d1-omni-600M-GGUF",
    "filename": "d1-omni-600M-Q8_0.gguf",
    "sha256": "cd94463f4cac9c700ec6750df8df005bb6846de410e159d1f5e985e1171693d3",
}


def find_server():
    binary = os.environ.get("DWSP_LLAMA_SERVER") or shutil.which("llama-server")
    if binary is None or not Path(binary).is_file():
        raise FileNotFoundError("Set DWSP_LLAMA_SERVER to a GPU-enabled llama-server with System One support.")
    return binary


def read_server_log(log):
    log.flush()
    log.seek(0)
    return log.read().decode(errors="replace")


def wait_until_ready(server, opener, url):
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline and server.poll() is None:
        try:
            with opener.open(url + "/health", timeout=1) as reply:
                if reply.status == 200:
                    return
        except (URLError, TimeoutError):
            time.sleep(0.3)
    raise RuntimeError("d1-Omni failed to become ready.")


@contextmanager
def start_omni(checkpoint, gpu_name, cache_dir):
    """Start an isolated local server and verify that it offloaded every layer."""
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing controller checkpoint: {checkpoint}")
    binary = find_server()
    listed = subprocess.check_output([binary, "--list-devices"], stderr=subprocess.STDOUT, text=True, timeout=12)
    matches = [line.strip().split(":", 1)[0] for line in listed.splitlines() if gpu_name in line and ":" in line]
    device = os.environ.get("DWSP_LLAMA_DEVICE") or (matches[0] if matches else None)
    if device is None:
        raise RuntimeError(f"llama-server does not see CUDA's GPU {gpu_name!r}. Devices: {listed.strip()}")
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    args = [binary, "--model", str(checkpoint), "--host", "127.0.0.1", "--port", str(port), "-lv", "4",
            "--device", device, "-ngl", "999", "--fit", "off", "--no-mmproj", "--parallel", "1",
            "--ctx-size", "4096", "-b", "4096", "-ub", "4096", "--threads", "2", "--cache-ram", "0"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=cache_dir) as log:
        server = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_until_ready(server, opener, url)
            startup_log = read_server_log(log)
            offload = re.search(r"offloaded (\d+)/(\d+) layers to GPU", startup_log)
            if offload is None or offload[1] != offload[2]:
                raise RuntimeError("Could not verify that llama-server offloaded all controller layers.")
            if "decision model type: lfm2-d1-omni" not in startup_log:
                raise RuntimeError("llama-server did not recognize the d1-Omni decision checkpoint.")
            details = {"device": device, "layers_offloaded": int(offload[1]),
                       "buffers": [line.split(" I ", 1)[-1] for line in startup_log.splitlines()
                                   if "buffer size" in line and device in line]}

            def choose(state, questions):
                payload = json.dumps({"state": state, "questions": questions}, allow_nan=False).encode()
                req = Request(url + "/v1/systemone", data=payload, headers={"Content-Type": "application/json"})
                try:
                    with opener.open(req, timeout=35) as reply:
                        return json.load(reply)
                except HTTPError as error:
                    raise RuntimeError(f"d1-Omni HTTP {error.code}: {error.read().decode(errors='replace')}") from error

            yield choose, details
        except Exception as error:
            if "llama-server" in str(error) or server.poll() is not None:
                error.add_note(read_server_log(log)[-3500:])
            raise
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
