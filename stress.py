import argparse
import http.client
import io
import json
import os
import re
import socket
import subprocess
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

NAME = "atri-stress"
PORT = 8000
UNITS = {"B": 1 / 1024 ** 2, "KiB": 1 / 1024, "MiB": 1, "GiB": 1024}


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def make_pngs(path="models/test_images.npz", count=1000):
    images = np.load(path)["images"][:count]
    pngs = []
    for image in images:
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        pngs.append(buffer.getvalue())
    return pngs


def post(sock, png):
    """Send one request in a single write,it shows.

    http.client writes headers and body separately and through Docker's port
    forwarding the second write is held back, adding roughly 40 ms per request.
    """
    head = ("POST /predict HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: image/png\r\n"
            f"Content-Length: {len(png)}\r\n\r\n").encode()
    sock.sendall(head + png)
    reply = http.client.HTTPResponse(sock)
    reply.begin()
    reply.read()
    return reply.status

#creating dashboard
def start_server(variant, image):
    docker("rm", "-f", NAME)
    done = docker("run", "-d", "--name", NAME,
                  "--memory=512m", "--memory-swap=512m", "--cpus=1",    #labels and limits sets 
                  "-p", f"{PORT}:{PORT}", "-e", f"VARIANT={variant}",
                  "-v", f"{os.path.abspath('models')}:/models", image)  
    if done.returncode:
        raise SystemExit(done.stderr)
    for _ in range(120):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                return
        except OSError:
            time.sleep(0.5)
    raise SystemExit("server did not start:\n" + docker("logs", NAME).stderr)   #error for server handling


def watch_memory(samples, origin):
    """Follow `docker stats` and keep one memory reading per second."""
    proc = subprocess.Popen(["docker", "stats", NAME, "--format", "{{.MemUsage}}"],
                            stdout=subprocess.PIPE, text=True, errors="replace")

    def read():
        last = -1.0
        for line in proc.stdout:
            found = re.search(r"([\d.]+)(B|KiB|MiB|GiB)\s*/", line)
            now = time.time() - origin
            if found and now - last >= 1.0:
                mem = float(found.group(1)) * UNITS[found.group(2)]
                if mem > 0:
                    samples.append((now, mem))
                    last = now

    threading.Thread(target=read, daemon=True).start()
    return proc


def send(pngs, total, clients):
    """`clients` threads share `total` requests. Returns (requests/s, p95 ms, errors)."""
    times, errors = [], []
    counter = iter(range(total))
    lock = threading.Lock()

    def client():
        sock = None                     # one keep-alive connection per client
        while True:
            with lock:
                i = next(counter, None)
            if i is None:
                break
            start = time.perf_counter()
            try:
                if sock is None:
                    sock = socket.create_connection(("127.0.0.1", PORT), timeout=30)
                status = post(sock, pngs[i % len(pngs)])
                if status != 200:
                    errors.append(status)
            except (OSError, http.client.HTTPException) as problem:
                errors.append(str(problem))
                if sock is not None:
                    sock.close()
                sock = None
            times.append((time.perf_counter() - start) * 1000)
        if sock is not None:
            sock.close()

    threads = [threading.Thread(target=client) for _ in range(clients)]
    begin = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    seconds = time.perf_counter() - begin
    return total / seconds, float(np.percentile(times, 95)), len(errors)


def cgroup_numbers():
    peak = docker("exec", NAME, "cat", "/sys/fs/cgroup/memory.peak").stdout.strip()
    events = docker("exec", NAME, "cat", "/sys/fs/cgroup/memory.events").stdout
    kills = re.search(r"^oom_kill (\d+)", events, re.M)
    if not peak or not kills:       # container is gone: ask Docker instead
        state = docker("inspect", "-f", "{{.State.OOMKilled}}", NAME).stdout.strip()
        return None, int(state == "true")
    return int(peak) / 1024 ** 2, int(kills.group(1))


def run_variant(variant, image, pngs, total):
    print(f"--- {variant}: starting server")
    start_server(variant, image)
    origin, samples = time.time(), []
    watcher = watch_memory(samples, origin)
    time.sleep(3)

    print(f"{variant}: {total} requests, 1 client")
    seq_rps, seq_p95, seq_errors = send(pngs, total, 1)
    switch = time.time() - origin
    print(f"{variant}: {total} requests, 4 clients")
    conc_rps, conc_p95, conc_errors = send(pngs, total, 4)
    time.sleep(2)

    peak, kills = cgroup_numbers()
    watcher.kill()
    docker("rm", "-f", NAME)
    row = {"seq_rps": seq_rps, "conc4_rps": conc_rps, "p95_ms": conc_p95,
           "seq_p95_ms": seq_p95, "peak_mem_mb": peak, "oom_kills": kills,
           "errors": seq_errors + conc_errors}
    print(variant, json.dumps(row, indent=2))
    return row, samples, switch


def plot(runs, path):
    fig, axes = plt.subplots(len(runs), 1, figsize=(9, 3 * len(runs)), squeeze=False)
    for ax, (variant, (_, samples, switch)) in zip(axes[:, 0], runs.items()):
        if samples:
            seconds, mem = zip(*samples)
            ax.plot(seconds, mem)
        ax.axvline(switch, color="gray", linestyle="--")
        ax.set_title(f"{variant}: 1 client, then 4 clients (dashed line)")
        ax.set_xlabel("seconds")
        ax.set_ylabel("memory (MiB)")
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["V0", "V5"])
    parser.add_argument("--requests", type=int, default=10000)
    parser.add_argument("--image", default="atri-edge:latest")
    args = parser.parse_args()

    pngs = make_pngs()
    # one throwaway container, so reading the libraries from disk is not
    # counted against the first variant's peak memory
    start_server(args.variants[-1], args.image)
    docker("rm", "-f", NAME)

    runs = {v: run_variant(v, args.image, pngs, args.requests) for v in args.variants}

    os.makedirs("models/results", exist_ok=True)
    with open("models/results/stress.json", "w") as f:
        json.dump({v: r[0] for v, r in runs.items()}, f, indent=2)
    with open("models/results/stress_memory.json", "w") as f:
        json.dump({v: r[1] for v, r in runs.items()}, f)
    plot(runs, "plots/stress_memory.png")


if __name__ == "__main__":
    main()
