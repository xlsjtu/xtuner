"""Publish a job-local torchrun rendezvous endpoint for the Share pool."""

import os
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path


def local_addresses() -> Iterator[str]:
    yield os.environ.get("KUBEBRAIN_REPLICA_IP", "")
    node = os.environ.get("KUBEBRAIN_NODE_NAME")
    if node:
        try:
            yield from (info[4][0] for info in socket.getaddrinfo(node, None, socket.AF_INET))
        except socket.gaierror:
            pass
    yield from subprocess.check_output(["hostname", "-I"], text=True).split()


def publish(endpoint: Path) -> None:
    for address in local_addresses():
        try:
            packed = socket.inet_pton(socket.AF_INET, address)
            if packed[0] in (0, 127):
                continue
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind((address, 0))
                port = listener.getsockname()[1]
        except OSError:
            continue
        temporary = endpoint.with_suffix(".tmp")
        temporary.write_text(f"{address} {port}\n")
        temporary.replace(endpoint)
        return
    raise RuntimeError("No bindable rank-0 IPv4 address for host-network rendezvous")


if __name__ == "__main__":
    endpoint = Path(os.environ["WORK_DIR"]) / "torchrun-endpoint"
    if int(os.environ["KUBEBRAIN_REPLICA"]) == 0:
        publish(endpoint)
    deadline = time.monotonic() + 180
    while not endpoint.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Rank 0 did not publish {endpoint}")
        time.sleep(1)
    print(endpoint.read_text().strip())
