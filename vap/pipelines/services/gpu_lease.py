"""Host-local advisory GPU reservations shared by CLI and Web runs."""

from __future__ import annotations

import json
import select
import shlex
import subprocess
import sys
from contextlib import contextmanager

from vap.clock_probe.execution.host import ssh_command

# The worker need not have VAP installed. EOF releases every lock on that host.
_HOLDER = """
import fcntl, json, os, re, sys
from pathlib import Path
devices = json.loads(sys.stdin.readline())
nodes = set()
for device in devices or ['/dev/dri']:
    path = Path(device)
    if path == Path('/dev/dri'):
        nodes.update(node.name for node in Path('/sys/class/drm').glob('renderD*'))
    elif path.parent == Path('/dev/dri'):
        nodes.add(path.name)
if not nodes:
    sys.exit('no render nodes')
for node in sorted(nodes):
    if not re.fullmatch('renderD[0-9]+', node):
        sys.exit('invalid render node: ' + node)
    fd = os.open('/tmp/vap-gpu-' + node + '.lock', os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(node + ' is reserved by another VAP run')
print('VAP_LOCKED', flush=True)
sys.stdin.read()
"""


@contextmanager
def gpu_lease(
    devices: list[str] | None, host: str | None = None, ssh_key: str | None = None
):
    command = [sys.executable, "-c", _HOLDER]
    if host:
        command = ssh_command(host, ["python3", "-c", shlex.quote(_HOLDER)], ssh_key)
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        process.stdin.write(json.dumps(devices) + "\n")
        process.stdin.flush()
        if not select.select([process.stdout], [], [], 15)[0]:
            raise RuntimeError(f"GPU reservation timed out on {host or 'local'}")
        status = process.stdout.readline().strip()
        if status != "VAP_LOCKED":
            raise RuntimeError(
                f"Cannot reserve GPUs on {host or 'local'}: {status or 'holder exited'}"
            )
        yield process
    finally:
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
