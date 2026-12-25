"""Build the hardware test kit: programs plus every library they load.

The kit runs on a machine without its ROCm, its C library or any container image, so
a faulty image cannot look like faulty hardware. Rebuild after a change of the
sources: python -m vap.remote.kit HOST --image IMAGE
"""

from __future__ import annotations

import argparse
import io
import tarfile
from pathlib import Path

from vap.remote import ssh

SOURCES = Path(__file__).with_name("bench")
KIT = SOURCES / "kit.tar.xz"
GFX11 = "gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153"
GFX12 = "gfx1200 gfx1201"

BUILD = r"""
set -e
mkdir -p /src /kit/bin /kit/lib /tb
tar -xf - -C /src
root=$(python3 -c 'import importlib.util as u; s = u.find_spec("_rocm_sdk_devel"); print(next(iter(s.submodule_search_locations)) if s else "/opt/rocm")')
arch() { for a in $1; do printf -- "--offload-arch=%s " $a; done; }
all="@GFX11@ @GFX12@"
hip="$root/bin/hipcc -O3 -std=c++20 -mno-wavefrontsize64 -L$root/lib"
cd /src
for t in fp32 bf16 fp16 int8 int4; do $hip $(arch "$all") -DTYPE_$t peak.hip -o /kit/bin/$t & done
$hip $(arch "@GFX12@") -DTYPE_fp8 peak.hip -o /kit/bin/fp8 &
$hip $(arch "$all") health.hip -lpthread -o /kit/bin/health &
tar -xzf transferbench-*.tar.gz -C /tb
$root/bin/hipcc -O3 -std=c++20 $(arch "$all") -L$root/lib -DSINGLE_KERNEL -I/tb/src/header \
  -I/tb/src/client -I/tb/src/client/Presets -I/tb/third-party/ibverbs /tb/src/client/Client.cpp \
  -lnuma -lhsa-runtime64 -lpthread -ldl -o /kit/bin/transfer &
gcc -O3 -mavx2 -fopenmp stream.c -lnuma -o /kit/bin/dram &
for job in $(jobs -p); do wait $job; done
export LD_LIBRARY_PATH=$root/lib:$root/lib/rocm_sysdeps/lib
for f in /kit/bin/*; do ldd $f; done | grep -o '/[^ ]*' | sort -u | while read lib; do
  cp -L $lib /kit/lib/
done
strip --strip-unneeded /kit/lib/*.so* /kit/bin/* 2>/dev/null || true
cp /kit/lib/ld-linux-x86-64.so.2 /kit/loader
chmod 755 /kit/loader /kit/bin/*
printf '{"gfx11": "%s", "gfx12": "%s", "rocm": "%s"}' "@GFX11@" "@GFX12@" \
  "$(cat $root/.info/version $root/share/doc/rocm-core/version 2>/dev/null | head -1)" > /kit/kit.json
tar -C /kit --sort=name --owner=0 --group=0 --mtime=@0 -cf - . | xz -9 -T0 > /tmp/kit
""".replace("@GFX11@", GFX11).replace("@GFX12@", GFX12)


def build(host: str, image: str) -> Path:
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for path in SOURCES.iterdir():
            if path.suffix in (".hip", ".h", ".c", ".gz"):
                data = path.read_bytes()
                if path.suffix != ".gz":
                    data = data.replace(b"\r\n", b"\n")
                info = tarfile.TarInfo(path.name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    script = f"exec 3>&1 1>&2; ({BUILD}\n) && cat /tmp/kit >&3"
    args = ["docker", "run", "--rm", "-i", "--network", "none", "--entrypoint", "bash"]
    temp = KIT.with_suffix(".tmp")
    ssh.run(
        ssh.resolve(host),
        [*args, image, "-c", script],
        data=stream.getvalue(),
        output=temp,
        timeout=1800,
    )
    temp.replace(KIT)
    return KIT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the hardware test kit")
    parser.add_argument("host")
    parser.add_argument("--image", required=True)
    options = parser.parse_args()
    path = build(options.host, options.image)
    print(f"{path}  {path.stat().st_size / 1e6:.1f} MB")
