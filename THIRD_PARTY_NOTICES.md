# Third-Party Notices

## AMD-AGI TraceLens — Trace Fusion

`vap/postprocess/fuse.py` is a focused adaptation of the TraceFuse implementation from:

- Project: [AMD-AGI/TraceLens](https://github.com/AMD-AGI/TraceLens)
- Source file: `TraceLens/TraceFusion/trace_fuse.py`
- Source commit: `2eae9b056b3db46656bda030499ec6d4e1310ea4`
- License: MIT

Only the behavior required to merge VAP's PyTorch JSON and JSON.GZ rank traces
was retained. TraceLens's other analysis features and dependencies are not
included.

### MIT License

Copyright (c) 2024 - 2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## three.js

`public/scene.js` bundles parts of [three.js](https://github.com/mrdoob/three.js)
0.188.0 (MIT). The licence text is at the top of that file. Rebuild it with
`npm run build` in `frontend`.

## ROCm TransferBench

`vap/remote/bench/transferbench-1.71.03.tar.gz` holds the unmodified `src` and
`third-party/ibverbs` directories of:

- Project: [ROCm/TransferBench](https://github.com/ROCm/TransferBench)
- Version: v1.71.03, commit `e1eab348696f2eb5a1b9dde500739d9b59044144`
- License: MIT, included in the archive as `LICENSE.md`

It is built once into the hardware test kit below.

## Hardware test kit

`vap/remote/bench/kit.tar.xz` holds VAP's test programs, TransferBench and unmodified
copies of the libraries they load, so that the test depends on neither the ROCm of a
machine nor a container image. `python -m vap.remote.kit HOST --image IMAGE` rebuilds
it from the sources in that folder. The libraries come from the image used to build:

- ROCm (HIP, ROCr, comgr with LLVM, rocprofiler-register and their bundled
  dependencies): MIT, NCSA and Apache-2.0 with LLVM exceptions, plus the licenses of
  the bundled zlib, zstd, bzip2, xz, elfutils, libdrm and numactl
- GNU C library and libnuma: LGPL-2.1
- libstdc++, libgcc and libgomp: GPL-3.0 with the GCC Runtime Library Exception
