#!/usr/bin/env python3
"""Embed .cl kernels into a C++ header (generated at build time, not checked in)."""
import pathlib, sys

def main():
    if len(sys.argv) != 3:
        print("usage: embed_kernels.py <kernels_dir> <out_header>")
        sys.exit(2)
    kdir = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    names = sorted(p.name for p in kdir.glob("*.cl"))
    lines = ["#pragma once", "struct EmbeddedKernel { const char * name; const char * src; };", "static const EmbeddedKernel kEmbeddedKernels[] = {"]
    for n in names:
        src = (kdir / n).read_text()
        delim = "HEARTH_CL"
        assert f"){delim}\"" not in src
        lines.append(f'  {{"{n}", R"{delim}({src}){delim}"}},')
    lines.append("};")
    out.write_text("\n".join(lines) + "\n")
    print(f"embedded {len(names)} kernels -> {out}")

if __name__ == "__main__":
    main()
