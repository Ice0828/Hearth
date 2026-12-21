#!/usr/bin/env python3
"""Materialize a build-tree transcribe.cpp source with ggml 1.2.0 + Hearth patches.

The pinned transcribe.cpp checkout stays untouched. By default the output tree
replaces its vendored ggml with the ggml tarball from llama.cpp PR #34082
(Hexagon support), re-applies transcribe's six downstream ggml patches as one
1.2.0 compat patch, and adds the optional Cohere V2 profiling patch. The HTP
skeleton prefix-map patch is applied to the copied ggml tree so the shipped DSP
binary never embeds the builder's absolute paths.

With --external-ggml the vendored ggml is left untouched and not compiled: the
build links the unified shared ggml instead, so only the CMake recipe is
patched to skip add_subdirectory(ggml).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

LLAMA_REPO = 'https://github.com/log2/llama.cpp'
LLAMA_PIN = 'fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee'
UPSTREAM = f"""repo: {LLAMA_REPO}
sha: {LLAMA_PIN}
patches: scripts/speech/patches/ggml-1.2.0-transcribe-compat.patch
This tree is generated from the ggml directory of the upstream commit above by
scripts/speech/prepare-ggml-1.2.0.py. Do not edit it by hand.
"""


def run(cmd, **kwargs):
    print('+', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def checkout_llama(llama: Path, repo: str, pin: str):
    if not (llama / '.git').is_dir():
        llama.parent.mkdir(parents=True, exist_ok=True)
        run(['git', 'clone', '--filter=blob:none', '--no-checkout', repo, str(llama)])
    try:
        subprocess.run(['git', '-C', str(llama), 'cat-file', '-e', pin + '^{commit}'], check=True)
    except subprocess.CalledProcessError:
        run(['git', '-C', str(llama), 'fetch', '--depth', '1', 'origin', pin])
    run(['git', '-C', str(llama), 'checkout', '--detach', pin])
    actual = subprocess.check_output(['git', '-C', str(llama), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != pin:
        raise SystemExit(f'llama.cpp checkout is {actual}, expected {pin}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--dest', required=True, type=Path)
    parser.add_argument('--llama', required=True, type=Path)
    parser.add_argument('--llama-repo', default=LLAMA_REPO)
    parser.add_argument('--llama-pin', default=LLAMA_PIN)
    parser.add_argument('--patches', required=True, type=Path)
    parser.add_argument('--external-ggml', action='store_true',
                        help='skip replacing ggml/ and apply the external shared ggml CMake patch')
    args = parser.parse_args()
    args.source, args.dest, args.llama, args.patches = (a.resolve() for a in (args.source, args.dest, args.llama, args.patches))
    if subprocess.check_output(['git', '-C', str(args.source), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
        raise SystemExit('pinned transcribe.cpp checkout is dirty')
    if args.external_ggml:
        if not (args.llama / '.git').is_dir():
            raise SystemExit(f'missing pinned llama.cpp checkout: {args.llama}')
        actual = subprocess.check_output(['git', '-C', str(args.llama), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != args.llama_pin:
            raise SystemExit(f'llama.cpp checkout is {actual}, expected {args.llama_pin}')
    else:
        checkout_llama(args.llama, args.llama_repo, args.llama_pin)
    if args.dest.exists():
        shutil.rmtree(args.dest)
    shutil.copytree(args.source, args.dest, symlinks=True, ignore=shutil.ignore_patterns('.git'))
    if args.external_ggml:
        # The unified shared ggml is supplied by the whisper-hexagon staging
        # output; the vendored ggml/ copy is neither replaced nor compiled.
        run(['patch', '-d', str(args.dest), '-p1', '--batch', '--forward',
             '-i', str(args.patches / 'transcribe-external-ggml.patch')])
    else:
        shutil.rmtree(args.dest / 'ggml')
        shutil.copytree(args.llama / 'ggml', args.dest / 'ggml', symlinks=True,
                        ignore=shutil.ignore_patterns('.git', '.github'))
        run(['patch', '-d', str(args.dest / 'ggml'), '-p1', '--batch', '--forward',
             '-i', str(args.patches / 'ggml-1.2.0-transcribe-compat.patch')])
        # The HTP skel is built by an ExternalProject that does not inherit the parent
        # -ffile-prefix-map, so the DSP ELF would otherwise embed this build tree's
        # absolute path. Apply the map inside the sub-build too. This patch is rooted
        # at the tree that contains ggml/ (like the llama.cpp checkout), not at ggml/.
        run(['patch', '-d', str(args.dest), '-p1', '--batch', '--forward',
             '-i', str(args.patches / 'ggml-hexagon-htp-prefix-map.patch')])
        (args.dest / 'ggml/UPSTREAM').write_text(UPSTREAM)
    run(['patch', '-d', str(args.dest), '-p1', '--batch', '--forward',
         '-i', str(args.patches / 'transcribe-cohere-v2-profile.patch')])
    print(args.dest)


if __name__ == '__main__':
    main()
