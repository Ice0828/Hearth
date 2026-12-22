#!/usr/bin/env python3
"""Stage the optional ARM64 Hexagon Whisper runtime, provenance and checksums."""
from pathlib import Path
import hashlib, json, os, re, shutil, struct, subprocess, sys

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / 'scripts'))
from native_abis import ELF_IDENTITY, source_set_digest, update_checksums
from htp_skeletons import HTP_ARCHS, HTP_SKELETON_FORMAT, dsp_skeleton_name

ABI = 'arm64-v8a'
LLAMA_PIN = 'fe27d4cb406fb5a92b4cb9b243fdc4f4d09816ee'
DSP_MACHINE = 164  # EM_QDSP6 / Qualcomm DSP6

build_dir = Path(os.environ.get('HEARTH_HEXAGON_BUILD', root / 'build/whisper-hexagon-toolchain/build'))
out_dir = Path(os.environ.get('HEARTH_HEXAGON_OUT', root / 'build/whisper-hexagon-toolchain/out'))
ndk = Path(os.environ.get('ANDROID_NDK_HOME',
            os.environ.get('ANDROID_NDK_ROOT',
                           '/home/cww/Android/Sdk/ndk/27.0.12077973')))
revision = next(line.split('=', 1)[1].strip() for line in (ndk / 'source.properties').read_text().splitlines()
                if line.startswith('Pkg.Revision'))
assert revision == '27.0.12077973', 'Use the pinned NDK'
strip = next(ndk.glob('toolchains/llvm/prebuilt/*/bin/llvm-strip'))
readelf = strip.with_name('llvm-readelf')
lib_root = root / 'common-jni/src/main/jniLibs'
target_dir = lib_root / ABI
target_dir.mkdir(parents=True, exist_ok=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def elf_header(data):
    assert len(data) >= 52 and data[:4] == b'\x7fELF' and data[5] == 1
    kind, machine = struct.unpack_from('<HH', data, 16)
    return data[4], kind, machine


def verify_android_elf(name, data):
    width, machine = ELF_IDENTITY[ABI]
    cls, kind, actual = elf_header(data)
    assert cls == width and kind == 3 and actual == machine, (name, cls, kind, actual)


def verify_dsp_elf(name, data):
    cls, kind, machine = elf_header(data)
    assert cls == 1 and kind == 3 and machine == DSP_MACHINE, (name, cls, kind, machine)


def load_sources():
    candidates = [
        'common-jni/src/main/cpp/whisper/hexagon/whisper_hexagon_plugin.cpp',
        'common-jni/src/main/cpp/whisper/hexagon/CMakeLists.txt',
        'common-jni/src/main/cpp/whisper/hexagon/exports.map',
        'common-jni/src/main/cpp/whisper/whisper_runtime_api.h',
        'common-jni/src/main/cpp/whisper/whisper_runtime.h',
        'common-jni/src/main/cpp/whisper/upstream/include/whisper.h',
        'common-jni/src/main/cpp/whisper/upstream/ggml/include/ggml.h',
        'scripts/whisper/hexagon/build-runtime.sh',
        'scripts/whisper/hexagon/stage-runtime.py',
        'scripts/whisper/hexagon/patches/0001-hexagon-fa-m1-hvx.patch',
        'scripts/whisper/hexagon/patches/0002-hexagon-release-session.patch',
        'scripts/speech/patches/ggml-1.2.0-transcribe-compat.patch',
        'scripts/speech/patches/ggml-hexagon-htp-prefix-map.patch',
        'scripts/whisper/hexagon/README.md',
        'scripts/native_abis.py',
        'scripts/htp_skeletons.py',
    ]
    return {name: sha(root / name) for name in sorted(candidates)}


# Copy plugin and Android shared libs, then strip and verify.
android_names = [
    'libhearth_whisper_hexagon.so',
    'libggml.so', 'libggml-base.so', 'libggml-cpu.so', 'libggml-hexagon.so',
]
for name in android_names:
    source = out_dir / 'lib' / name
    if not source.is_file():
        source = build_dir / 'bin' / name
    assert source.is_file(), f'Missing built runtime: {source}'
    verify_android_elf(name, source.read_bytes())
    target = target_dir / name
    shutil.copy2(source, target)
    subprocess.run([str(strip), '--strip-unneeded', str(target)], check=True)
    verify_android_elf(name, target.read_bytes())

dsp_skeletons = {}
for arch in HTP_ARCHS:
    skeleton_name = dsp_skeleton_name(arch)
    htp_source = out_dir / 'lib' / skeleton_name
    if not htp_source.is_file():
        htp_source = build_dir / 'ggml/src/ggml-hexagon' / skeleton_name
    assert htp_source.is_file(), f'Missing HTP DSP skeleton: {htp_source}'
    htp_data = htp_source.read_bytes()
    verify_dsp_elf(skeleton_name, htp_data)
    htp_target = target_dir / skeleton_name
    htp_target.write_bytes(htp_data)
    htp_target.chmod(0o755)
    dsp_skeletons[arch] = {
        'arch': arch, 'name': skeleton_name, 'file': skeleton_name, 'abi': ABI,
        'bytes': htp_target.stat().st_size, 'sha256': sha(htp_target),
        'format': HTP_SKELETON_FORMAT, 'machine': DSP_MACHINE,
    }

# The plugin must export only its versioned API table, never JNI or GGML symbols.
symbols = subprocess.check_output([str(readelf), '--dyn-syms', '-W', str(target_dir / 'libhearth_whisper_hexagon.so')], text=True)
exports = {line.split()[-1] for line in symbols.splitlines()
           if re.search(r'\b(?:GLOBAL|WEAK)\s+DEFAULT\s+\d+\s+', line)}
assert exports == {'hearth_whisper_hexagon_api_v1'}, exports
for name in android_names:
    info = subprocess.check_output([str(readelf), '-lW', str(target_dir / name)], text=True)
    aligns = [int(line.split()[-1], 16) for line in info.splitlines() if line.strip().startswith('LOAD ')]
    assert aligns and min(aligns) >= 16384, (name, aligns)
    dyn = subprocess.check_output([str(readelf), '-d', str(target_dir / name)], text=True)
    needed = set(re.findall(r'\(NEEDED\).*?\[(.*?)\]', dyn))
    assert 'libvulkan.so' not in needed and 'libOpenCL.so' not in needed, (name, needed)
    assert 'libcommon_jni.so' not in needed, (name, needed)

llama_src = Path(os.environ.get('LLAMA_SRC', root / 'build/whisper-hexagon-toolchain/src/llama.cpp'))
llama_revision = None
if (llama_src / '.git').exists():
    llama_revision = subprocess.check_output(['git', '-C', str(llama_src), 'rev-parse', 'HEAD'], text=True).strip()
    assert llama_revision == LLAMA_PIN, llama_revision
assert llama_revision is not None, f'Cannot verify llama.cpp revision at {llama_src}'
cache = (build_dir / 'CMakeCache.txt').read_text().splitlines()
def cache_value(key, default=None):
    prefix = key + ':'
    for line in cache:
        if line.startswith(prefix):
            return line.split('=', 1)[1]
    if default is not None:
        return default
    raise AssertionError(f'Missing CMake cache value {key}')
android_platform = cache_value('ANDROID_PLATFORM', 'android-28')
assert android_platform == 'android-28', android_platform
assert cache_value('ANDROID_STL') == 'c++_shared'
assert cache_value('HEARTH_REPO_DIR') == str(root)

sources = load_sources()
source_digest = source_set_digest(sources)
binaries = []
metas = {
    'libhearth_whisper_hexagon.so': ('plugin', 'Hexagon NPU plugin exposing hearth_whisper_hexagon_api_v1'),
    'libggml.so': ('ggml', 'GGML shared dispatcher dependency'),
    'libggml-base.so': ('ggml', 'GGML base shared dependency'),
    'libggml-cpu.so': ('ggml', 'GGML CPU fallback shared dependency'),
    'libggml-hexagon.so': ('ggml', 'GGML Hexagon/HTP backend shared dependency'),
}
for name in android_names:
    role, note = metas[name]
    path = target_dir / name
    binaries.append({'name': name, 'file': name, 'abi': ABI, 'bytes': path.stat().st_size,
                     'sha256': sha(path), 'sourceSetSha256': source_digest,
                     'role': role, 'note': note})
# HTP skeletons are DSP ELFs not loadable by the Android linker; hashes and role are explicit.
for arch in HTP_ARCHS:
    item = dsp_skeletons[arch]
    binaries.append({'name': item['name'], 'file': item['file'], 'abi': ABI,
                     'bytes': item['bytes'], 'sha256': item['sha256'],
                     'sourceSetSha256': source_digest,
                     'role': 'htp-skeleton',
                     'note': f"Hexagon {arch} FastRPC DSP skeleton loaded by libggml-hexagon.so via its file URI when the device HTP arch is {int(arch[1:])}; never link with the Android linker"})

licenses = root / 'common-jni/src/main/assets/licenses/whisper-hexagon'
licenses.mkdir(parents=True, exist_ok=True)
shutil.copy2(root / 'common-jni/src/main/cpp/whisper/upstream/LICENSE', licenses / 'whisper-LICENSE')
shutil.copy2(llama_src / 'LICENSE', licenses / 'llama.cpp-LICENSE')
for patch_name in ('0001-hexagon-fa-m1-hvx.patch', '0002-hexagon-release-session.patch'):
    shutil.copy2(root / 'scripts/whisper/hexagon/patches' / patch_name, licenses / patch_name)
shutil.copy2(root / 'scripts/speech/patches/ggml-1.2.0-transcribe-compat.patch',
             licenses / 'ggml-1.2.0-transcribe-compat.patch')
shutil.copy2(root / 'scripts/speech/patches/ggml-hexagon-htp-prefix-map.patch',
             licenses / 'ggml-hexagon-htp-prefix-map.patch')

record = {
    'abi': ABI,
    'apiVersion': 1,
    'ndk': revision,
    'androidPlatform': android_platform,
    'androidStl': cache_value('ANDROID_STL'),
    'llamaRevision': llama_revision,
    'hexagonSdk': '6.7.0.0',
    'hexagonTools': '21.0.04',
    'toolchainImage': 'ghcr.io/snapdragon-toolchain/arm64-android:v0.8',
    'toolchainImageManifestAmd64': 'sha256:89a351c9e41e5ee1e227a76e42f3f2f20f997fe63fad861cc4c167319a5a1d5c',
    'sourceSetSha256': source_digest,
    'sources': sources,
    'binaries': binaries,
    'htpArchitectures': list(HTP_ARCHS),
    'dspSkeleton': dsp_skeletons['v69'],
    'dspSkeletons': dsp_skeletons,
    'selection': 'AUTO tries Hexagon NPU -> Vulkan -> CPU on ARM64; missing library, failed initialization or failed inference falls back; explicit npu/vulkan/cpu keep force semantics; test-only HEARTH_WHISPER_ACCELERATION env or debug.hearth.whisper_acceleration property overrides.',
    'coexistence': 'One shared libggml*.so family (llama.cpp Hexagon tree with transcribe compat + session-release patches) is linked by both Whisper Hexagon and Cohere NPU, so one ggml-hexagon registry and one HTP session/VTCM exist per process; the HTP session is released when the last HTP backend is freed. Loaded RTLD_LOCAL; plugin exports only hearth_whisper_hexagon_api_v1; libggml*.so have unique SONAMEs and are never linked by the statically linked Vulkan DSO.',
}
(licenses / 'runtime-build.json').write_text(json.dumps(record, indent=2) + '\n')
update_checksums(lib_root)
print('staged', target_dir)
for item in binaries:
    print(f"  {item['name']}: {item['bytes']} bytes sha256={item['sha256']}")
