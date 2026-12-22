import hashlib
import json
import struct
import unittest
from pathlib import Path
from native_abis import ABIS, ELF_IDENTITY, source_set_digest, verify_elf
from htp_skeletons import HTP_ARCHS, dsp_skeleton_name

ROOT = Path(__file__).resolve().parent.parent

class NativeAbiTest(unittest.TestCase):
    def test_source_snapshot_ignores_order_but_not_changed_sources(self):
        original = {"adapter.cpp": "a" * 64, "recipe.sh": "b" * 64}
        self.assertEqual(source_set_digest(original), source_set_digest(dict(reversed(list(original.items())))))
        self.assertNotEqual(source_set_digest(original), source_set_digest({**original, "recipe.sh": "c" * 64}))
        self.assertNotEqual(source_set_digest(original), source_set_digest({"other.cpp": "a" * 64, "recipe.sh": "b" * 64}))
    def header(self, abi):
        width, machine = ELF_IDENTITY[abi]
        data = bytearray(64)
        data[:4] = b"\x7fELF"
        data[4:7] = bytes((width, 1, 1))
        struct.pack_into("<HH", data, 16, 3, machine)
        return data
    def test_all_four_accept_only_their_own_shared_machine_and_width(self):
        for expected in ABIS:
            verify_elf(expected, self.header(expected))
            for actual in ABIS:
                if actual != expected:
                    with self.assertRaises(ValueError): verify_elf(expected, self.header(actual))
    def test_corruption_and_executables_are_rejected(self):
        for abi in ABIS:
            for position, value in ((0, 0), (4, 0), (5, 2), (16, 2), (18, 0)):
                data = self.header(abi); data[position] = value
                with self.assertRaises(ValueError): verify_elf(abi, data)
            with self.assertRaises(ValueError): verify_elf(abi, self.header(abi)[:30])


class HtpSkeletonManifestTest(unittest.TestCase):
    def test_supported_arch_list_and_scripts_packaging_cover_every_skeleton(self):
        self.assertEqual(HTP_ARCHS, ("v69", "v73", "v75", "v79", "v81", "v85"))
        for rel in ("scripts/whisper/hexagon/build-runtime.sh",
                    "scripts/speech/build-expansion-runtimes.sh"):
            text = (ROOT / rel).read_text()
            for arch in HTP_ARCHS:
                self.assertIn(arch, text, f"{rel} is missing {arch}")
        for rel in ("scripts/whisper/hexagon/stage-runtime.py",
                    "scripts/speech/stage-expansion-runtimes.py",
                    "scripts/verify-release.py"):
            self.assertIn("HTP_ARCHS", (ROOT / rel).read_text(), f"{rel} must use the shared HTP_ARCHS list")
        for arch in HTP_ARCHS:
            self.assertIn(arch, (ROOT / "scripts/htp_skeletons.py").read_text())
        packaging = (ROOT / "app/build.gradle.kts").read_text()
        for arch in HTP_ARCHS:
            self.assertIn(f'"**/{dsp_skeleton_name(arch)}"', packaging)

    def test_whisper_and_expansion_manifests_agree_on_all_skeletons(self):
        whisper = json.loads((ROOT / "common-jni/src/main/assets/licenses/whisper-hexagon/runtime-build.json").read_text())
        expansion = json.loads((ROOT / "common-jni/src/main/assets/licenses/speech-expansion/runtime-build.json").read_text())
        self.assertEqual(whisper["htpArchitectures"], list(HTP_ARCHS))
        self.assertEqual(expansion["htpArchitectures"], list(HTP_ARCHS))
        self.assertEqual(whisper["dspSkeletons"], expansion["dspSkeletons"])
        self.assertEqual(whisper["dspSkeleton"], whisper["dspSkeletons"]["v69"])
        self.assertEqual(expansion["dspSkeleton"], expansion["dspSkeletons"]["v69"])
        self.assertEqual(set(whisper["dspSkeletons"]), set(HTP_ARCHS))
        self.assertEqual(set(expansion["dspSkeletons"]), set(HTP_ARCHS))
        self.assertEqual({item["name"] for item in whisper["binaries"] if item["role"] == "htp-skeleton"},
                         {dsp_skeleton_name(arch) for arch in HTP_ARCHS})
        for arch, item in whisper["dspSkeletons"].items():
            name = dsp_skeleton_name(arch)
            self.assertEqual((item["arch"], item["name"], item["file"], item["abi"], item["machine"]),
                             (arch, name, name, "arm64-v8a", 164))
            data = (ROOT / "common-jni/src/main/jniLibs" / "arm64-v8a" / name).read_bytes()
            self.assertEqual(len(data), item["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])
            self.assertEqual((data[4], data[5], data[:4]), (1, 1, b"\x7fELF"))
            self.assertEqual(struct.unpack_from("<HH", data, 16), (3, 164))

    def test_staged_skeleton_set_has_no_missing_or_extra_arch(self):
        abi_dir = ROOT / "common-jni/src/main/jniLibs" / "arm64-v8a"
        staged = {path.name for path in abi_dir.glob("libggml-htp-v*.so")}
        self.assertEqual(staged, {dsp_skeleton_name(arch) for arch in HTP_ARCHS})
        for arch in HTP_ARCHS:
            self.assertTrue((abi_dir / dsp_skeleton_name(arch)).is_file())


if __name__ == "__main__": unittest.main()
