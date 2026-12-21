"""Run from the repository root with the directory of signed figure inputs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


OUT = Path("target/native")


class Comparator(unittest.TestCase):
    def reject(self, data):
        with tempfile.NamedTemporaryFile(dir=OUT) as file:
            file.write(data)
            file.flush()
            result = subprocess.run([OUT / "native", file.name], capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, b"")

    def check_batch(self, level, pk, sig):
        path = fixtures / f"fig-{level}-256.bin"
        output = subprocess.check_output([OUT / "native", path])
        self.assertEqual(len(output.splitlines()), 1)
        result = json.loads(output)
        ns = result.pop("verify_ns")
        self.assertIs(type(ns), int)
        self.assertGreater(ns, 0)
        self.assertEqual(result, {"records": 256, "parameter_set": f"ML-DSA-{level}",
                                  "verified": True})
        self.assertIs(result["verified"], True)
        print(output.decode().strip())

        data = path.read_bytes()
        self.assertEqual(data[:20], b"DOVETAIL-SIGNED\0\x01\0\0\0")
        self.assertEqual(data[28:48], b"DOVETAIL-PUBLIC\0\x01\0\x01\0")
        signatures = len(data) - 256 * sig
        for offset in (0, 15, 16, 18, 20, 24, 28, 43, 44, 46, 48, 49, 52, 56 + pk + 3,
                       signatures - 4, signatures, signatures + 128 * sig,
                       signatures + 255 * sig):
            with self.subTest(offset=offset):
                changed = bytearray(data)
                changed[offset] ^= 1
                self.reject(changed)
        self.reject(data[:-1])
        self.reject(data + b"\0")

        # Repeat a complete valid key, message and signature. Only uniqueness fails.
        length = int.from_bytes(data[56 + pk:60 + pk], "little")
        width = pk + 4 + length
        self.assertEqual(signatures - 4, 56 + 256 * width)
        repeated = bytearray(data)
        repeated[56 + 255 * width:signatures - 4] = data[56:56 + width]
        repeated[-sig:] = data[signatures:signatures + sig]
        self.reject(repeated)

    def test_figures(self):
        for args in [(44, 1312, 2420), (65, 1952, 3309), (87, 2592, 4627)]:
            with self.subTest(level=args[0]):
                self.check_batch(*args)


if __name__ == "__main__":
    fixtures = Path(sys.argv.pop(1))
    unittest.main()
