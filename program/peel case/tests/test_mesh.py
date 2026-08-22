from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from KDdd.mesh import read_inp_mesh
from mesh.generate_rough_peel_mesh import build_rough_peel_mesh, generate_mesh


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
FULL_MESH_HASH = "E14922F2B27BE9E36FBAF28A820F0B0C179CB7B52BCF57F9CAADAED5D430FC58"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


class RoughMeshTests(unittest.TestCase):
    def test_smoke_topology_and_medd_parser(self) -> None:
        model = build_rough_peel_mesh(nx=8)
        self.assertEqual(len(model["nodes"]), 90)
        self.assertEqual(len(model["element_sets"]["interface"]), 8)
        self.assertAlmostEqual(float(model["precrack_arc_length"]), 6.098045106903265)
        with tempfile.TemporaryDirectory() as directory:
            path, _ = generate_mesh("smoke", Path(directory), force=True)
            parsed = read_inp_mesh(Path(directory), path.name)
            self.assertEqual(parsed.xy.shape[0], 90)
            self.assertEqual(parsed.element_sets["interface"].size, 8)

    def test_full_generator_reproduces_frozen_mesh_byte_for_byte(self) -> None:
        frozen = PACKAGE_ROOT / "mesh" / "rough2g_c15-45_A5_W5_uniform_L60_a6_tp0p8_nx160.inp"
        self.assertEqual(_sha256(frozen), FULL_MESH_HASH)
        with tempfile.TemporaryDirectory() as directory:
            generated, _ = generate_mesh("full", Path(directory), force=True)
            self.assertEqual(_sha256(generated), FULL_MESH_HASH)


if __name__ == "__main__":
    unittest.main()

