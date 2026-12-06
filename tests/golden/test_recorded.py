import json

from . import cases


def test_recorded_outputs_match_their_manifest_hashes(recorded):
    manifest = json.loads(cases.MANIFEST.read_text())
    assert sorted(recorded) == sorted(manifest["outputs"])
    for name, value in recorded.items():
        assert cases.digest(value) == manifest["outputs"][name]["sha256"], name
