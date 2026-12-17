from pathlib import Path

import pytest

from twinlitho_hackathon.reference_inputs import SHA256, locate_checkout, verified_inputs


@pytest.mark.parametrize("input_name", SHA256)
def test_pinned_inputs_accept_crlf_and_reject_changed_content(tmp_path, input_name):
    upstream = locate_checkout()
    for filename in SHA256:
        destination = tmp_path / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        normalized = (upstream / filename).read_bytes().replace(b"\r\n", b"\n")
        destination.write_bytes(normalized.replace(b"\n", b"\r\n"))
    assert set(verified_inputs(tmp_path)) == SHA256.keys()

    changed = tmp_path / input_name
    changed.write_bytes(changed.read_bytes() + b"\nmutation")
    with pytest.raises(ValueError, match=Path(input_name).name.replace(".", r"\.")):
        verified_inputs(tmp_path)
