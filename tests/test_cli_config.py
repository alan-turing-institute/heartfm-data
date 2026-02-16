import sys
from pathlib import Path

import heartfm_data.cli as cli


def test_mnms_config_overrides(tmp_path, monkeypatch):
    config_path = tmp_path / "mnms.yaml"
    config_path.write_text(
        "\n".join(
            [
                "dataset: mnms",
                f"input_root: {tmp_path}/input",
                f"output_root: {tmp_path}/output",
                "csv_path: null",
                "spacing: [1.0, 1.0, 10.0]",
                "no_reorient: false",
                "overwrite: false",
            ]
        )
    )

    called = {}

    def fake_preprocess_mnms(**kwargs):
        called.update(kwargs)

    monkeypatch.setattr(cli, "preprocess_mnms", fake_preprocess_mnms)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "heartfm-data",
            "preprocess",
            "mnms",
            "--config",
            str(config_path),
            "--output",
            str(tmp_path / "override_out"),
        ],
    )

    cli.main()

    assert called["input_root"] == Path(f"{tmp_path}/input")
    assert called["output_root"] == Path(f"{tmp_path}/override_out")
    assert called["spacing"] == (1.0, 1.0, 10.0)
    assert called["reorient"] is True
    assert called["overwrite"] is False
