import sys
from pathlib import Path
import io
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import prepare_la as la


def test_protocol_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(la, "ROOT", tmp_path)
    data = io.BytesIO()
    sf.write(data, np.zeros(16000), 16000, format="FLAC")
    with ZipFile(tmp_path/"test.zip", "w") as z:
        z.writestr("LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
                   "LA_0079 LA_T_1234567 - A01 spoof\n")
        z.writestr("LA/ASVspoof2019_LA_train/flac/LA_T_1234567.flac", data.getvalue())
        job, = la.tasks(z, "train", set(), {})
        row = la.inspect(job)
        assert row[5:7] == ["spoof", 1] and row[-1] == 1
        with pytest.raises(ValueError):
            la.tasks(z, "train", set(), {"LA_0079": "dev"})
        with pytest.raises(ValueError):
            la.tasks(z, "train", {"LA_T_1234567"}, {})
