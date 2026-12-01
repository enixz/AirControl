import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from config_manager import ConfigManager
from services.voice_dictation import VoiceDictationService, XAsrSession


def test_stream_finalizes_only_unread_audio_and_ignores_late_partials(tmp_path):
    service = VoiceDictationService({"dictation_model_dir": str(tmp_path / "x-asr")})
    rec = service._recognizer = Mock()
    rec.is_ready.side_effect = (True, False, True, False)
    rec.get_result.side_effect = ("你 好", "你 好 ， 世 界 用 Python and R")
    session = XAsrSession(service)
    samples = np.arange(8, dtype=np.float32)
    assert session.decode(samples[:5], 16000) == "你好"
    assert session.decode(samples, 16000, final=True) == "你好，世界用 Python and R"
    assert session.decode(samples[5:], 16000, start=5) == ""
    stream = rec.create_stream.return_value
    chunks = [call.args[1] for call in stream.accept_waveform.call_args_list]
    np.testing.assert_equal(np.concatenate(chunks[:2]), samples)
    assert np.count_nonzero(chunks[2]) == 0
    stream.input_finished.assert_called_once()
    rec.create_stream.assert_called_once()


def test_partial_model_is_unavailable(tmp_path):
    model = tmp_path / "x-asr"
    model.mkdir()
    (model / "tokens.txt").touch()
    (model / "encoder.int8.onnx").touch()
    service = VoiceDictationService({"dictation_model_dir": str(model)})
    assert service.streaming
    assert not service.is_available()

def test_upgrade_preserves_custom_model_selection(tmp_path):
    config_file = tmp_path / "config.json"
    for directory, language, expected in (
        ("models/sense-voice", "auto", "models/x-asr"),
        ("models/sense-voice", "ja", "models/sense-voice"),
        ("models/custom", "auto", "models/custom"),
    ):
        config_file.write_text(json.dumps({
            "dictation_model_dir": directory, "dictation_language": language,
        }), encoding="utf8")
        assert ConfigManager(str(config_file)).get("dictation_model_dir") == expected
