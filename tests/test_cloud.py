"""Check the four cloud contracts with synthetic data, offline."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_transcribe as api


def reply(data, status=200):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(data).encode()
    return response


class CloudTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wav = Path(tmp.name) / "пример.wav"
        self.wav.write_bytes(b"test")
        for method in ("get", "post"):
            mock = patch.object(requests, method)
            setattr(self, method, mock.start())
            self.addCleanup(mock.stop)
        wait = patch.object(api.time, "sleep")
        wait.start()
        self.addCleanup(wait.stop)

    def test_groq_and_openai(self):
        for provider, model, field in (("groq", "whisper-large-v3", "language"),
                                       ("openai", "gpt-transcribe", "languages[]")):
            self.post.return_value = reply({"text": " Тест "})
            self.assertEqual(api.transcribe_single(provider, self.wav, "dummy", "ru"), "Тест")
            args, kw = self.post.call_args
            self.assertEqual(args[0], api.PROVIDERS[provider]["url"])
            self.assertEqual(kw["data"], {"model": model, field: "ru"})
            self.assertEqual(kw["headers"]["Authorization"], "Bearer dummy")
            self.assertEqual(kw["files"]["file"][0], "audio.wav")

    def test_deepgram(self):
        self.post.return_value = reply({"results": {"channels": [
            {"alternatives": [{"transcript": "тест"}]}]}})
        self.assertEqual(api.transcribe_single("deepgram", self.wav, "dummy", "ru"), "тест")
        kw = self.post.call_args.kwargs
        self.assertEqual(kw["headers"]["Authorization"], "Token dummy")
        self.assertEqual(kw["params"]["language"], "ru")
        self.assertEqual(kw["params"]["model"], "nova-2")
        self.post.return_value = reply({"unexpected": "metadata"})
        with self.assertRaises(RuntimeError):
            api.transcribe_single("deepgram", self.wav, "dummy", "ru")

    def test_assemblyai_upload_submit_and_poll(self):
        self.post.side_effect = [reply({"upload_url": "test-audio"}), reply({"id": "job"})]
        self.get.side_effect = [reply({"status": "processing"}), reply({"status": "completed", "text": "тест"})]
        self.assertEqual(api.transcribe_single("assemblyai", self.wav, "dummy", "ru"), "тест")
        upload, submit = self.post.call_args_list
        self.assertEqual(upload.args[0], "https://api.assemblyai.com/v2/upload")
        self.assertEqual(submit.kwargs["headers"]["authorization"], "dummy")
        payload = submit.kwargs["json"]
        self.assertEqual(payload["audio_url"], "test-audio")
        self.assertEqual(payload["language_code"], "ru")
        self.assertEqual(payload["speech_models"], ["assemblyai-stt-3-7", "universal-2"])
        self.assertEqual(self.get.call_args.args[0], "https://api.assemblyai.com/v2/transcript/job")

    @patch.dict(os.environ, {"GROQ_API_KEY": "dummy"})
    @patch.object(api, "get_audio_duration", return_value=650)
    def test_chunk_cleanup_on_error(self, _):
        paths = []
        def split(source, directory, minutes):
            self.assertEqual(minutes, 8)
            paths.extend([directory / "1.wav", directory / "2.wav"])
            for p in paths:
                p.touch()
            return paths
        self.post.side_effect = [reply({"text": "часть"}), reply({"error": "dummy"}, 429)]
        with patch.object(api, "split_audio_chunks", side_effect=split):
            with self.assertRaises(requests.HTTPError) as err:
                api.transcribe_via_api("groq", self.wav, "ru")
        self.assertIn("429", api.api_error(err.exception))
        self.assertFalse(paths[0].parent.exists())

    def test_error_hints_hide_provider_body(self):
        for code in (400, 401, 402, 403, 413, 429, 500):
            msg = api.api_error(requests.HTTPError("secret", response=reply({"key": "secret"}, code)))
            self.assertIn(str(code), msg)
            self.assertNotIn("secret", msg)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "dummy"})
    @patch.object(api, "get_audio_duration", return_value=1)
    def test_no_empty_transcript(self, _):
        self.post.return_value = reply({"text": None})
        with self.assertRaisesRegex(RuntimeError, "не распознал"):
            api.transcribe_via_api("openai", self.wav, "ru")


if __name__ == "__main__":
    unittest.main()
