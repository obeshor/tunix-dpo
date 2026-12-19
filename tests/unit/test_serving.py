"""Unit tests for tunix_dpo.serving export, chat templating, and FastAPI routes."""

from __future__ import annotations

from pathlib import Path

import pytest

from tunix_dpo.serving.engine import VLLMEngine
from tunix_dpo.serving.export import _looks_like_hf_dir
from tunix_dpo.serving.metrics import Metrics
from tunix_dpo.serving.schemas import ChatMessage
from tunix_dpo.serving.server import _render_chat_prompt, make_app


class TestLooksLikeHfDir:
    def test_detects_safetensors(self, tmp_path: Path) -> None:
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        (tmp_path / "model.safetensors").write_bytes(b"0")
        assert _looks_like_hf_dir(tmp_path) is True

    def test_detects_pytorch_bin_without_safetensors(self, tmp_path: Path) -> None:
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        (tmp_path / "pytorch_model.bin").write_bytes(b"0")
        assert _looks_like_hf_dir(tmp_path) is True

    def test_detects_sharded_safetensors_index(self, tmp_path: Path) -> None:
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        (tmp_path / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
        assert _looks_like_hf_dir(tmp_path) is True

    def test_rejects_missing_config_or_weights(self, tmp_path: Path) -> None:
        assert _looks_like_hf_dir(tmp_path) is False
        (tmp_path / "config.json").write_text("{}", encoding="utf-8")
        assert _looks_like_hf_dir(tmp_path) is False


class TestChatPromptTemplate:
    def test_fallback_gemma3_template_includes_bos_and_merges_system(self) -> None:
        msgs = [
            ChatMessage(role="system", content="Be helpful and truthful."),
            ChatMessage(role="user", content="Hello!"),
            ChatMessage(role="assistant", content="Hi there!"),
            ChatMessage(role="user", content="How are you?"),
        ]
        rendered = _render_chat_prompt(msgs, tokenizer=None)
        assert rendered.startswith("<bos>\n<start_of_turn>user\nBe helpful and truthful.\n\nHello!<end_of_turn>")
        assert "<start_of_turn>model\nHi there!<end_of_turn>" in rendered
        assert rendered.endswith("<start_of_turn>model\n")


class TestFastAPIServer:
    def test_endpoints_with_mock_engine(self) -> None:
        pytest.importorskip("fastapi")
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        engine = VLLMEngine(model_path="mock-model")
        metrics = Metrics()
        app = make_app(engine, metrics, model_name="tunix-dpo-gemma-3-1b-it")

        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            comp = client.post("/v1/completions", json={"prompt": "Hello world"})
            assert comp.status_code == 200
            assert comp.json()["object"] == "text_completion"

            comp_stream = client.post(
                "/v1/completions",
                json={"prompt": "Hello world", "stream": True},
            )
            assert comp_stream.status_code == 200
            assert "data: [DONE]" in comp_stream.text

            chat = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hi"}]},
            )
            assert chat.status_code == 200
            assert chat.json()["choices"][0]["message"]["role"] == "assistant"

            chat_stream = client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
            )
            assert chat_stream.status_code == 200
            assert "chat.completion.chunk" in chat_stream.text
            assert "data: [DONE]" in chat_stream.text

            prom = client.get("/metrics")
            assert prom.status_code == 200
            assert "tunix_requests_total 4" in prom.text
