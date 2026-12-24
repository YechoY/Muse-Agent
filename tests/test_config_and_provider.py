"""新增测试：配置分层、数据目录、通用 API 供应商、知识库管理。"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from muse.config import ENV_OVERRIDES, load_config
from muse.providers.api_provider import ApiProvider, ApiProviderError


@pytest.fixture
def workdir():
    """在项目 tests 目录下建临时目录（一些沙箱环境下 pytest 自带 tmp_path 根目录不可读）。"""
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / uuid.uuid4().hex
    tmp.mkdir()
    try:
        yield tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


YAML_TEXT = """
llm: {base_url: "http://x/v1", model: "m", timeout_seconds: 3}
agent: {max_tokens: 10, max_run_seconds: 5, max_steps: 2, max_turns: 3, max_tool_chars: 100,
        max_retries: 0, tool_timeout_seconds: 1.5, compress_input_chars: 200}
plugins:
  enabled: true
  dirs: [plugins]
rag:
  chroma_dir: data/rag/chroma
  default_collection: kb
  candidate_k: 10
  top_n: 3
  rrf_k: 60
  chunk_size: 100
  chunk_overlap: 10
  embedding_batch_size: 4
  embedding: {provider: cloud, base_url: "http://e/v1", model: emb, http_timeout_seconds: 5,
              ollama: {url: "http://127.0.0.1:11434", model: "qwen"}}
  rerank: {provider: cloud, base_url: "http://r", model: rm, local_model: lm}
paths: {data_dir: data, workspace: data/workspace}
"""


def test_yaml_loads_and_validates(workdir: Path):
    p = workdir / "muse.yaml"
    p.write_text(YAML_TEXT, encoding="utf-8")
    cfg = load_config(p)
    assert cfg.rag.default_collection == "kb"
    assert cfg.rag.embedding.model == "emb"
    assert cfg.agent.tool_timeout_seconds == 1.5


def test_yaml_validation_reports_missing_field(workdir: Path):
    p = workdir / "bad.yaml"
    p.write_text("llm: {base_url: x}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="配置文件校验失败"):
        load_config(p)


def test_llm_client_uses_configured_timeout(workdir: Path):
    import importlib

    import muse.config as c
    import muse.llm as llm

    p = workdir / "muse.yaml"
    p.write_text(YAML_TEXT, encoding="utf-8")
    c.reload_config(p)
    try:
        llm = importlib.reload(llm)
        assert c.LLM_TIMEOUT == 3.0
        assert llm.client.timeout == c.LLM_TIMEOUT
    finally:
        c.reload_config(c.DEFAULT_CONFIG_FILE)
        importlib.reload(llm)


def test_env_override_applies_to_yaml(monkeypatch: pytest.MonkeyPatch):
    # 用真实配置加载后，环境变量应覆盖 YAML 值
    import muse.config as c

    monkeypatch.setenv("RAG_TOP_N", "9")
    cfg = c.load_config()
    assert cfg.rag.top_n == 9
    assert ("rag", "top_n") in ENV_OVERRIDES
    c.reload_config()


def test_memory_nested_config_loads_and_reload_refreshes_export(workdir: Path):
    import muse.config as c

    p = workdir / "memory.yaml"
    p.write_text(
        YAML_TEXT
        + """
memory:
  top_k: 11
  context_max_chars: 1800
  recall:
    pinned_min_importance: 3
    activation:
      recency_tau_days: 45
    ranking:
      disputed_top_k_cap: 2
  extractor:
    max_content_chars: 700
  worker:
    lease_seconds: 90
    max_jobs: 5
""",
        encoding="utf-8",
    )
    try:
        cfg = c.reload_config(p)
        assert c.CONFIG is cfg
        assert c.MEMORY_TOP_K == 11
        assert c.MEMORY_CONTEXT_MAX_CHARS == 1800
        assert cfg.memory.recall.pinned_min_importance == 3
        assert cfg.memory.recall.activation.recency_tau_days == 45
        assert cfg.memory.recall.ranking.disputed_top_k_cap == 2
        assert cfg.memory.extractor.max_content_chars == 700
        assert cfg.memory.worker.lease_seconds == 90
        assert cfg.memory.worker.max_jobs == 5
    finally:
        c.reload_config(c.DEFAULT_CONFIG_FILE)


def test_memory_nested_config_rejects_invalid_worker_lease(workdir: Path):
    p = workdir / "bad-memory.yaml"
    p.write_text(
        YAML_TEXT + "\nmemory:\n  worker:\n    lease_seconds: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="配置文件校验失败"):
        load_config(p)


def test_memory_recall_quota_and_disclosure_env_overrides(monkeypatch: pytest.MonkeyPatch):
    import muse.config as c

    monkeypatch.setenv("MEMORY_RECALL_QUOTA_ENABLED", "true")
    monkeypatch.setenv("MEMORY_RECALL_QUOTA_FACT", "1")
    monkeypatch.setenv("MEMORY_RECALL_QUOTA_PER_SUBJECT_CAP", "2")
    monkeypatch.setenv("MEMORY_RECALL_DISCLOSURE_ENABLED", "false")
    monkeypatch.setenv("MEMORY_RECALL_DISCLOSURE_MAX_CHARS", "64")
    cfg = c.load_config(c.DEFAULT_CONFIG_FILE)
    quota = cfg.memory.recall.quota
    assert quota.enabled is True
    assert quota.kind_caps["fact"] == 1
    assert quota.per_subject_cap == 2
    assert cfg.memory.recall.disclosure.enabled is False
    assert cfg.memory.recall.disclosure.content_max_chars == 64


def test_runtime_dirs_live_under_data():
    import muse.config as c
    from muse.core.memory import MEMORY_FILE
    from muse.core.session import SESSION_DIR
    from muse.core.trace import TRACE_DIR

    data = Path(c.DATA_DIR)
    assert MEMORY_FILE.parent.parent == data
    assert Path(SESSION_DIR).parent == data
    assert Path(TRACE_DIR).parent == data
    assert Path(c.WORKSPACE_DIR).is_relative_to(data)


def test_api_provider_builds_urls_without_weather_concept():
    p = ApiProvider(base_url="https://provider.example/", timeout=3)
    assert p.build_url("/api/weather/index.php", {"city": "成都", "days": 1}) == (
        "https://provider.example/api/weather/index.php?city=%E6%88%90%E9%83%BD&days=1"
    )
    assert p.build_url("https://other.example/x") == "https://other.example/x"
    assert p.build_url("/api/stocks/quote", {"symbol": "600519"}) == (
        "https://provider.example/api/stocks/quote?symbol=600519"
    )
    assert p.timeout == 3


def test_api_provider_http_error_carries_status(monkeypatch: pytest.MonkeyPatch):
    import io
    import urllib.error

    def fake_urlopen(req, timeout=10):
        raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b"busy"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    p = ApiProvider(base_url="https://provider.example", timeout=1)
    with pytest.raises(ApiProviderError) as ei:
        p.get_json("/api/weather/index.php", {"city": "x"})
    assert ei.value.status == 503


def test_ingest_section_metadata_and_cli_parser():
    from muse.rag.ingest import build_parser, chunk_document, split_chapters

    text = "封面\n第一章 起\n正文A\n第二章 承\n正文B\n"
    chapters = split_chapters(text, r"第[0-9一二三四五六七八九十百]+章.*")
    assert [c[0] for c in chapters] == ["第一章 起", "第二章 承"]
    chunks = chunk_document(text, chunk_size=100, overlap=10,
                            section_regex=r"第[0-9一二三四五六七八九十百]+章.*")
    assert {c.section for c in chunks} == {"第一章 起", "第二章 承"}
    assert all(c.char_start >= 0 for c in chunks)

    args = build_parser().parse_args(["--file", "a.txt", "--collection", "kb", "--replace"])
    assert args.file == ["a.txt"] and args.collection == "kb" and args.replace
