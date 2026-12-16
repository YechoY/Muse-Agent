"""通用外部 API 适配层（与具体业务能力无关）。

插件负责「能力」（base_url、endpoint、参数、响应格式化、密钥变量名），
这里只负责底层的「发请求」：拼 URL、带 Key、解析 JSON、错误分类。
本模块不读任何全局配置/环境变量，所有参数由调用方显式传入：

    provider = ApiProvider(base_url="https://api.example.com", api_key=key, timeout=5)
    data = provider.get_json("/api/weather/index.php", {"city": "成都"})
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

class ApiProviderError(Exception):
    """供应商返回非 2xx；status 是 HTTP 状态码，body 是响应文本片段"""

    def __init__(self, status: int, body: str = ""):
        self.status = status
        self.body = body
        super().__init__(f"API provider 返回 HTTP {status}")


class ApiProvider:
    """一个多能力 API 供应商的客户端（不带业务语义）。"""

    def __init__(self, base_url: str = "", api_key: str = "", timeout: float = 10.0):
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.timeout = timeout

    def build_url(self, endpoint: str, params: dict[str, Any] | None = None) -> str:
        """拼出完整 URL：endpoint 可以是相对路径（/api/xxx）或完整 URL。"""
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            url = endpoint
        else:
            path = endpoint if endpoint.startswith("/") else f"/{endpoint}"
            url = f"{self.base_url}{path}"
        if params:
            query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if query:
                url = f"{url}{'&' if '?' in url else '?'}{query}"
        return url

    def get_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
        user_agent: str = "Muse-Provider/0.1",
    ) -> dict[str, Any]:
        """GET 一个 endpoint 并解析 JSON；网络/HTTP 错误按异常向上抛，由业务工具分类。"""
        url = self.build_url(endpoint, params)
        headers = {"User-Agent": user_agent}
        if self.api_key:
            # 兼容字段保留；该供应商目前只在 query 里验证，不强制需求
            headers["X-Api-Key"] = self.api_key
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            raise ApiProviderError(exc.code, exc.read().decode("utf-8", "replace")[:300]) from exc
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise ConnectionError(str(getattr(exc, "reason", exc))) from exc


__all__ = ["ApiProvider", "ApiProviderError"]
