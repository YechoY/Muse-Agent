"""天气插件：只通过宿主给的 ctx 注册工具。

配置全在本插件目录：plugin.yaml 的 settings（base_url / endpoint / source /
timeout_seconds / api_key_env）。密钥不写进 YAML：从环境变量读，变量名由
api_key_env 指定。密钥可放 plugins/weather/.env（不进版本库）或部署平台的环境变量；
已存在的进程环境变量优先。
"""

import os
from typing import Any

from dotenv import load_dotenv

from muse.core.errors import FatalToolError, InvalidArgumentError, RetryableToolError
from muse.providers.api_provider import ApiProvider, ApiProviderError


# 接口返回的天气枚举 → 中文说法，查不到就原样返回
_WEATHER_TEXT = {
    "CLEAR_DAY": "晴",
    "CLEAR_NIGHT": "晴",
    "PARTLY_CLOUDY_DAY": "多云",
    "PARTLY_CLOUDY_NIGHT": "多云",
    "CLOUDY": "阴",
    "LIGHT_HAZE": "轻度霾",
    "MODERATE_HAZE": "中度霾",
    "HEAVY_HAZE": "重度霾",
    "LIGHT_RAIN": "小雨",
    "MODERATE_RAIN": "中雨",
    "HEAVY_RAIN": "大雨",
    "STORM_RAIN": "暴雨",
    "FOG": "雾",
    "LIGHT_SNOW": "小雪",
    "MODERATE_SNOW": "中雪",
    "HEAVY_SNOW": "大雪",
    "STORM_SNOW": "暴雪",
    "DUST": "浮尘",
    "SAND": "沙尘",
    "WIND": "大风",
}


def _weather_text(value: Any) -> str:
    return _WEATHER_TEXT.get(str(value), str(value))


def _location_name(location: dict[str, Any]) -> str:
    """不同数据源的位置字段不一样：有的给 name，有的拆成 country/province/city"""
    if location.get("name"):
        return str(location["name"])
    if location.get("full_name"):
        return str(location["full_name"])
    parts = [location.get(k) for k in ("country", "province", "city")]
    return " ".join(str(p) for p in parts if p)


def _format(data: dict[str, Any]) -> str:
    """把 JSON 整理成给模型看的短文本，不要把整坨 JSON 塞进上下文

    默认源（不传 type）和 moji 源的字段名不完全一样，这里两边都兼容：
    - 默认源：current.weather 是英文枚举，forecast 每天有 date + weather + 风速/降水
    - moji 源：current.weather 已是中文，forecast 是 day_weather/night_weather，没有日期
    """
    location = data.get("location") or {}
    loc_name = _location_name(location)
    head = f"城市：{data.get('city', '?')}"
    if loc_name:
        head += f"（{loc_name}）"
    lines = [head]

    current = data.get("current") or {}
    cur: list[str] = []
    if current.get("weather"):
        cur.append(f"天气{_weather_text(current['weather'])}")
    if current.get("temperature") is not None:
        cur.append(f"气温 {current['temperature']}℃")
    if current.get("feels_like") is not None:
        cur.append(f"体感 {current['feels_like']}℃")
    if current.get("humidity") is not None:
        cur.append(f"湿度 {current['humidity']}%")
    if current.get("wind_direction") is not None:
        wind = str(current["wind_direction"])
        if current.get("wind_level") is not None:
            wind += f" {current['wind_level']}"
        elif current.get("wind_speed") is not None:
            wind += f" {current['wind_speed']}m/s"
        cur.append(f"风：{wind}")
    elif current.get("wind_speed") is not None:
        cur.append(f"风速 {current['wind_speed']}m/s")
    if current.get("visibility") is not None:
        cur.append(f"能见度 {current['visibility']}km")
    air = current.get("air_quality") or {}
    if air.get("description"):
        extra = []
        if air.get("aqi") is not None:
            extra.append(f"AQI {air['aqi']}")
        if air.get("pm25") is not None:
            extra.append(f"PM2.5 {air['pm25']}")
        cur.append(
            f"空气质量 {air['description']}" + (f"（{'，'.join(extra)}）" if extra else "")
        )
    life = current.get("life_index") or {}
    if life.get("ultraviolet"):
        cur.append(f"紫外线 {life['ultraviolet']}")
    if life.get("comfort"):
        cur.append(f"舒适度 {life['comfort']}")
    if cur:
        lines.append("当前：" + "，".join(cur))

    for index, day in enumerate(data.get("forecast") or [], start=1):
        date = str(day.get("date") or "").strip()[:10]
        label = date or f"第{index}天"
        bits: list[str] = []
        if day.get("weather") is not None:
            bits.append(_weather_text(day["weather"]))
        else:
            day_w, night_w = day.get("day_weather"), day.get("night_weather")
            if day_w and night_w and day_w != night_w:
                bits.append(f"白天{day_w}，夜间{night_w}")
            elif day_w or night_w:
                bits.append(str(day_w or night_w))
        high, low = day.get("max_temp"), day.get("min_temp")
        if high is not None and low is not None:
            bits.append(f"{low}~{high}℃")
        elif high is not None:
            bits.append(f"最高 {high}℃")
        elif low is not None:
            bits.append(f"最低 {low}℃")
        if day.get("wind_direction") is not None or day.get("wind_level") is not None:
            bits.append(
                "，".join(
                    str(x) for x in (day.get("wind_direction"), day.get("wind_level")) if x
                )
            )
        if day.get("precipitation") is not None:
            bits.append(f"降水 {day['precipitation']}mm")
        if bits:
            lines.append(f"{label}：" + "，".join(bits))

    summary = data.get("summary") or {}
    if summary.get("key_point"):
        lines.append("提示：" + str(summary["key_point"]))
    if summary.get("hourly_description"):
        lines.append("逐小时：" + str(summary["hourly_description"]))

    return "\n".join(lines)


def register(ctx) -> None:
    """由宿主在插件加载时调用：从 ctx.settings 读本插件配置并注册 get_weather。"""
    base_url = str(ctx.settings.get("base_url") or "")
    endpoint = str(ctx.settings.get("endpoint") or "/api/weather/index.php")
    source = str(ctx.settings.get("source") or "moji")
    timeout = float(ctx.settings.get("timeout_seconds") or 5)
    api_key_env = str(ctx.settings.get("api_key_env") or "WEATHER_API_KEY")

    # 补齐未设置的变量：进程环境（部署平台注入）优先，其次才是插件目录的 .env；
    # 没有 .env 文件也不报错（密钥可选）
    load_dotenv(ctx.directory / ".env", override=False)

    def request(city: str, days: int) -> dict[str, Any]:
        provider = ApiProvider(
            base_url=base_url,
            api_key=os.getenv(api_key_env, ""),
            timeout=timeout,
        )
        try:
            return provider.get_json(endpoint, {"city": city, "days": days, "type": source})
        except ApiProviderError as exc:
            # 5xx 是服务端暂时故障，值得重试；4xx 是请求本身有问题
            if exc.status >= 500:
                raise RetryableToolError(
                    f"天气服务返回 HTTP {exc.status}，可以稍后再试"
                ) from exc
            raise FatalToolError(
                f"天气服务返回 HTTP {exc.status}，请检查接口地址或参数"
            ) from exc
        except ConnectionError as exc:
            raise RetryableToolError(f"连不上天气服务（{exc}），可以稍后再试") from exc

    @ctx.register
    def get_weather(city: str, days: int = 1) -> str:
        """查询某个城市的实时天气和未来几天的预报。city 传城市名（中文或英文，如 北京、Shanghai）；days 是预报天数，取值 1-15，默认 1"""
        city = (city or "").strip()
        if not city:
            raise InvalidArgumentError("city 不能为空，请给出城市名称")
        if not 1 <= days <= 15:
            raise InvalidArgumentError(f"days 必须在 1 到 15 之间，当前是 {days}")

        data = request(city, days)
        return _format(data)
