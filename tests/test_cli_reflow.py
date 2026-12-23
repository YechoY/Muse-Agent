"""resize 重排修复的确定性测试：不依赖真实终端，只验证重折行计算与钩子顺序。"""

from __future__ import annotations

from types import SimpleNamespace

from muse.app.chat import _install_reflow_resize_handler, _reflowed_cursor_rows


def _cell(char: str = " ", style: str = ""):
    return SimpleNamespace(char=char, style=style)


def _screen(rows: dict[int, dict[int, object]], height: int):
    return SimpleNamespace(data_buffer=rows, height=height)


def _filled_row(text: str) -> dict[int, object]:
    return {x: _cell(char) for x, char in enumerate(text)}


class _Cursor:
    def __init__(self, x: int, y: int) -> None:
        self.x = x
        self.y = y

    def _replace(self, **changes):
        return _Cursor(changes.get("x", self.x), changes.get("y", self.y))


def _size(columns: int, rows: int = 24):
    return SimpleNamespace(columns=columns, rows=rows)


def test_reflowed_cursor_rows_counts_wrapped_old_lines_and_wrapped_cursor_column():
    screen = _screen(
        {
            0: _filled_row("A" * 80),
            1: _filled_row("B" * 80),
        },
        height=3,
    )

    # 在 40 列下，光标上方的两行各重折成两行。
    assert _reflowed_cursor_rows(screen, {}, (0, 2), 40) == 4
    # 光标在自己的行上也可能因旧列宽换到下一行。
    assert _reflowed_cursor_rows(screen, {}, (41, 0), 40) == 1


def test_reflowed_cursor_rows_ignores_unstyled_trailing_spaces_but_counts_styled_spaces():
    unstyled_tail = _filled_row("A" * 40 + " " * 40)
    screen = _screen({0: unstyled_tail}, height=2)
    # 无样式空格不会写到终端，不能按 80 列算成两行。
    assert _reflowed_cursor_rows(screen, {}, (0, 1), 40) == 1

    styled_spaces = {79: _cell(" ", "selected")}
    screen = _screen({0: styled_spaces}, height=2)
    assert _reflowed_cursor_rows(screen, {"selected": True}, (0, 1), 40) == 2
    assert _reflowed_cursor_rows(screen, {}, (0, 1), 40) == 1


def test_install_reflow_resize_handler_adjusts_cursor_before_original_and_is_idempotent():
    renderer = SimpleNamespace(
        _last_size=_size(80),
        _last_screen=_screen(
            {0: _filled_row("A" * 80), 1: _filled_row("B" * 80)},
            height=3,
        ),
        full_screen=False,
        _cursor_pos=_Cursor(0, 2),
        _style_string_has_style={},
    )
    output = SimpleNamespace(get_size=lambda: _size(40))
    seen_by_original: list[int] = []
    def original_on_resize() -> None:
        seen_by_original.append(renderer._cursor_pos.y)
        renderer._last_size = output.get_size()

    app = SimpleNamespace(
        renderer=renderer,
        output=output,
        _on_resize=original_on_resize,
    )

    _install_reflow_resize_handler(app)
    app._on_resize()
    assert seen_by_original == [4]
    assert renderer._cursor_pos.y == 4

    # 重复安装不能把钩子套两层，否则原逻辑会被调用多次。
    _install_reflow_resize_handler(app)
    app._on_resize()
    assert seen_by_original == [4, 4]


def test_install_reflow_resize_handler_skips_fullscreen_and_survives_probe_error():
    renderer = SimpleNamespace(
        _last_size=_size(80),
        _last_screen=_screen({0: _filled_row("A" * 80)}, height=2),
        full_screen=True,
        _cursor_pos=_Cursor(0, 1),
        _style_string_has_style={},
    )
    calls: list[int] = []
    app = SimpleNamespace(
        renderer=renderer,
        output=SimpleNamespace(get_size=lambda: _size(40)),
        _on_resize=lambda: calls.append(renderer._cursor_pos.y),
    )
    _install_reflow_resize_handler(app)

    app._on_resize()
    assert calls == [1]  # 全屏模式交给 prompt_toolkit 自己的 erase 逻辑

    renderer.full_screen = False
    app.output = SimpleNamespace(
        get_size=lambda: (_ for _ in ()).throw(RuntimeError("size probe failed"))
    )
    app._on_resize()
    assert calls == [1, 1]  # 探测失败也必须继续调用原逻辑
