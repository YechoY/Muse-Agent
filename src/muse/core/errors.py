"""工具执行错误的分类"""

class ToolError(Exception):
    """工具执行失败的基类"""

class RetryableToolError(ToolError):
    """瞬时故障：超时、限流、连接断开，重试可能成功"""

class InvalidArgumentError(ToolError):
    """参数不合法。重试没有意义，要模型改变参数"""

class FatalToolError(ToolError):
    """不可恢复：权限不足、依赖缺失。直接放弃。"""
