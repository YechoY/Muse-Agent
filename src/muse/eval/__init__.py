"""评测包：`python -m muse.eval.rag / .memory / .run` 共用。

评测必须在独立工作区里跑，不能碰 `data/workspace`（那是 Agent 的真实文件目录）。
在导入 `muse.config` 之前设置默认值，正常调用会自动落到 `data/eval_workspace`；
确实要换目录时，显式设置 `MUSE_WORKSPACE` 覆盖即可。
"""

import os

os.environ.setdefault("MUSE_WORKSPACE", "data/eval_workspace")