# 文档导航

- [README](../README.md)：项目简介、快速开始、实测速览。
- [USAGE](USAGE.md)：运行、配置、RAG、插件/MCP、主动任务与记忆命令。
- [eval](eval.md)：评测集、指标、复现命令。
- [MEMORY_DESIGN](MEMORY_DESIGN.md)：记忆 v4 的当前实现与数据模型。

## 维护约定

- 当前行为以 `MEMORY_DESIGN.md`、`config/muse.yaml` 和代码为准。
- 操作说明集中在 `USAGE.md`，评测数字集中在 `eval.md`；README 只放入口和摘要。
- 修改测试数量时，同步更新 README 与 `eval.md` 中的总数。
- 设计草稿与调研资料只保存在本地，不纳入仓库；`reports/`、`data/` 也是本地数据目录。
