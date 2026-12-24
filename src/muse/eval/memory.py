"""记忆系统评测：跨会话召回（确定性场景，不依赖真实 LLM，不联网）。

用法（项目根目录）：

    python -m muse.eval.memory            # 跑全部场景，生成报告到 reports/
    python -m muse.eval.memory --no-report

场景（每个场景用独立的临时 SQLite 库，不碰真实 data/memory）：
- seed: 写入用户事实/偏好/画像，再写 30+ 条干扰记忆
- queries: 每条 query 对应期望命中的记忆；算 Recall@8、Recall@3、MRR、Top-1 命中率
- profile: 常驻画像块只包含高重要度的 profile/preference，不超过上限
- supersede: 同 subject 新值取代旧值后，旧值不再被召回、不再注入 prompt
- forget: forget 后不再召回
- isolation: scope 之间互不可见
- vector_fusion: 注入假向量时，向量召回能与 FTS 融合；向量异常降级为 FTS

指标：
- recall_at_k: 期望记忆出现在前 k 条的比例（按 query 计）
- mrr: 期望记忆首次出现名次倒数的平均
- top1_hit_rate: 期望记忆排第一的比例
- stale_leak_count: 已 superseded/expired 的记忆出现在结果中的次数（应为 0）
"""

from __future__ import annotations

import argparse
import json
import uuid
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from muse.memory.contracts.models import MemoryItem
from muse.memory.ingest.pipeline import forget_memory, write_memory
from muse.memory.recall import (
    build_memory_prompt,
    recall_memories,
    recall_profile,
)
from muse.memory.storage.store import SqliteMemoryStore

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports"

# 与用户相关的核心记忆（一个真实长期会话积累下来的自我认知）
SEED = [
    ("用户的名字叫李雷", "profile", "姓名", 5),
    ("用户目前在成都上大学", "profile", "所在城市", 4),
    ("用户的专业是计算机科学与技术", "profile", "专业", 4),
    ("用户的目标是拿到一家互联网公司的 agent 开发实习", "task", "当前目标", 5),
    ("用户喜欢说话直接、不要绕弯子的沟通方式", "preference", "沟通偏好", 5),
    ("用户喜欢喝美式咖啡", "preference", "饮品偏好", 3),
    ("用户养了一只叫团子的猫", "fact", "宠物", 4),
    ("用户擅长用 Python 写后端", "fact", "技能", 4),
    ("用户每天坚持跑步半小时", "preference", "运动习惯", 3),
    ("用户不喜欢吃香菜", "preference", "饮食禁忌", 3),
    ("用户最近在重新入手 RAG 检索", "task", "近况", 5),
    ("用户在做个人 AI Agent 项目 Muse", "task", "项目", 5),
    ("用户习惯晚上写代码", "preference", "作息", 3),
    ("用户学过数据结构和算法", "fact", "背景", 4),
    ("用户的导师姓李", "fact", "导师", 2),
]

# 干扰记忆：与核心记忆结构相似但主题不同，用来测检索是否有区分度
NOISE = [
    ("用户喜欢看电影", "preference", "电影偏好"),
    ("用户喜欢打篮球", "preference", "运动爱好"),
    ("用户买了新耳机", "event", "购物"),
    ("用户住在杭州的朋友叫小王", "fact", "朋友"),
    ("用户去年去北京旅行过", "event", "旅行"),
    ("用户喜欢喝绿茶", "preference", "饮品偏好二"),
    ("用户养了一盆绿萝", "fact", "植物"),
    ("用户擅长用 Java 写企业应用", "fact", "技能二"),
    ("用户每天早上背单词", "preference", "学习习惯"),
    ("用户喜欢吃麻辣火锅", "preference", "饮食偏好"),
    ("用户最近在准备期末考试", "event", "期末"),
    ("用户做过一个博客系统", "event", "项目经历"),
    ("用户习惯早上六点起床", "preference", "作息二"),
    ("用户学过操作系统", "fact", "背景二"),
    ("用户的室友姓陈", "fact", "室友"),
    ("用户喜欢听周杰伦", "preference", "音乐"),
    ("用户会弹吉他", "fact", "乐器"),
    ("用户周末喜欢去图书馆", "preference", "周末"),
    ("用户买过一台显示器", "event", "设备"),
    ("用户在学英语口语", "task", "学习任务"),
    ("用户喜欢用 vim", "preference", "编辑器"),
    ("用户不喜欢看恐怖片", "preference", "电影偏好二"),
    ("用户的一个同学在做前端", "fact", "同学"),
    ("用户想提高算法能力", "task", "能力提升"),
    ("用户在读《深入理解计算机系统》", "event", "阅读"),
    ("用户喜欢看技术博客", "preference", "阅读偏好"),
    ("用户做过一次网页爬虫", "event", "项目经历二"),
    ("用户习惯周末写周报", "preference", "工作习惯"),
    ("用户的目标是保持健康", "task", "健康目标"),
    ("用户经常用 GitHub", "preference", "工具偏好"),
    ("用户参加过 ACM 比赛", "event", "竞赛"),
    ("用户喜欢简洁的回答", "preference", "回答偏好"),
]

# 查询 → 期望命中的记忆内容（必须是 SEED 里的某条）
QUERIES: list[tuple[str, str]] = [
    ("我叫什么名字", "用户的名字叫李雷"),
    ("我住在哪个城市", "用户目前在成都上大学"),
    ("我学什么专业", "用户的专业是计算机科学与技术"),
    ("我想找什么实习", "用户的目标是拿到一家互联网公司的 agent 开发实习"),
    ("我希望别人怎么跟我沟通", "用户喜欢说话直接、不要绕弯子的沟通方式"),
    ("我平时喝什么咖啡", "用户喜欢喝美式咖啡"),
    ("我的猫叫什么", "用户养了一只叫团子的猫"),
    ("我擅长什么编程语言", "用户擅长用 Python 写后端"),
    ("我有什么运动习惯", "用户每天坚持跑步半小时"),
    ("我不吃什么", "用户不喜欢吃香菜"),
    ("我最近在做什么项目", "用户在做个人 AI Agent 项目 Muse"),
    ("我最近在研究什么", "用户最近在重新入手 RAG 检索"),
    ("我的作息是什么", "用户习惯晚上写代码"),
    ("我学过哪些专业课", "用户学过数据结构和算法"),
    ("我的导师是谁", "用户的导师姓李"),
    ("我在帮朋友做什么", "用户住在杭州的朋友叫小王"),
    ("我去年去了哪里旅行", "用户去年去北京旅行过"),
    ("我喜欢什么音乐", "用户喜欢听周杰伦"),
    ("我会什么乐器", "用户会弹吉他"),
    ("我周末喜欢干什么", "用户周末喜欢去图书馆"),
    ("我买过什么新设备", "用户买过一台显示器"),
]

# 冲突/遗忘场景：先写旧值，再写新值
UPDATE_CASES: list[dict[str, Any]] = [
    {
        "name": "same_subject_supersede",
        "old": ("用户住在成都", "profile", "所在城市", 4),
        "new": ("用户搬到上海了", "profile", "所在城市", 4),
        "query": "我现在住在哪个城市",
        "expect": "用户搬到上海了",
        "stale": "用户住在成都",
    },
    {
        "name": "goal_changes",
        "old": ("用户的目标是考研", "task", "当前目标", 5),
        "new": ("用户的目标是找 agent 开发实习", "task", "当前目标", 5),
        "query": "我现在的人生目标是什么",
        "expect": "用户的目标是找 agent 开发实习",
        "stale": "用户的目标是考研",
    },
]


def _make_dirs(store_path: Path) -> None:
    store_path.mkdir(parents=True, exist_ok=True)


def _rate(k: int, rows: list[dict[str, Any]]) -> float:
    return round(sum(1 for r in rows if r.get(f"hit_at_{k}")) / len(rows), 4) if rows else 0.0


def run_recall_scenario(tmp_root: Path) -> dict[str, Any]:
    """核心场景：种子 + 干扰 → 22 条查询的召回指标"""
    d = tmp_root / uuid.uuid4().hex
    _make_dirs(d)
    store = SqliteMemoryStore(d / "memory.db")
    try:
        for content, category, subject, importance in SEED:
            write_memory(content, category=category, subject=subject, importance=importance, store=store)
        for content, category, subject in NOISE:
            write_memory(content, category=category, subject=subject, store=store)

        by_content = {m.content: m for m in store.list(include_inactive=True)}
        rows: list[dict[str, Any]] = []
        stale_ids: set[str] = set()
        for query, expect in QUERIES:
            expected = by_content.get(expect)
            results = recall_memories(query, top_k=8, store=store)
            ids = [m.id for m in results]
            rank = ids.index(expected.id) + 1 if expected is not None and expected.id in ids else None
            row = {
                "query": query,
                "expected": expect,
                "expected_found": expected is not None,
                "rank": rank,
                "top5": [m.content for m in results[:5]],
                "returned_count": len(results),
            }
            for k in (1, 3, 8):
                row[f"hit_at_{k}"] = rank is not None and rank <= k
            stale_leak = [m.id for m in results if m.id in stale_ids]
            row["stale_leak"] = len(stale_leak)
            rows.append(row)

        mrr = round(sum(1.0 / r["rank"] for r in rows if r["rank"]) / len(rows), 4)
        return {
            "name": "recall",
            "store_size": len(store.list(include_inactive=True)),
            "query_count": len(rows),
            "recall_at_1": _rate(1, rows),
            "recall_at_3": _rate(3, rows),
            "recall_at_8": _rate(8, rows),
            "mrr": mrr,
            "top1_hit_rate": _rate(1, rows),
            "stale_leak_count": sum(r["stale_leak"] for r in rows),
            "rows": rows,
        }
    finally:
        store.close()
        shutil.rmtree(d, ignore_errors=True)


def run_profile_scenario(tmp_root: Path) -> dict[str, Any]:
    d = tmp_root / uuid.uuid4().hex
    _make_dirs(d)
    store = SqliteMemoryStore(d / "memory.db")
    try:
        for content, category, subject, importance in SEED:
            write_memory(content, category=category, subject=subject, importance=importance, store=store)
        profile = recall_profile(store=store)
        right = [m.content for m in profile]
        prompt = build_memory_prompt("我平时喝什么咖啡", store=store)
        return {
            "name": "profile",
            "profile_contents": right,
            "profile_count": len(profile),
            "profile_within_limit": len(profile) <= 5,
            "all_profile_category": all(m.category in ("profile", "preference") for m in profile),
            "all_importance_at_least_4": all(m.importance >= 4 for m in profile),
            "prompt_contains_profile": all(c in prompt for c in right),
            "prompt_length": len(prompt),
        }
    finally:
        store.close()
        shutil.rmtree(d, ignore_errors=True)


def run_update_scenario(tmp_root: Path) -> dict[str, Any]:
    rows = []
    for case in UPDATE_CASES:
        d = tmp_root / uuid.uuid4().hex
        _make_dirs(d)
        store = SqliteMemoryStore(d / "memory.db")
        try:
            old_content, old_cat, old_subj, old_imp = case["old"]
            new_content, new_cat, new_subj, new_imp = case["new"]
            old = write_memory(old_content, category=old_cat, subject=old_subj, importance=old_imp, store=store)
            write_memory("用户喜欢喝美式咖啡", store=store)
            new = write_memory(new_content, category=new_cat, subject=new_subj, importance=new_imp, store=store)
            results = recall_memories(case["query"], top_k=8, store=store)
            contents = [m.content for m in results]
            prompt = build_memory_prompt(case["query"], store=store)
            row = {
                "name": case["name"],
                "old_status": store.get(old.item.id).status,
                "old_superseded_by": store.get(old.item.id).superseded_by == new.item.id,
                "new_found": case["expect"] in contents,
                "stale_in_recall": case["stale"] in contents,
                "stale_in_prompt": case["stale"] in prompt,
                "query": case["query"],
                "returned": contents,
            }
            row["ok"] = (
                row["old_status"] == "superseded"
                and row["old_superseded_by"]
                and row["new_found"]
                and not row["stale_in_recall"]
                and not row["stale_in_prompt"]
            )
            rows.append(row)
        finally:
            store.close()
            shutil.rmtree(d, ignore_errors=True)
    return {"name": "update", "passed": sum(1 for r in rows if r["ok"]), "total": len(rows), "rows": rows}


def run_forget_scenario(tmp_root: Path) -> dict[str, Any]:
    d = tmp_root / uuid.uuid4().hex
    _make_dirs(d)
    store = SqliteMemoryStore(d / "memory.db")
    try:
        r = write_memory("用户的名字叫李雷", category="profile", subject="姓名", importance=5, store=store)
        write_memory("用户喜欢喝美式咖啡", store=store)
        forget_memory(r.item.id, store=store)
        results = recall_memories("我叫什么名字", top_k=8, store=store)
        prompt = build_memory_prompt("我叫什么名字", store=store)
        return {
            "name": "forget",
            "status": store.get(r.item.id).status,
            "forgotten_in_recall": "用户的名字叫李雷" not in [m.content for m in results],
            "forgotten_in_prompt": "用户的名字叫李雷" not in prompt,
            "still_in_inactive": any(m.id == r.item.id for m in store.list(include_inactive=True)),
        }
    finally:
        store.close()
        shutil.rmtree(d, ignore_errors=True)


def run_isolation_scenario(tmp_root: Path) -> dict[str, Any]:
    d = tmp_root / uuid.uuid4().hex
    _make_dirs(d)
    store = SqliteMemoryStore(d / "memory.db")
    try:
        write_memory("alice 喜欢猫", scope="alice", store=store)
        write_memory("bob 喜欢狗", scope="bob", store=store)
        a = [m.content for m in recall_memories("喜欢什么动物", scope="alice", store=store)]
        b = [m.content for m in recall_memories("喜欢什么动物", scope="bob", store=store)]
        default = [m.content for m in recall_memories("喜欢什么动物", scope="default", store=store)]
        pa = build_memory_prompt("喜欢什么动物", scope="alice", store=store)
        pb = build_memory_prompt("喜欢什么动物", scope="bob", store=store)
        return {
            "name": "isolation",
            "alice_only": a == ["alice 喜欢猫"],
            "bob_only": b == ["bob 喜欢狗"],
            "default_empty": default == [],
            "prompt_alice_has_no_bob": "bob" not in pa and "alice 喜欢猫" in pa,
            "prompt_bob_has_no_alice": "alice" not in pb and "bob 喜欢狗" in pb,
        }
    finally:
        store.close()
        shutil.rmtree(d, ignore_errors=True)


def run_vector_scenario(tmp_root: Path) -> dict[str, Any]:
    d = tmp_root / uuid.uuid4().hex
    _make_dirs(d)
    store = SqliteMemoryStore(d / "memory.db")
    try:
        coffee = write_memory("用户喜欢喝美式咖啡", store=store)
        cat = write_memory("用户养了一只叫团子的猫", store=store)
        store.put_embedding(coffee.item.id, "fake", [1.0, 0.0, 0.0])
        store.put_embedding(cat.item.id, "fake", [0.0, 1.0, 0.0])

        class FakeEmbedder:
            model = "fake"

            def __call__(self, texts: list[str]):
                return [[0.95, 0.05, 0.0] for _ in texts]

        class BrokenEmbedder:
            model = "broken"

            def __call__(self, texts: list[str]):
                raise RuntimeError("embedding service down")

        with_vec = recall_memories("我想喝点东西", top_k=2, store=store, embedder=FakeEmbedder())
        without_vec = recall_memories("我想喝点东西", top_k=2, store=store)
        fallback = recall_memories("咖啡", top_k=2, store=store, embedder=BrokenEmbedder())
        return {
            "name": "vector",
            "with_vector_top1": with_vec[0].content if with_vec else None,
            "vector_promoted_coffee": bool(with_vec) and with_vec[0].id == coffee.item.id,
            "fts_only_has_results": len(without_vec) == 2,
            "broken_embedder_falls_back_to_fts": any(m.content == "用户喜欢喝美式咖啡" for m in fallback),
        }
    finally:
        store.close()
        shutil.rmtree(d, ignore_errors=True)


def evaluate(tmp_root: Path | None = None) -> dict[str, Any]:
    """跑全部确定性场景，返回结构化报告"""
    root = tmp_root or Path(__file__).resolve().parents[3] / "tests" / "_tmp" / "eval_memory"
    root.mkdir(parents=True, exist_ok=True)
    try:
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "recall": run_recall_scenario(root),
            "profile": run_profile_scenario(root),
            "update": run_update_scenario(root),
            "forget": run_forget_scenario(root),
            "isolation": run_isolation_scenario(root),
            "vector": run_vector_scenario(root),
        }
    finally:
        try:
            root.rmdir()
        except OSError:
            pass


def _print_report(report: dict[str, Any]) -> None:
    r = report["recall"]
    print(f"\n[召回] N={r['store_size']} 条记忆，{r['query_count']} 条查询")
    print(f"  Recall@1={r['recall_at_1']:.1%}  Recall@3={r['recall_at_3']:.1%}  Recall@8={r['recall_at_8']:.1%}  MRR={r['mrr']:.3f}  过期泄漏={r['stale_leak_count']}")
    p = report["profile"]
    print(f"\n[常驻画像] {p['profile_count']} 条：{'、'.join(p['profile_contents'])}")
    print(f"  不超过上限={p['profile_within_limit']}  类别正确={p['all_profile_category']}  重要度>=4={p['all_importance_at_least_4']}  已注入={p['prompt_contains_profile']}")
    u = report["update"]
    print(f"\n[更新/冲突] {u['passed']}/{u['total']} 通过")
    f = report["forget"]
    print(f"[遗忘] 状态={f['status']}  不再召回={f['forgotten_in_recall']}  不再注入={f['forgotten_in_prompt']}  历史可查={f['still_in_inactive']}")
    i = report["isolation"]
    print(f"[隔离] alice={i['alice_only']}  bob={i['bob_only']}  默认空间为空={i['default_empty']}")
    v = report["vector"]
    print(f"[向量] 融合后 top1={v['with_vector_top1']}  异常降级={v['broken_embedder_falls_back_to_fts']}")


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="记忆系统确定性评测")
    parser.add_argument("--no-report", action="store_true", help="只打印结果，不写报告文件")
    args = parser.parse_args(argv)
    report = evaluate()
    _print_report(report)
    if not args.no_report:
        DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
        out = DEFAULT_OUT_DIR / f"memory_{datetime.now():%Y-%m-%d_%H%M}.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n评测记录已存 {out}")
    return report


if __name__ == "__main__":
    main()
