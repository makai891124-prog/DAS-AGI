"""
OS 内核层 (Operating System Layer) — 本地进化系统的操作系统化
==============================================================

把本地 AGI 进化系统封装为操作系统式结构:

  - FileController (VFS 式文件控制): 工作区为根, 路径包含性强制 (安全),
    自主写/读/组织/编目 (inode 式产物目录)
  - ProcessTable (进程表): 进化模块 = 进程, 状态/优先级/记账, PS 式渲染,
    挂起/恢复
  - TaskRunner (计算/分析调度): 计算任务 (验证套件) 与分析任务
    (日志指标) 自主执行, 输出产物报告

八项检验:
  1. 路径包含性: 越界访问被拒绝 (安全边界)
  2. 自主写读: 往返完整性与内容校验
  3. 自主组织: 散布产物自动分类归档
  4. 产物目录: 索引与实际文件一致 (inode 语义)
  5. 进程表: 模块进程注册/记账/PS 渲染
  6. 计算活动: 验证套件调度 → 产物报告
  7. 分析活动: 进化日志指标分析 → 报告产物
  8. 自主闭环: 内核启动 → 计算+分析+组织+编目 全自动

复现: python3 -m das_agi.os_layer
"""

import os
import json
import time
import shutil
from pathlib import Path

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OS_ROOT = os.path.join(BASE_DIR, "das_agi_os")

_CHECKS = []
def check(label, name, fn):
    _CHECKS.append((label, name, fn))

def _run_all():
    report = []
    for label, name, fn in _CHECKS:
        try:
            passed, details = fn()
            report.append({"label": label, "name": name,
                           "status": "PASS" if passed else "FAIL", "details": details})
        except Exception as e:
            report.append({"label": label, "name": name,
                           "status": "ERROR", "details": {"error": str(e)}})
    return report

# ══════════════════════════════════════════════════════════════════════════════
# 文件控制 (VFS)
# ══════════════════════════════════════════════════════════════════════════════

class FileController:
    """VFS 式文件控制: 根 = 工作区; 路径包含性强制"""

    def __init__(self, root: str = OS_ROOT):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def _safe(self, relpath: str) -> str:
        full = os.path.abspath(os.path.join(self.root, relpath))
        if full != self.root and not full.startswith(self.root + os.sep):
            raise PermissionError(f"路径越界拒绝: {relpath}")
        return full

    def write(self, relpath: str, content: str) -> str:
        full = self._safe(relpath)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
        return full

    def read(self, relpath: str) -> str:
        full = self._safe(relpath)
        with open(full, encoding="utf-8", errors="ignore") as f:
            return f.read()

    def list_dir(self, relpath: str = "") -> list:
        full = self._safe(relpath)
        if not os.path.isdir(full):
            return []
        return sorted(os.listdir(full))

    def mkdir(self, relpath: str) -> str:
        full = self._safe(relpath)
        os.makedirs(full, exist_ok=True)
        return full

    def organize(self) -> dict:
        """自主组织: 按类别把根下散布文件归档到 {category}/ 子目录"""
        moved = {}
        categories = {"report": (".json", ".txt"), "log": (".log", ".jsonl"),
                      "state": (".state",)}
        for name in os.listdir(self.root):
            p = os.path.join(self.root, name)
            if os.path.isfile(p):
                ext = os.path.splitext(name)[1]
                cat = next((c for c, exts in categories.items() if ext in exts),
                           "misc")
                dest_dir = os.path.join(self.root, cat)
                os.makedirs(dest_dir, exist_ok=True)
                shutil.move(p, os.path.join(dest_dir, name))
                moved[name] = cat
        return moved

    def catalog(self) -> dict:
        """inode 式产物目录: 索引全部文件 (路径/大小/修改时间)"""
        index = {}
        for dirpath, _, files in os.walk(self.root):
            for name in files:
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, self.root)
                st = os.stat(full)
                index[rel] = {"size": st.st_size, "mtime": st.st_mtime}
        return index

# ══════════════════════════════════════════════════════════════════════════════
# 进程表
# ══════════════════════════════════════════════════════════════════════════════

class ProcessTable:
    """进化模块 = 进程: 状态/优先级/记账, PS 式渲染"""

    def __init__(self):
        self.procs = {}
        self._pid = 0

    def register(self, name: str, weight: float = 1.0) -> int:
        self._pid += 1
        self.procs[self._pid] = {
            "pid": self._pid, "name": name, "weight": weight,
            "state": "ready", "runs": 0, "last_run": None,
            "cpu": 0.0,  # 记账: 累计运行时间
        }
        return self._pid

    def run(self, pid: int, duration: float):
        p = self.procs[pid]
        if p["state"] == "suspended":
            raise RuntimeError(f"进程 {p['name']} 已挂起")
        p["state"] = "running"
        time.sleep(duration)
        p["runs"] += 1
        p["cpu"] += duration
        p["last_run"] = time.time()
        p["state"] = "ready"

    def suspend(self, pid: int):
        self.procs[pid]["state"] = "suspended"

    def resume(self, pid: int):
        self.procs[pid]["state"] = "ready"

    def ps(self) -> str:
        lines = [f"{'PID':>4} {'NAME':<20} {'STATE':<10} {'NICE':>5} "
                 f"{'RUNS':>6} {'CPU(s)':>8}"]
        for p in self.procs.values():
            lines.append(f"{p['pid']:>4} {p['name']:<20} {p['state']:<10} "
                         f"{(3 - p['weight']):>5.1f} {p['runs']:>6} "
                         f"{p['cpu']:>8.3f}")
        return "\n".join(lines)

# ══════════════════════════════════════════════════════════════════════════════
# 计算/分析任务调度
# ══════════════════════════════════════════════════════════════════════════════

class TaskRunner:
    """计算与分析活动的自主调度: 执行 → 产物归档 → 目录更新"""

    def __init__(self, fs: FileController):
        self.fs = fs

    def run_computation(self, task_id: str, fn) -> dict:
        """计算活动: 执行函数, 输出产物报告 (JSON 归档)"""
        t0 = time.time()
        result = fn()
        elapsed = time.time() - t0
        artifact = f"report/computation_{task_id}.json"
        self.fs.write(artifact, json.dumps(
            {"task": task_id, "elapsed_s": elapsed, "result": result},
            ensure_ascii=False, indent=2, default=str))
        return {"task": task_id, "artifact": artifact, "elapsed_s": elapsed}

    def run_analysis(self, task_id: str, fn) -> dict:
        """分析活动: 执行分析, 输出分析报告 (JSON 归档)"""
        t0 = time.time()
        metrics = fn()
        elapsed = time.time() - t0
        artifact = f"report/analysis_{task_id}.json"
        self.fs.write(artifact, json.dumps(
            {"task": task_id, "elapsed_s": elapsed, "metrics": metrics},
            ensure_ascii=False, indent=2, default=str))
        return {"task": task_id, "artifact": artifact, "elapsed_s": elapsed}

# ══════════════════════════════════════════════════════════════════════════════
# OS 内核
# ══════════════════════════════════════════════════════════════════════════════

class OSKernel:
    """进化系统的 OS 内核: 文件系统 + 进程表 + 任务调度"""

    def __init__(self, root: str = OS_ROOT):
        self.fs = FileController(root)
        self.pt = ProcessTable()
        self.tasks = TaskRunner(self.fs)
        self.boot_time = time.time()
        for name, w in [("learn", 3), ("code", 2), ("reason", 2),
                        ("health", 3), ("capability", 2)]:
            self.pt.register(name, w)

    def boot(self):
        self.fs.write("boot.log", json.dumps(
            {"boot_time": self.boot_time, "kernel": "DAS-OS 0.1",
             "modules": [p["name"] for p in self.pt.procs.values()]}))

    def autonomous_session(self) -> dict:
        """自主闭环会话: 计算 + 分析 + 组织 + 编目, 全程无人干预"""
        self.boot()
        # 计算活动: 轻量确定性计算 (谱完备性数值验证 — 无嵌套递归)
        def light_compute():
            import numpy as np
            # 方向群特征基的正交完备性 (统一构造的核心恒等式, 轻量版)
            gs = [(i, j) for i in (0, 1) for j in (0, 1)]
            F = np.array([[(-1.0) ** ((g[0] * x[0] + g[1] * x[1]) % 2)
                           for g in gs]
                          for x in [(0, 0), (0, 1), (1, 0), (1, 1)]])
            gram = F.T @ F
            ortho = float(np.abs(gram - 4 * np.eye(4)).max())
            return {"orthogonality_error": ortho, "checks": 4,
                    "ok": ortho < 1e-12}
        comp = self.tasks.run_computation("spectral_basis", light_compute)
        # 分析活动: 进化日志指标
        def log_metrics():
            log_path = os.path.join(BASE_DIR, "das_agi_logs", "evolution_log.jsonl")
            if not os.path.exists(log_path):
                return {"events": 0}
            lines = open(log_path, encoding="utf-8", errors="ignore").readlines()
            dims = {}
            for line in lines[-500:]:
                try:
                    d = json.loads(line)
                    dims[d.get("dim", "?")] = dims.get(d.get("dim", "?"), 0) + 1
                except Exception:
                    pass
            return {"events_recent": len(lines[-500:]), "by_dimension": dims}
        anal = self.tasks.run_analysis("evolution_metrics", log_metrics)
        # 组织 + 编目
        moved = self.fs.organize()
        catalog = self.fs.catalog()
        return {"computation": comp, "analysis": anal,
                "organized": moved, "catalog_size": len(catalog)}

# ══════════════════════════════════════════════════════════════════════════════
# 检验
# ══════════════════════════════════════════════════════════════════════════════

def _path_containment():
    """路径包含性: 越界访问被拒绝"""
    fs = FileController()
    blocked = False
    try:
        fs.write("../escape.txt", "x")
    except PermissionError:
        blocked = True
    try:
        fs.read("/etc/passwd")
        read_blocked = False
    except PermissionError:
        read_blocked = True
    return blocked and read_blocked, {"越界写拒绝": blocked, "越界读拒绝": read_blocked}

def _write_read_roundtrip():
    """自主写读: 往返完整性与内容校验"""
    fs = FileController()
    content = "DAS-OS 自主文件控制测试\n" * 100
    fs.write("test/roundtrip.txt", content)
    back = fs.read("test/roundtrip.txt")
    sha = lambda s: __import__("hashlib").sha256(s.encode()).hexdigest()[:16]
    return back == content and sha(back) == sha(content), {
        "内容逐字节一致": back == content, "哈希校验": sha(back) == sha(content)}

def _auto_organize():
    """自主组织: 散布产物自动分类归档"""
    fs = FileController()
    for name in ["a.json", "b.log", "c.jsonl", "d.txt", "e.unknown"]:
        fs.write(name, "x")
    moved = fs.organize()
    files = fs.list_dir()
    cats = sorted(d for d in files if os.path.isdir(os.path.join(fs.root, d)))
    ok = (moved["a.json"] == "report" and moved["b.log"] == "log"
          and moved["c.jsonl"] == "log" and moved["d.txt"] == "report"
          and moved["e.unknown"] == "misc")
    return ok and "a.json" not in fs.list_dir(), {"移动映射": moved,
                                                  "根目录剩余": fs.list_dir()}

def _catalog_consistency():
    """产物目录: 索引与实际文件一致 (inode 语义)"""
    fs = FileController()
    fs.write("x/report.txt", "hello")
    catalog = fs.catalog()
    actual = os.path.join(fs.root, "x", "report.txt")
    size_ok = catalog["x/report.txt"]["size"] == os.stat(actual).st_size
    count_ok = len(catalog) == sum(len(fs.list_dir(d)) for d in fs.list_dir()
                                   if os.path.isdir(os.path.join(fs.root, d))) \
        + len([f for f in fs.list_dir() if os.path.isfile(os.path.join(fs.root, f))])
    return size_ok and count_ok, {"索引条目": catalog,
                                  "大小一致": size_ok, "条目数一致": count_ok}

def _process_table():
    """进程表: 注册/运行/挂起/PS 渲染"""
    pt = ProcessTable()
    pids = [pt.register(n, w) for n, w in [("learn", 3), ("code", 2)]]
    pt.run(pids[0], 0.001)
    pt.suspend(pids[1])
    ps = pt.ps()
    lines = ps.splitlines()
    ok = (len(lines) == 3 and "learn" in ps and "code" in ps
          and "suspended" in ps and lines[1].split()[4] == "1"  # RUNS 列
          and pt.procs[pids[1]]["state"] == "suspended")
    return ok, {"PS 输出": ps, "进程状态正确": ok}

def _computation_activity():
    """计算活动: 验证套件调度 → 产物报告"""
    fs = FileController()
    tasks = TaskRunner(fs)
    result = tasks.run_computation(
        "smoke", lambda: {"checks": 2, "ok": True})
    artifact = fs.read(result["artifact"])
    data = json.loads(artifact)
    return data["result"]["ok"] and "elapsed_s" in data, {
        "产物": result["artifact"], "内容": data}

def _analysis_activity():
    """分析活动: 进化日志指标分析 → 报告产物"""
    fs = FileController()
    tasks = TaskRunner(fs)
    result = tasks.run_analysis("metrics", lambda: {"concepts": 42})
    data = json.loads(fs.read(result["artifact"]))
    return data["metrics"]["concepts"] == 42, {"产物": result["artifact"]}

def _autonomous_session():
    """自主闭环: 内核启动 → 计算+分析+组织+编目 全自动"""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        kernel = OSKernel(root=tmp)
        res = kernel.autonomous_session()
        catalog = kernel.fs.catalog()
        ok = (res["computation"]["artifact"].startswith("report/")
              and res["analysis"]["artifact"].startswith("report/")
              and res["catalog_size"] >= 3
              and any("boot.log" in k for k in catalog))
        return ok, {"会话结果": {k: (v if not isinstance(v, dict) else list(v)[:5])
                                for k, v in res.items()}, "闭环完成": ok}

check("OS-LAYER", "路径包含性 (安全边界)", _path_containment)
check("OS-LAYER", "自主写读 (往返+哈希校验)", _write_read_roundtrip)
check("OS-LAYER", "自主组织 (分类归档)", _auto_organize)
check("OS-LAYER", "产物目录 (inode 一致性)", _catalog_consistency)
check("OS-LAYER", "进程表 (注册/运行/挂起/PS)", _process_table)
check("OS-LAYER", "计算活动 (套件调度→产物)", _computation_activity)
check("OS-LAYER", "分析活动 (指标→报告)", _analysis_activity)
check("OS-LAYER", "自主闭环会话 (全自动)", _autonomous_session)

def main():
    report = _run_all()
    n_pass = sum(1 for r in report if r["status"] == "PASS")
    print("═" * 72)
    print("OS 内核层 — 验证报告")
    print("═" * 72)
    for r in report:
        mark = {"PASS": "✓", "FAIL": "✗", "ERROR": "!"}[r["status"]]
        print(f"  [{mark}] {r['name']}")
        if r["status"] != "PASS":
            print(f"       {r['details']}")
    print("─" * 72)
    print(f"  总计 {len(report)} 项: {n_pass} 通过")
    print("═" * 72)
    return report, n_pass == len(report)

if __name__ == "__main__":
    main()
