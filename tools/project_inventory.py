"""Read project sources without importing them and export a structure inventory.

Usage: python tools/project_inventory.py
Large experiment payloads, binaries, dependency installations and frozen run
sources are listed separately; they are never executed or modified.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture" / "current"
CODE = {".py", ".js", ".cjs", ".mjs", ".as", ".ps1", ".bat", ".html"}
TEXT = CODE | {".md", ".txt", ".yml", ".yaml", ".toml", ".json", ".ini", ".cfg"}
PATH_PATTERN = re.compile(r"(?:measurements|emulator|RL/results|RL/assets|images|screenshots|result_csv|tmp)[/\\][^\s\"'`<>;,\)\]]+")


def tier(path):
    parts = path.parts
    if parts[:2] == ("docs", "architecture"):
        return "audit_output"
    if parts[0]=='archive':
        return 'archived_research'
    if parts[:3]==('docs','migration','validation') or parts[:3]==('docs','migration','baseline'):
        return 'migration_validation'
    if "__pycache__" in parts or parts[0] == ".proof-deps":
        return "cache_or_dependency"
    if "run_support" in parts or "source" in parts and parts[0] in {"measurements", "RL", "runs"}:
        return "frozen_run_source"
    if parts[:2] in {("RL", "reference"), ("RL", "assets")}:
        return "reference_or_game_asset"
    if parts[0] in {"emulator", "images", "screenshots", "result_csv"}:
        return "engine_asset_or_legacy_result"
    if parts[0] in {"measurements", "tmp", "runs"} or parts[:2] == ("RL", "results"):
        return "experiment_source" if path.suffix.lower() in CODE else "experiment_data"
    return "project_source_or_document"


def analyse(path, data):
    text = data.decode("utf-8-sig")
    item = {"lines": len(text.splitlines()), "sha256": hashlib.sha256(data).hexdigest()}
    item["path_references"] = sorted(set(PATH_PATTERN.findall(text)))
    if path.suffix.lower() == ".py":
        tree = ast.parse(text, filename=str(path))
        item["summary"] = ast.get_docstring(tree) or ""
        if not item["summary"]:
            comments = [s.lstrip("# ") for s in text.splitlines()[:12] if s.startswith("#")]
            item["summary"] = " ".join(comments)
        item["definitions"] = [
            {"name": n.name, "line": n.lineno, "kind": type(n).__name__,
             "summary": (ast.get_docstring(n) or "").split("\n")[0]}
            for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        imports = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imports.extend({"module": a.name, "level": 0, "line": n.lineno, "names": []} for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                imports.append({"module": n.module or "", "level": n.level,
                                "line": n.lineno, "names": [a.name for a in n.names]})
        item["imports"] = imports
        item["cli_flags"] = sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                                    and isinstance(n.value, str) and n.value.startswith("--")
                                    and " " not in n.value and "\n" not in n.value})
        item["main_guard"] = bool(re.search(r"if\s+__name__\s*==\s*['\"]__main__['\"]", text))
        item["launch_calls"] = [
            {"line": n.lineno, "expression": ast.unparse(n)[:600]}
            for n in ast.walk(tree) if isinstance(n, ast.Call)
            and (getattr(n.func, "attr", "") in {"Popen", "run", "system", "check_call", "check_output"}
                 or getattr(n.func, "id", "") in {"Process", "Pool", "ProcessPoolExecutor"})
        ]
    elif path.suffix.lower() == ".md":
        item["headings"] = [line for line in text.splitlines() if re.match(r"^#{1,4} ", line)]
        item["summary"] = next(iter(item["headings"]), "").lstrip("# ")
    elif path.suffix.lower() == ".json":
        value = json.loads(text)
        item["json_type"] = type(value).__name__
        item["json_keys"] = list(value)[:80] if isinstance(value, dict) else []
        item["summary"] = "JSON: " + ", ".join(item["json_keys"][:12])
    else:
        comments = [s.strip() for s in text.splitlines()[:20] if s.strip()]
        item["summary"] = " / ".join(comments[:3])[:350]
    return item


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def role(row):
    """Suggested responsibility, based on paths and names; not a file move."""
    p = Path(row["path"])
    name = p.name
    areas={'games':'게임 자산·물리·런타임','envs':'Gymnasium·배치 환경·task','models':'신경망과 출력 head',
           'algorithms':'학습 수식·rollout·replay','training':'학습·평가·진단·저장','runtime':'프로세스·자원·snapshot',
           'configs':'게임·알고리즘 설정','experiments':'실험 실행·분석'}
    if p.parts[0] in areas:return areas[p.parts[0]],p.parent.as_posix()+'/'
    if name.startswith("test_") or name == "_test_survival_controller.py":
        return "테스트", "tests/rl/" if p.parts[0] == "RL" else "tests/stork/"
    if p.suffix == ".md":
        return "설계·연구·사용 문서", "docs/"
    if p.parts[0] == "tools":
        return "개발·구조 점검 도구", "tools/"
    if p.parts[0] == "RL":
        if name.startswith("qwop_") or name in {"qwop.py", "audit_qwop_best_browser.py", "fetch_qwop.py"}:
            if any(word in name for word in ("study", "queue", "campaign", "ablation", "search", "diagnostic", "divergence", "transfer", "population")) or name in {"qwop_sac.py", "qwop_fast_offpolicy.py"}:
                return "QWOP 실험·운영·분석", "experiments/qwop/html/"
            return "QWOP 환경·런타임·보상", "src/storklab/games/qwop/html/"
        if "struggling" in name and not name.startswith(("benchmark_", "probe_", "verify_", "replay_", "report_", "extract_")):
            return "고군분투 환경·점수", "src/storklab/games/struggling/"
        if name in {"env.py", "physics.py"}:
            return "황새 배치 환경·물리", "src/storklab/games/stork/"
        if name in {"agent.py", "model.py", "ppo_agent.py", "ppo_model.py", "sac.py", "fast_offpolicy.py", "flash_layers.py", "flash_distribution.py"}:
            return "학습 알고리즘·신경망", "src/storklab/algorithms/"
        if name in {"plasticity.py", "sigreg.py", "ppo_diagnostics.py", "ppo_complete_episodes.py", "optimizers.py", "tensorboard_logging.py", "training_summary.py"}:
            return "학습 공통 기능·진단", "src/storklab/training/"
        if name in {"train.py", "train_pqn.py", "evaluate_checkpoint.py"}:
            return "공통 학습·평가 진입점", "src/storklab/training/"
        if name in {"git_query_guard.py", "resource_audit.py"}:
            return "실험 자원·프로세스 관리", "src/storklab/runtime/"
        if name == "config.py":
            return "환경·알고리즘 공통 설정", "src/storklab/config/"
        if p.suffix == ".json":
            return "게임별 환경 설정", "configs/"
        if name.startswith("requirements") or name == "reference_commit.txt":
            return "설치 의존성·출처 식별", "루트 또는 third_party/"
        if name == "__init__.py":
            return "패키지 초기화", "src/storklab/"
        return "게임 검증·벤치마크·이관 도구", "tools/rl/"
    if p.parts[0] == "autopilot_scripts" or p.suffix == ".as":
        return "SWF 추출·주입 ActionScript", "assets/stork/actionscript/"
    if name in {"main.py", "env.py", "action.py", "state.py", "config.py", "callback.py", "controller.py", "_measure_fall_pose.py"}:
        return "초기 화면 기반 DDPG·PD·관측", "legacy/visual_control/"
    if name.startswith("certified_") or name in {"exact_integer_walk.py", "exact_backward_viability.py", "compact_q1080_reachability.py", "parametric_cycle_predecessor.py"}:
        return "정확 산술·인증·도달성 연구", "src/storklab/certification/"
    if name in {"survival_model.py", "survival_policy.py", "online_stable_controller.py", "external_planner.py", "search_survival_path.py"}:
        return "황새 모델·제어·플래너", "src/storklab/control/"
    if name in {"survival_session.py", "survival_observer.py", "run_survival_controller.py"}:
        return "실제 엔진 화면·키보드 연결", "src/storklab/engine/"
    if name.startswith(("record_", "launch_", "open_", "build_feedback", "build_logged")) or name in {"move_score_right.py", "obs_probe.py"}:
        return "SWF 빌드·실행·녹화", "tools/engine/"
    if name.startswith(("unattended_", "run_certified_")) or name == "survival_expansion.ps1":
        return "인증 경로 확장·수명주기 운영", "experiments/stork/"
    if name.startswith(("analyze_", "audit_", "benchmark_", "build_", "continue_", "enumerate_", "extend_", "extract_", "inspect_", "plan_", "probe_", "receding_", "search_", "trim_", "verify_", "experiment_")):
        return "황새 연구 탐색·검증·분석 도구", "experiments/stork/"
    if name.startswith(("calibrate_", "collect_", "validate_")) or name == "human_frame_test.html":
        return "관측 보정·프레임 측정", "tools/engine/"
    if p.suffix == ".bat":
        return "Windows 실행 래퍼", "scripts/windows/"
    return "프로젝트 설정·설치", "루트"


def main():
    files, errors = [], []
    for directory, folders, names in os.walk(ROOT, followlinks=False):
        folders[:] = sorted(n for n in folders if n != ".git" and not Path(directory, n).is_symlink()
                            and not getattr(os.lstat(Path(directory,n)),'st_file_attributes',0)&0x400)
        for name in sorted(names):
            path = Path(directory, name)
            relative = path.relative_to(ROOT)
            if tier(relative) == "audit_output":
                continue
            stat = path.stat()
            row = {"path": relative.as_posix(), "bytes": stat.st_size, "tier": tier(relative),
                   "suffix": path.suffix.lower(), "modified_ns": stat.st_mtime_ns}
            # Every first-party executable/document is read in full. Experimental
            # JSON is bounded; copying large logs/checkpoints is unnecessary here.
            readable = path.suffix.lower() in TEXT or name in {".gitignore", ".gitattributes", "LICENSE"}
            excluded = row["tier"] in {"cache_or_dependency", "frozen_run_source", "archived_research", "migration_validation"}
            if readable and not excluded and (stat.st_size <= 2_000_000 or path.suffix.lower() in CODE | {".md"}):
                try:
                    row.update(analyse(path, path.read_bytes()))
                    row["content_read"] = True
                except (UnicodeError, SyntaxError, ValueError, OSError) as error:
                    row["read_error"] = str(error)
                    errors.append({"path": row["path"], "error": str(error)})
            if not row.get("content_read"):
                row["content_read"] = False
                row["metadata_only_reason"] = "dependency/cache/frozen source" if excluded else "binary, dataset or large payload"
            files.append(row)
    paths = {r["path"] for r in files}
    edges = []
    for row in files:
        row["local_dependencies"] = []
        for imp in row.get("imports", []):
            module = imp["module"].replace(".", "/")
            candidates = []
            if imp["level"]:
                base = Path(row["path"]).parent
                for _ in range(imp["level"] - 1):
                    base = base.parent
                candidates.append((base / module).as_posix())
            else:
                candidates.extend([(Path(row["path"]).parent / module).as_posix(), module])
            for base in candidates:
                found = next((p for p in (base + ".py", base + "/__init__.py") if p in paths), None)
                if found:
                    row["local_dependencies"].append(found)
                    edges.append({"source": row["path"], "target": found, "line": imp["line"]})
                    break
        row["local_dependencies"] = sorted(set(row["local_dependencies"]))
    groups = defaultdict(lambda: {"files": 0, "bytes": 0, "read": 0})
    for row in files:
        key = row["path"].split("/")[0] if "/" in row["path"] else "(root files)"
        groups[key]["files"] += 1
        groups[key]["bytes"] += row["bytes"]
        groups[key]["read"] += row["content_read"]
    result = {"at": datetime.now(timezone(timedelta(hours=9))).isoformat(), "root": str(ROOT),
              "scope": "Full file metadata; full first-party code/documents and bounded configs. No application imports or execution.",
              "total_files": len(files), "total_bytes": sum(r["bytes"] for r in files),
              "content_read_files": sum(r["content_read"] for r in files),
              "folders": dict(groups), "files": files, "import_edges": edges, "errors": errors}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "file_inventory.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    firstparty = [r for r in files if r["tier"] == "project_source_or_document"]
    support = [r for r in files if r["tier"] == "experiment_source"]
    lines = ["# 파일별 역할과 의존 관계", "", "`PROJECT_STRUCTURE.md`의 상세 부록. 본문은 소스/문서 전체를 읽고 AST·문서 제목에서 추출했다.",
             "자동 추출된 이름·docstring은 설계 의도를 확정하지 않으며, Python import 해석은 정적 후보다.",
             "전체 실험 파일·바이너리 목록과 열람 범위는 `file_inventory.json`에 있다.", ""]
    for title, rows in [("프로젝트 코드와 문서", firstparty), ("실험 폴더의 실행 코드", support),
                        ("참고 소스와 게임 자산", [r for r in files if r["tier"] == "reference_or_game_asset"]),
                        ("엔진·기존 결과", [r for r in files if r["tier"] == "engine_asset_or_legacy_result"])]:
        lines += [f"## {title}", ""]
        for row in rows:
            if not row.get("content_read"):
                continue
            lines += [f"### `{row['path']}`", "", f"- 크기: {row['bytes']:,} bytes / {row.get('lines', 0):,}줄",
                      f"- 설명: {cell(row.get('summary') or '모듈 설명 없음; 아래 정의·의존성을 참고.')}" ]
            if row["tier"] == "project_source_or_document":
                responsibility, destination = role(row)
                lines += [f"- 역할 분류: {responsibility}", f"- 재구성 후보: `{destination}` (이동하지 않음)"]
            if "definitions" in row:
                defs = ", ".join(f"`{d['name']}`(L{d['line']})" for d in row["definitions"])
                lines.append(f"- 최상위 정의: {defs or '없음'}")
                lines.append(f"- 직접 실행 진입점: {'있음' if row['main_guard'] else '없음'}")
                lines.append("- 내부 import: " + (", ".join(f"`{p}`" for p in row["local_dependencies"]) or "없음"))
                if row.get("cli_flags"):
                    lines.append("- CLI 옵션: " + ", ".join(f"`{p}`" for p in row["cli_flags"]))
            if row.get("path_references"):
                lines.append("- 데이터 경로 문자열: " + ", ".join(f"`{p}`" for p in row["path_references"][:12]))
            lines.append("")
    (OUT / "FILE_CATALOG.md").write_text("\n".join(lines), encoding="utf-8")
    docs = [r for r in files if r["suffix"] == ".md" and r.get("content_read")]
    dlines = ["# 문서 인덱스", "", "현재 문서 경로와 실제 제목. 실행 결과를 현재 상태로 해석할 때는 작성 시점과 원시 자료를 재확인한다.", ""]
    for row in docs:
        dlines += [f"## `{row['path']}`", "", row.get("summary", ""), ""]
        if row["tier"] == "project_source_or_document":
            dlines += [f"- {heading.lstrip('# ')}" for heading in row.get("headings", []) if heading.startswith("## ")]
            dlines.append("")
    (OUT / "DOCUMENT_INDEX.md").write_text("\n".join(dlines), encoding="utf-8")
    flines = ["# 주요 하위 폴더 전수 목록", "", "파일 수는 하위 전체를 포함하며 용량은 파일 논리 크기의 합이다.",
              "실험별 상태·성과 판정이 아닌 구조·보존 자료 목록이다.", ""]
    for base in ("measurements/", "RL/results/", "RL/reference/", "RL/assets/", "tmp/", "autopilot_scripts/"):
        children = defaultdict(lambda: [0, 0])
        for row in files:
            if row["path"].startswith(base):
                suffix = row["path"][len(base):]
                if "/" not in suffix:
                    continue
                child = suffix.split("/")[0]
                children[child][0] += 1
                children[child][1] += row["bytes"]
        flines += [f"## `{base}`", "", "| 하위 폴더 | 파일 수 | MiB |", "|---|---:|---:|"]
        flines += [f"| `{name}/` | {count:,} | {size / 2**20:,.3f} |" for name, (count, size) in sorted(children.items())]
        flines.append("")
    (OUT / "FOLDER_INDEX.md").write_text("\n".join(flines), encoding="utf-8")
    incoming = Counter(e["target"] for e in edges if not e["source"].split("/")[-1].startswith("test_"))
    print(json.dumps({k: result[k] for k in ("total_files", "total_bytes", "content_read_files", "folders", "errors")}, ensure_ascii=False, indent=2))
    print("Import hubs:", incoming.most_common(20))


if __name__ == "__main__":
    main()
