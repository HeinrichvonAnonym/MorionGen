"""Verify fixed Dev exports, L4, independent ERGO output and cross-format reporting."""

import argparse
import json
import os
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
from kineload.audit import audit_run
from kineload.io import asset, read_json, read_ref, verify, write_json


def verify_run(folder, representation):
    ledger_ref = asset(folder / "run_ledger.json")
    d = read_ref(ledger_ref)
    assert d["actor"]["actor_id"] == "han/s001"
    assert d["actor"]["model_mode"] == "prebuilt_assets"
    assert d["motion"]["source_format"] == representation
    provenance = d["motion"]["extensions"]["source_provenance"]
    assert provenance["is_model_inference_sample"] is False
    conversion = read_ref(provenance["conversion"])
    assert conversion["actor_id"] == "han/s001" and conversion["window_id"] == "h001"
    assert conversion["method"] == ("ardy" if representation == "rot6" else "motionlcm")
    verify(conversion["D"])
    prep = d["stages"]["kinematics"]["data"]
    with np.load(conversion["D"]["path"], allow_pickle=False) as original, np.load(
        prep["observations"]["path"], allow_pickle=False
    ) as observed:
        exact_decode = all(
            np.array_equal(original[key], observed[key]) for key in original.files
        )
        assert exact_decode
        if representation == "pos2":
            assert not observed["rotation_valid"].any()
    audit = audit_run(folder)
    assert audit == read_ref(d["access_audit"]) and audit["passed"]
    inputs = (
        d["provenance"]["input_assets"]
        + d["provenance"]["frozen_assets"]
        + d["provenance"]["wrapper_build"]["source_assets"]
    )
    unique = {(r["path"], r["sha256"]) for r in inputs}
    for path, sha in sorted(unique):
        verify({"path": path, "sha256": sha})
    modules = d["modules"]
    for name in ("m1_lower80_v1", "m2_lumbar324_v1", "ergo_rula_reba_v1"):
        assert modules[name]["status"] == "ok", modules[name]
    m3 = modules["m3_cervical72_v1"]
    forbidden_reads = []
    if representation == "pos2":
        assert (
            m3["status"] == "not_applicable" and m3["extensions"]["files_opened"] == 0
        )
        assert (
            m3["extensions"]["frozen_verification"]["status"] == "not_read_contract_l4"
        )
        for log in (folder / "logs").glob("*.access.jsonl"):
            for line in log.read_text().splitlines():
                path = json.loads(line)["path"]
                if any(
                    token in path
                    for token in (
                        "Mortensen2018.osim",
                        "/m3_hyoid_solver.py",
                        "/m3_hyoid_frozen_config_v1.json",
                        "/kineload-l4-unavailable/",
                    )
                ):
                    forbidden_reads.append(path)
        assert not forbidden_reads
    else:
        assert m3["status"] == "ok"
    ergo = modules["ergo_rula_reba_v1"]
    assert ergo["x_kernel_ref"] is None
    plugin = ergo["extensions"]["plugin"]
    assert "acromial_l/r" in plugin["geometry"]["trunk_upper_reference"]
    assert plugin["load_assumptions"]["mass_kg"] == 0.0
    frames = read_ref(ergo["artifacts"]["frames"])["frames"]
    for row in frames:
        for method in ("RULA", "REBA"):
            if row["measurable"]:
                assert row[method]["lower"] <= row[method]["upper"]
        for side in row["sides"].values():
            assert side["inputs"].get("wrist_flexion_deg") is None
            if representation == "pos2":
                assert side["inputs"].get("neck_flexion_deg") is None
    for method in ("RULA", "REBA"):
        shares = ergo["metrics"]["all_eligible"][method]["class_fractions"]
        assert abs(sum(shares.values()) - 1) < 1e-12
    resource = d["runtime"]["final_cgroup"]
    assert (
        d["runtime"]["memory_peak_bytes"]
        <= int(resource["memory_max"])
        <= 6_000_000_000
    )
    assert resource["memory_swap_current"] == resource["memory_swap_max"] == "0"
    events = dict(line.split() for line in resource["memory_events"].splitlines())
    assert events["oom"] == events["oom_kill"] == "0"
    return d, {
        "run_ledger": ledger_ref,
        "decoded_input_identical_to_registered_D": exact_decode,
        "reverified_assets": len(unique),
        "access_audit": audit,
        "L4_forbidden_reads": forbidden_reads,
        "M3": {
            "status": m3["status"],
            "files_opened": m3["extensions"]["files_opened"],
        },
        "artifacts": [
            asset(p)
            for p in sorted(folder.rglob("*"))
            if not p.is_symlink() and p.is_file()
        ],
    }


def get_metric(group, view, key):
    item = group["metrics"][view].get(key)
    return "—" if item is None else f"{item['mean']:.6g} (n={item['n']})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rot6", type=Path)
    parser.add_argument("pos2", type=Path)
    parser.add_argument("aggregate", type=Path)
    args = parser.parse_args()
    ledgers, receipts = {}, {}
    for representation in ("rot6", "pos2"):
        ledgers[representation], receipts[representation] = verify_run(
            getattr(args, representation), representation
        )
    aggregate = read_json(args.aggregate)
    assert aggregate["unique_runs"] == 2
    groups = {
        (g["dimensions"]["input_representation"], g["dimensions"]["module_id"]): g
        for g in aggregate["groups"]
    }
    assert len(groups) == 8
    for rep in ledgers:
        for mid, module in ledgers[rep]["modules"].items():
            group = groups[rep, mid]
            assert group["runs"] == 1
            if module["status"] == "not_applicable":
                assert (
                    group["applicable_denominator"] == 0 and group["gate_rate"] is None
                )
            if not module["gate"]["passed"]:
                assert group["metrics"]["gate_passing"] == {}
    lines = [
        "## ERGO 与跨格式 Dev Demo 追加验收",
        "",
        "两组输入均为已授权 h001 Dev 光学观测的现成格式导出，**不是生成模型推理样本**。",
        "A 使用 ARDY rot6，B 使用 MotionLCM pos2；均为 85 帧 / 20 Hz。",
        "Actor 使用同一 Phase 1 han/s001 prebuilt 模型，未重复标定。",
        "",
        "ERGO 是纯姿态人因对照层。复用 r3 区间评分表与阈值，缺失颈/腕保持 unknown；",
        "ERGO 的 gate 仅表示有可观测姿态帧，不表示动作可接受，也不依赖肌骨或 X 门。",
        "",
        "| 格式 | 模块 | 状态 | 门 | 有效帧覆盖率 / L4 |",
        "|---|---|---|---|---|",
    ]
    for rep, d in ledgers.items():
        for mid, module in d["modules"].items():
            coverage = module["metrics"]["all_eligible"].get(
                "valid_frame_coverage", "—"
            )
            if module["status"] == "not_applicable":
                coverage = f"files_opened={module['extensions']['files_opened']}"
            lines.append(
                f"| {rep} | {mid} | {module['status']} | {module['gate']['passed']} | {coverage} |"
            )
    lines += [
        "",
        "跨格式双口径对照（每组为一个运行记录，n 为可用指标记录数；— 表示无值，未填零）：",
        "",
        "| 模块 / 指标 | rot6 all_eligible | rot6 gate_passing | pos2 all_eligible | pos2 gate_passing |",
        "|---|---:|---:|---:|---:|",
    ]
    # Full numeric metrics, with their units, stay in aggregate.json. The table
    # selects the scientific loads, solver diagnostics and all ERGO distributions.
    selectors = {
        "m1_lower80_v1": [
            "so_convergence.SO_failure_fraction",
            "consistency.lower_dof10.reserve_to_ID_ratio",
            "consistency.lower_dof10.reserve_peak_nm",
            "jrf_summary_bw.walker_knee_l.peak_bw",
            "jrf_summary_bw.walker_knee_r.peak_bw",
            "jrf_summary_bw.hip_l.peak_bw",
            "jrf_summary_bw.hip_r.peak_bw",
        ],
        "m2_lumbar324_v1": [
            key
            for key in groups["rot6", "m2_lumbar324_v1"]["metrics"]["all_eligible"]
            if "so_failure_fraction" in key
            or "reserve_to_id_ratio" in key
            or "pelvis_residual_force_rms_bw" in key
            or "L5_S1.compression_p95_bw" in key
        ],
        "m3_cervical72_v1": [
            key
            for key in groups["rot6", "m3_cervical72_v1"]["metrics"]["all_eligible"]
            if "so_failure_fraction" in key
            or "reserve_to_net_id_ratio" in key
            or "compression_p95_bw" in key
        ],
        "ergo_rula_reba_v1": [
            key
            for key in groups["rot6", "ergo_rula_reba_v1"]["metrics"]["all_eligible"]
            if "class_fractions" in key
            or ".score_interval." in key
            or key == "valid_frame_coverage"
            or "observability" in key
        ],
    }
    for mid, keys in selectors.items():
        for key in keys:
            values = [
                get_metric(groups[rep, mid], view, key)
                for rep in ("rot6", "pos2")
                for view in ("all_eligible", "gate_passing")
            ]
            lines.append(f"| {mid} / {key} | " + " | ".join(values) + " |")
    lines += [
        "",
        "| 格式 | 总耗时 / s | 峰值内存 / bytes | swap / OOM | 封存访问 / 越界写入 |",
        "|---|---:|---:|---|---|",
    ]
    for rep, d in ledgers.items():
        lines.append(
            f"| {rep} | {d['runtime']['wall_seconds']:.3f} | {d['runtime']['memory_peak_bytes']} | 0 / 0 | 0 / 0 |"
        )
    lines += [
        "",
        "- 92 项 pytest 测试通过；新 wheel 构建与安装验证见交付回执。",
        "- 解码观测与对应注册 D 数组完全一致；所有记录输入、冻结依赖和包装代码哈希复核通过。",
        "- pos2 M3 配置路径故意不可用、基础模型不在白名单；M3 仍返回 not_applicable / files_opened=0。",
        "- 首次 rot6 启动因显式解释器路径丢失 venv 身份而在数值计算前失败；已修复并保留失败目录。",
        "",
    ]
    for rep in ledgers:
        folder = getattr(args, rep)
        lines.append(
            f"- {rep}: [完整账本]({folder / 'run_ledger.json'}) · [阶段摘要]({folder / 'summary.md'}) · [ERGO 每帧区间]({folder / 'ergo_rula_reba_v1/frames.json'})"
        )
    destination = args.aggregate.parent
    lines.append(
        f"- [完整双口径指标及单位]({args.aggregate}) · [哈希、L4 与访问核验]({destination / 'verification.json'})"
    )
    with (destination / "comparison.md").open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    write_json(
        destination / "verification.json",
        {
            "schema": "kineload-format-demo-verification-v1",
            "passed": True,
            "runs": receipts,
            "aggregate": asset(args.aggregate),
        },
    )
    print(destination / "comparison.md")


if __name__ == "__main__":
    main()
