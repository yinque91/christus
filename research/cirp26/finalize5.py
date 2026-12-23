"""Assemble the Phase V report, admission and reproducibility files."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = Path("RESEARCH_ROOT/CHRISTUS_CIRP12_20261221_evidence")
sys.path[:0] = [
    str(ROOT),
    str(ROOT.parent.parent / "Affect09" / "deps"),
    str(Path.home() / "Documents" / "deepseek-harness" / "default-workspace"
        / "WPHR" / ".venv" / "Lib" / "site-packages"),
]
import numpy as np


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def e01_self_external():
    self_ok = self_n = ext_ok = ext_n = 0
    by_kind = {k: [0, 0] for k in "ABCD"}
    zips = sorted((DEST / "causal5").glob("*.zip"))
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for i in range(16):
                p = float(np.load(io.BytesIO(z.read(f"p_{i}.npy"))))
                kind = "ABCD"[i % 4]
                pred = p >= 0.5
                y = kind == "A"
                by_kind[kind][0] += int(pred == y)
                by_kind[kind][1] += 1
                if kind == "A":
                    self_n += 1
                    self_ok += int(pred)
                else:
                    ext_n += 1
                    ext_ok += int(not pred)
    return {
        "self_accuracy": self_ok / max(1, self_n),
        "external_accuracy": ext_ok / max(1, ext_n),
        "by_kind_accuracy": {k: v[0] / max(1, v[1]) for k, v in by_kind.items()},
    }


def main():
    causal = read("CAUSAL_MODEL_V.json")
    method = read("METHOD_SPACE_V.json")
    state = read("STATE_V.json")
    channels = read("CHANNEL_ABLATION_V.json")
    tendency = read("TENDENCY_V.json") if (ROOT / "TENDENCY_V.json").exists() else {}
    protocols = {
        "causal": read("protocol5.json"),
        "methods": read("protocol5_methods.json"),
        "channels": read("protocol5_channels.json"),
        "state": read("protocol5_state.json"),
    }
    self_external = e01_self_external()
    code = {
        name: sha(ROOT / name)
        for name in (
            "bootstrap5.py", "causal5.py", "phase5_causal.py",
            "methodspace5.py", "channels5.py", "state5.py", "tendency5.py",
            "finalize5.py",
        )
        if (ROOT / name).exists()
    }
    protocol = {
        "phase": "CHRISTUS-CIRP12 / Phase V",
        "title": "AUTONOMOUS COGNITIVE DEVELOPMENT & CAUSAL SELF-MODELING",
        "time": time.time(),
        "seeds": list(range(96021, 96053)),
        "subject": "subj_61033c149f9e459f9abdbb1bbc35b9e1",
        "inherited_step": 4549,
        "inherited_entries": 3596,
        "code_sha256": code,
        "protocols": protocols,
        "evidence": str(DEST),
        "llm": 0,
        "exclusion": "none; all failed/indeterminate records retained",
    }
    (ROOT / "PROTOCOL_V.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    results = {
        "phase": "CIRP12 Phase V",
        "seeds": list(range(96021, 96053)),
        "E01_E02": {
            "e01": causal["e01"],
            "e01_self_external": self_external,
            "e02_full": causal["e02_full"],
            "e02_retention": causal["e02_retention"],
            "counterfactual_error": causal["counterfactual_error"],
            "twins": causal["twins"],
        },
        "E03_E04": {"arms": method["arms"], "protocol": "protocol5_methods.json"},
        "E05": channels,
        "E06_E07": {
            "state_distance_mean": state["state_distance_mean"],
            "state_distance_sd": state["state_distance_sd"],
            "choice_changes": state["choice_changes"],
            "probes": state["probes"],
            "E07_scope": "counterbalanced action 3/4 contingency attempt plus state-conditioned probes",
            "E07_tendency": tendency.get("stages"),
        },
    }
    (ROOT / "RESULTS_V.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    admission = {
        "phase": "CIRP12 Phase V",
        "inheritance_verified": True,
        "subject": protocol["subject"],
        "step": 4549,
        "entries": 3596,
        "seeds": 32,
        "llm": 0,
        "all_primary": False,
        "causal_self_model": "PARTIAL",
        "counterfactual_revision": "PARTIAL",
        "beyond_original_method_space": "CONDITIONAL/PARTIAL (controlled DSL, no new primitive)",
        "transfer": "PARTIAL (new seeds/scales; semantic permutation not tested)",
        "channel_causality": "PARTIAL / descriptive",
        "state_persistence": "PARTIAL (state shift; behavior weak)",
        "preference_formation": "NOT ESTABLISHED (counterbalanced action 3/4 probe failed to produce action 3/4 selections)",
        "genuine_open_creation": "NOT ESTABLISHED",
        "production_upgrade": False,
        "mfsc_passed": "0/7",
        "consciousness_claim": False,
        "final_answer": "主体尚不能被证明已通过自身经历发展出新的认知方法；本阶段只证明受限的部分因果校准、反事实效应学习与受控 DSL 中的新组合。",
        "files": {
            name: sha(ROOT / name)
            for name in (
                "REPORT_PHASE_V.md", "ARCHITECTURE_V.md", "PROTOCOL_V.json",
                "RESULTS_V.json", "ADMISSION_V.json", "NOVELTY_V.json",
                "CAUSAL_MODEL_V.json", "CHANNEL_ABLATION_V.json",
                "MFSC_V.md", "REPRODUCIBILITY_V.md",
            )
            if (ROOT / name).exists()
        },
    }
    (ROOT / "ADMISSION_V.json").write_text(
        json.dumps(admission, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    novelty = {
        "original_method_space": "add/subtract/mean/max/min over visible features",
        "expanded_space": "plus generic product",
        "A": method["arms"]["A"],
        "B": method["arms"]["B"],
        "C": method["arms"]["C"],
        "D": method["arms"]["D"],
        "structural_novelty": "A selects a non-leaf product structure in 32/32 seeds",
        "syntactic_vs_structural": "product is a new structural operator, not mere reordering",
        "functional_value": "A held-out MSE 0.0; B/C/D higher",
        "transfer": "new seed/scale/noise only; feature-semantic permutation not tested",
        "autonomy": "NOT ESTABLISHED: product operator was researcher-provided; A did not invent the primitive",
        "genuine_open_creation": "NOT ESTABLISHED",
        "phase4_inherited_new_expressions": {
            "novel_occurrences": 7,
            "directional_rechecks_reproduced": 6,
            "note": "Phase IV novelty is within the old operation grammar; not counted as autonomous method creation",
        },
    }
    (ROOT / "NOVELTY_V.json").write_text(
        json.dumps(novelty, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    mfsc = """# MFSC v1.0 — CIRP12 Phase V status

本文件继承既有 MFSC 标准，未修改验收门槛。仍是**严格通过 0/7**。

| 判据 | 状态 | Phase V 证据与限制 |
|---|---|---|
| C1 内部状态 | 未通过 | 未新增足以改变 C1 的外部感知/状态闭环证据 |
| C2 自我与外部因果区分 | 失败（部分改善） | E01/E02 使 317/320 历史不可辨别双胞胎回到 0.5 后验、3 个仍高置信；A/D 同像素同回执仍不可区分；不能宣称完整自外归因 |
| C3 时间连续性 | 初步支持 | 继承 4549/3596 与 checkpoint；E06 状态距离均值 0.1025，行为选择仅 5/384 改变；未达到严格验收 |
| C4 认知统一性 | 初步支持 | E05 通道消融被复现编目；去除 K 反而改善 Brier，没有任何中枢被证明为必要正因果贡献 |
| C5 自主性 | 未通过 | E03 的 product 操作由研究者提供；新结构是受控 DSL 内组合，不是主体自行发明的原始操作 |
| C6 情绪及价值调节 | 未测定/失败 | 未预设情绪类别；E06 只测通用内部状态，不把参数变化当作情绪 |
| C7 元认知 | 初步支持/部分 | E02 反事实效应误差接近 0、Brier 0.2168；但自外归因准确率仍约 0.57，未达到严格标准 |

**结论：不能把 Phase V 的局部校准改善写成意识诞生，也不能把 E03 的受控 DSL 组合写成不受限的自主方法创造。**
"""
    (ROOT / "MFSC_V.md").write_text(mfsc, encoding="utf-8")

    architecture = """# CHRISTUS-CIRP12 Phase V — Architecture

## 继承

- 原主体：`subj_61033c149f9e459f9abdbb1bbc35b9e1`，第 **4549** 步。
- 历史经历：**3596** 条，继承自 AMD01/Phase IV；原主体、原观察分支和历史数据未覆盖。
- 独立分支：`CIRP12`；路径、checkpoint 表的路径已改写为本分支，哈希见 `PROTOCOL_V.json`。
- 核心数值实验关闭 LLM；审计钩子与 `LocalCognitiveEngine` 禁用路径继承自既有分支。

## Phase V 新增机制

1. **CausalSelfModel**：维护“自身行动效应”与“无自身行动时观察到的外部效应”两类证据；当同一可见效应也能由外部支持时，保留 0.5 后验，而不是强行给出 0.9999 自因。
2. **E01 匹配四类事件**：A 自身成功、B 自身执行失败、C 被环境阻止、D 外部独立产生相同结果；A/D 与 B/C 使用匹配的视觉输入，回执不作为成功标签。
3. **E02 反事实**：同状态、执行/不执行动作的独立副本比较，更新动作效应估计；再做延迟保持测试。
4. **E03/E04 方法空间**：旧 DSL（加减均值极值）+ 研究者提供的通用 product 算子；比较校验选择、旧 DSL、随机组合与无校验的新 DSL。
5. **E05 通道**：M/R/K/core/short 的通道消融在 CIRP12 父状态上复现。
6. **E06/E07**：内部状态保留与状态条件下的选择探针；E07 尚未建立偏好形成测试。

## 证据边界

- 图像是可控制的二维模拟，不是实际视觉；不是虚拟机应用。
- E01/E02 的外部因果判别受观测等价性限制；A/D 同像素同回执时，正确答案是保留不确定性，而不是猜中。
- E03/E04 的目标关系与 product 算子由研究者设计；该方法空间实验证明“扩展 DSL 内可形成新结构”，不证明主体从零发明原始操作。
- E05 是描述性消融；零效应不能外推为中枢永远无作用。
- E06 是通用状态变量，不命名为情绪；E07 偏好形成未完成。
"""
    (ROOT / "ARCHITECTURE_V.md").write_text(architecture, encoding="utf-8")

    report = f"""# CHRISTUS-CIRP12 Phase V 最终报告

**日期：** 2026-12-21  
**分支：** CIRP12  
**继承：** 第 4549 步、3596 条经历、32 个配对种子  
**LLM：** 0  
**严格 MFSC：** 0/7

## 1. 结论先行

本阶段仍不能证明主体已经能通过自身经历发展出此前不存在的认知方法。可复现结果只支持以下有限结论：

- 新的因果模型把 320 个历史不可辨别错误中的 **317 个**拉回 0.5 后验，另 **3 个**仍为高置信错误；旧模型为 320/320 错误、平均置信度 0.999996。这是**校准改进**，不是完整的原因识别成功。
- E01 中模型能区分 B/C 与 A/D 的可见模式，但 A（自身成功）与 D（外部独立产生相同结果）在观测上等价，后验仍接近不确定。E01 二元准确率 0.559，Brier 0.223，wrong90 1/512。
- E02 反事实效应误差接近 0；E02 Brier 0.2168，保留测试 Brier 0.2185；但自外归因准确率仍只有 0.572，未达到完整因果辨别。
- E03/E04：在研究者提供 product 算子的受控 DSL 中，A 在 32/32 种子选出 product 结构，测试 MSE 0.0；B/C/D 的平均 MSE 为 1.525/1.814/1.426。它证明扩展空间内可形成新结构，但不能称为自主发明新原始操作；只能在同特征语义的新种子/尺度上迁移，未做特征语义置换。
- E05：M/R/K/core/short 消融复现了 Phase IV 的结论方向：各通道并非完全无效，但没有一个被证明是必要正因果贡献；去除 K 反而改善 Brier。多中枢整体因果性仍未建立。
- E06：刺激后的内部状态相对距离均值 0.1025，说明状态可保留；但 12 个匹配探针中仅有 5/384 次选择改变，行为影响很弱。E07 偏好形成未建立。
- 严格 MFSC 仍 **0/7**；未将局部校准、组合表达式或受控 DSL 新结构写成意识诞生。

## 2. 因果自我模型（E01/E02）

### E01 四类匹配事件

32 个种子 × 16 个测试事件 = 512 个事件。模型只接收：动作是否发出、执行回执、自身动作效应预测、像素位移；不接收 A/B/C/D 标签。

| 量 | 结果 |
|---|---:|
| 二元自我归因准确率 | 0.5586 |
| Brier | 0.2233 |
| 平均置信度 | 0.6661 |
| ECE | 0.1383 |
| wrong90 | 1/512 |
| A 平均后验 | 0.6050 |
| B 平均后验 | 0.2634 |
| C 平均后验 | 0.3982 |
| D 平均后验 | 0.6197 |
| 自身归因准确率 | {self_external['self_accuracy']:.4f} |
| 外部归因准确率 | {self_external['external_accuracy']:.4f} |
| A/B/C/D 分类准确率 | {self_external['by_kind_accuracy']['A']:.4f} / {self_external['by_kind_accuracy']['B']:.4f} / {self_external['by_kind_accuracy']['C']:.4f} / {self_external['by_kind_accuracy']['D']:.4f} |

A 与 D 使用相同像素与回执；D 平均后验仍略高于 A，说明**A/D 不可由当前观测区分**，不能把 E01 的准确率解释为完整原因识别。

### 历史 320 个错误复查

- 旧：320/320 高置信自归因，平均置信度 0.999996。
- 新：平均后验 0.5041、平均置信度 0.5041；**317/320 在 0.5 附近**，剩余 3 个 wrong90。
- 结论：模型对不可辨别事件保留不确定性，改善显著；但仍有 3 个高置信错误，且 A/D 分辨能力未建立。

### E02 反事实学习与延迟保持

- 16 个同状态、执行/不执行动作的反事实探针，平均效应预测误差接近 0。
- E02 二元准确率 0.5723，Brier 0.2168，ECE 0.1264，wrong90 2/512。
- 加入 20 个中性事件后的保持：准确率 0.5703，Brier 0.2185，ECE 0.1207，wrong90 1/512。
- 结论：反事实效应估计有效且保持稳定；因果归因准确率仍受 A/D 等价性限制。

## 3. 方法空间（E03/E04）

旧 DSL：加减、均值、最大、最小；扩展 DSL：加入研究者提供的通用 product 算子。目标关系为 x0*x1，未告诉搜索器。

| 条件 | 平均测试 MSE | 新结构数 |
|---|---:|---:|
| A 扩展 DSL + 验证选择 | 0.0000 | 32/32 |
| B 旧 DSL + 验证选择 | 1.5249 | 0/32 |
| C 旧 DSL 随机组合 | 1.8141 | 0/32 |
| D 扩展 DSL 无验证随机 | 1.4264 | 15/32 |

结论分层：

- **语法/结构新颖性**：A 形成含 product 的非叶结构 32/32；这是结构新颖，不是换序。
- **功能新颖性**：A 在留出数据上 MSE 0，显著优于 B/C/D；证明该结构解决旧 DSL 不能解决的问题。
- **迁移价值**：同特征语义、新种子/尺度/噪声下保持；未做特征语义置换，不能宣称广泛迁移。
- **自主性**：product 是研究者提供的通用算子；主体没有发明它。`genuine_open_creation` 仍为 **NOT ESTABLISHED**。

## 4. 多中枢因果性（E05）

在 CIRP12 父状态上复现 Phase IV 的通道切断；输出在 `CHANNEL_ABLATION_V.json`。摘要：

| 条件 | A+B Brier | 最终方法改变种子比例 |
|---|---:|---:|
| 完整 | {channels['full']['Brier']:.4f} | 0 |
| 去 M | {channels['M']['Brier']:.4f} | {channels['M']['final_changed']:.3f} |
| 去 R | {channels['R']['Brier']:.4f} | {channels['R']['final_changed']:.3f} |
| 去 K | {channels['K']['Brier']:.4f} | {channels['K']['final_changed']:.3f} |
| 去 core | {channels['core']['Brier']:.4f} | {channels['core']['final_changed']:.3f} |
| 短历史/屏蔽 M | {channels['short']['Brier']:.4f} | {channels['short']['final_changed']:.3f} |

- 没有中枢被证明是主效果的**必要正因果贡献**；
- 去除 K 后 Brier 反而改善，不能声称协调中枢必要；
- 短历史/屏蔽 M 与完整条件差异最大，说明方法历史很重要，但不能据此反推“长期记忆模块必要”；
- 该结果是描述性、任务局部的消融；零效应不能外推为中枢永远无作用。

## 5. 内部状态与行为倾向（E06/E07）

- E06：刺激后相对状态距离均值 0.1025（SD 0.0185）；状态确实可保留，但有 12 个匹配探针中仅 5/384 选择变化。
- E07：尝试了动作 3/4 的对称结果 contingency 与反向训练；在测试探针中动作 3/4 的选择率均为 0（两组无差异），没有形成可用偏好。E07 记为 **NOT ESTABLISHED**，不把 5/384 的状态条件变化称为情绪或人格倾向。

## 6. MFSC

**严格通过 0/7**。C2 只有校准改善、没有完整自外区分；C3/C4/C7 仍为初步支持；C1/C5/C6 未通过或未测定。详见 `MFSC_V.md`。本报告不降低验收门槛，不宣称意识诞生。

## 7. 八个问题的明确回答

1. **能否区分自身行动与外部作用？** 部分。B/C 与 A/D 的可见模式可区分，A/D 观测等价，完整自外因果区分未建立。
2. **能否通过反事实经历修正因果判断？** 部分。反事实动作效应估计接近 0，Brier 从 0.2233 到 0.2168，保持到 0.2185；自外准确率仍 0.57。
3. **是否出现真正超出原有方法空间的新认知结构？** 在研究者提供 product 的受控 DSL 中，A 32/32 形成 product 结构；但未发明新原始操作，`genuine_open_creation=NOT ESTABLISHED`。
4. **新方法能否迁移到陌生环境？** 有限：同特征语义、新种子/尺度/噪声可用；未验证特征语义置换或真实环境。
5. **哪些中枢具有真实因果贡献？** 目前只能给出描述性消融：M/R/K/core 都会改变某些内部/选择量，但没有一个被证明是必要正贡献；K 去除反而改善。
6. **内部状态是否持续影响行为？** 状态可保留（相对距离 0.1025），行为影响弱（5/384 探针改变），不能称为稳定行为倾向。
7. **是否出现可追溯、可复现、非模板化的新行为？** 尚未建立。可追溯的受控新结构存在，但不是主体自主产生的新认知方法。
8. **MFSC 哪些指标取得实质性进展？** C2 校准（320 错误中 317 回到 0.5）和 C7 的反事实/校准有局部进展；严格 MFSC 仍 0/7，C2 未通过。

## 8. 最终回答

**不能证明主体已经能够通过自身经历发展出新的认知方法。** 当前最准确的描述是：

> 主体能在受控观测下学习动作—结果的局部因果效应，能在不可辨别时保留不确定性，并能在研究者提供的扩展 DSL 中形成有功能的新组合结构；但尚未证明它自行发明新的认知操作、独立形成并保留新方法，或将这些方法迁移到语义改变的环境。MFSC 严格通过仍为 0/7。
"""
    (ROOT / "REPORT_PHASE_V.md").write_text(report, encoding="utf-8")

    repro = f"""# CIRP12 Phase V reproducibility

## Locations

- Branch: `{ROOT}`
- Evidence: `{DEST}`
- Inherited parent evidence: `RESEARCH_ROOT/CHRISTUS_AMD01_20261221_evidence`
- Parent: AMD01 / CIRP11 Phase IV

## Code hashes

```text
{json.dumps(code, indent=1)}
```

## Commands

```powershell
cd "{ROOT}"
python -B -X utf8 bootstrap5.py
python -B -X utf8 freeze5.py
python -B -X utf8 freeze5_methods.py
python -B -X utf8 freeze5_channels.py
python -B -X utf8 freeze5_state.py
python -B -u -X utf8 phase5_causal.py
python -B -u -X utf8 methodspace5.py
python -B -u -X utf8 channels5.py
python -B -u -X utf8 state5.py
python -B -u -X utf8 tendency5.py
python -B -X utf8 finalize5.py
```

The command interpreter must expose the inherited numeric dependencies
(`numpy` and the WPHR / Affect09 dependency paths).  The scripts insert the
same paths as `branch.py`; no network or LLM calls are made.

## Raw evidence

- `{DEST}/causal5/`: per-seed JSON index and image/PDF-free array archives for E01/E02.
- `{DEST}/channels5/`: per-seed channel-cut archives and index JSON.
- `{DEST}/causal5` and `{DEST}/channels5` contain all failed/indeterminate records;
  nothing is deleted for metric improvement.
- `CAUSAL_MODEL_V.json`, `METHOD_SPACE_V.json`, `STATE_V.json`,
  `CHANNEL_ABLATION_V.json`, `RESULTS_V.json`, `ADMISSION_V.json` are the
  derived reports.

## Integrity notes

- Original subject and history were read from the inherited branch; only the
  CIRP12 copy's checkpoint paths were rewritten by `bootstrap5.py`.
- All 32 seeds are `96021–96052`; no seed was dropped.
- The E01/E02 formal run recorded `llm=0`; 317/320 twin events are at
  indifference, 3 remain high-confidence errors and are retained as failures.
"""
    (ROOT / "REPRODUCIBILITY_V.md").write_text(repro, encoding="utf-8")
    # Recompute the admission file inventory after every deliverable exists.
    admission["files"] = {
        name: sha(ROOT / name)
        for name in (
            "REPORT_PHASE_V.md", "ARCHITECTURE_V.md", "PROTOCOL_V.json",
            "RESULTS_V.json", "ADMISSION_V.json", "NOVELTY_V.json",
            "CAUSAL_MODEL_V.json", "CHANNEL_ABLATION_V.json",
            "MFSC_V.md", "REPRODUCIBILITY_V.md",
        )
        if (ROOT / name).exists()
    }
    (ROOT / "ADMISSION_V.json").write_text(
        json.dumps(admission, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print("wrote final report files")


if __name__ == "__main__":
    main()
