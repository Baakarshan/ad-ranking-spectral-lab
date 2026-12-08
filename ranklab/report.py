import csv
import json
import hashlib
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel
from .io import atomic_json
from .plan import TAOBAO, SEEDS, TOTAL


def numeric(x):
    return "—" if x is None else f"{x:.5f}"


def compare(runs,winners):
    records={}
    for domain in (TAOBAO,):
        for metric in ("auc","gauc","logloss"):
            paired=[]
            for s in SEEDS:
                values={}
                for row in runs:
                    cfg=row["config"]
                    if cfg["domain"]==domain and cfg["seed"]==s and cfg["scale"]=="base" and cfg["variant"]=="full":
                        values[cfg["model"]]=row["test"][metric]
                if winners.get(domain) in values and "Spectral" in values:
                    paired.append([values[winners[domain]],values["Spectral"]])
            if len(paired)==3 and all(x is not None for pair in paired for x in pair):
                base,model=np.array(paired).T
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    value=float(ttest_rel(model,base).pvalue)
                records[domain+"-"+metric]={"metric":metric,"domain":domain,"baseline":winners[domain],"pairs":paired,"seeds":list(SEEDS),
                      "mean_delta":float((model-base).mean()),"sd_delta":float((model-base).std(ddof=1)),"p":value if np.isfinite(value) else None}
    return records


def policy_tables(runs, out):
    panels = {}
    for row in runs:
        cfg = row["config"]
        if cfg["model"] != "Spectral" or cfg["variant"] == "no-spectrum":
            continue
        label = (cfg["domain"], cfg["scale"])
        if label not in panels:
            path = out/"operator-policy"/("-".join(label) + ".json")
            policy = json.loads(path.read_text())
            policy_hash = hashlib.sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
            panels[label] = policy, policy_hash
        policy, policy_hash = panels[label]
        if row["operator"] != policy["selected"] or row["operator_policy_sha256"] != policy_hash:
            raise ValueError(f"Spectral weights used a different operator policy for {label}")
    lines = [
        "", "### 真实填充批量的算子校验", "",
        "每步包含前向、反向和参数更新。序列 Gram 在事件流上计算 FP32 谱变换；另一实现对序列使用 SDPA，在有效交互槽上计算谱变换。"
        "两种实现均在固定请求上提取有效事件之间的注意力分数，离线计算各层 ferank。表中稳定试验的吞吐为双卡合计，显存为两卡中的单卡峰值。失败试验保留报错卡的局部记录。", "",
        "| 域 / 尺度 | 算子 | 每卡微批 | 完成步 | 含填充步 | 样本/s | ms/步 | 峰值 GiB | 运行状态 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|"
    ]
    header=lines[-2:]
    for label, (policy, _) in panels.items():
        stable = [t for t in policy["trials"] if t["operator"] == policy["selected"] and t.get("status") == "stable"
                  and t.get("micro") == policy.get("selected_micro") and t.get("steps") == t.get("steps_with_padding") == 100]
        if not stable:
            raise ValueError(f"Selected operator lacks 100 verified padded updates for {label}")
        for trial in policy["trials"]:
            steps = trial.get("steps", 0)
            seconds = trial.get("seconds")
            peak = trial.get("peak_bytes")
            status = trial.get("error_kind") or trial["status"]
            if trial in stable: status += "（采用）"
            values = ["/".join(label),trial["operator"],trial["micro"],steps,trial.get("steps_with_padding",0),
                      numeric(trial.get("rows_per_second")),numeric(seconds*1000/steps if seconds is not None and steps else None),
                      numeric(peak/2**30 if peak is not None else None),status]
            lines.append("|"+"|".join(map(str,values))+"|")
        if policy.get("excluded"):
            lines.append("")
            lines.append("正式运行中排除的算子见该尺度的校验记录。")
            lines.append("")
        lines.append("")
        lines.append(f"本组冻结算子为 {policy['selected']}。[校验记录](../experiments/operator-policy/{'-'.join(label)}.json)")
        lines.append("")
        if label != next(reversed(panels)):
            lines.extend(header)
    return lines


def coupling_comparison(runs):
    matched = {r["config"]["variant"]:r for r in runs if r["config"]["domain"]=="KuaiVideo_x1"
               and r["config"]["model"]=="Spectral" and r["config"]["seed"]==2026 and r["config"]["scale"]=="base"}
    if "legacy-joint" not in matched:
        return []
    full, legacy = matched["full"], matched["legacy-joint"]
    lines = ["", "### 快手等槽结构对照", "",
             "两组使用相同面板、宽度、层数、种子及算子。下表的差值为逐层反哺后重读减去原联合更新。此项为单种子。", "",
             "| 指标 | 逐层反哺重读 | 原联合更新 | 差值 |","|---|---:|---:|---:|"]
    def add(name, a, b):
        lines.append(f"|{name}|{numeric(a)}|{numeric(b)}|{numeric(a-b if a is not None and b is not None else None)}|")
    for key in ("auc","gauc","logloss"):
        add(key, full["test"][key], legacy["test"][key])
    for batch in (1,64,512):
        def latency(r):
            return next((v.get("p50_ms") for v in r["efficiency"]["latency"] if v["mode"]=="eager" and v["batch"]==batch), None)
        add(f"B{batch} P50 ms",latency(full),latency(legacy))
    return lines


def publish(completed,configs):
    out=Path("experiments")
    docs=Path("docs")
    docs.mkdir(exist_ok=True)
    runs=[]
    for c in configs[:completed]:
        row=json.loads((out/"runs"/(c["name"]+".json")).read_text())
        if row["config"]!=c or not row["complete"] or row["test"]["rows"]!=row["data_rows"]["test"]:
            raise ValueError("incomplete or mismatched receipt")
        runs.append(row)
    winners=json.loads((out/"validation-selection.json").read_text())
    paired=compare(runs,winners)
    records=[]
    for row in runs:
        c=row["config"]
        records.append(dict(domain=c["domain"],model=c["model"],scale=c["scale"],seed=c["seed"],variant=c["variant"],
                          val_auc=row["best_validation_auc"],**row["test"],epochs=len(row["history"]),seconds=row["training_seconds"],
                          parameters=row["parameters"],dense_parameters=row["dense_parameters"],operator=row.get("operator"),operator_policy_sha256=row.get("operator_policy_sha256"),source="experiments/runs/"+c["name"]+".json"))
    ledger=out/"results_ledger.csv"
    with ledger.with_suffix(".tmp").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
        f.flush()
        os.fsync(f.fileno())
    ledger.with_suffix(".tmp").replace(ledger)
    atomic_json(out/"paired-tests.json",paired)
    paragraphs=["# 广告精排统一建模与谱诊断实验报告","","## 1. 问题定义","",
        "在淘宝广告点击与快手视频反馈预测上，测量不同交互结构的排序精度、表征谱与单批推理时间。","","## 2. 方法与理论依据","",
        "传统基线组合 FuxiCTR 的 DIN 和 DCNv2。RankMixer 将目标注意力摘要与静态字段重排，再应用逐 token 前馈网络。谱模型每层保留事件表示。10 个交互槽向序列提供上下文，随后两个读出槽重新读取该层事件，再执行池内全混合与 GLU。淘宝屏蔽两个视觉槽。快手同时比较匹配槽数的联合更新方式。联合消融同时移除参数全混合与 GLU。","","![结构图](figures/architecture.png)","",
        "## 3. 实验协议","","官方数据面板使用冻结编码。两张 GPU 共用有效批量 8192。前 5% 计划步数线性预热，随后余弦衰减。验证 AUC 连续两轮未创新高即停止，最多 12 轮。每次训练仅用验证 AUC 选择权重。各模型的微批量依据实测吞吐选取。淘宝典型历史上限 50，快手正负历史各截断至 100。","","## 4. 主结果与显著性","",
        f"已收录 {completed} / {TOTAL} 次独立训练。表中 AUC、gAUC 和 Logloss 为所选权重在官方测试集的实测值。","","|数据集|模型|尺度|种子|变体|AUC|gAUC|Logloss|轮数|","|---|---|---|---:|---|---:|---:|---:|---:|"]
    protocol_end = paragraphs.index("## 4. 主结果与显著性")
    paragraphs[protocol_end:protocol_end] = policy_tables(runs,out) + [""]
    for r in records:
        formatted=[]
        for k in ("auc","gauc","logloss"):
            value=r[k]
            comparable=[v[k] for v in records if v["domain"]==r["domain"] and v["seed"]==2026 and v["variant"]=="full" and v["scale"]=="base" and v[k] is not None]
            top=sorted(set(comparable),reverse=k!="logloss")[:2]
            cell=numeric(value)
            if r["seed"]==2026 and r["variant"]=="full" and r["scale"]=="base" and value in top:
                cell=f"**{cell}**" if value==top[0] else f"<u>{cell}</u>"
            formatted.append(cell)
        paragraphs.append("|"+"|".join(map(str,[r["domain"],r["model"],r["scale"],r["seed"],r["variant"],*formatted,r["epochs"]]))+"|")
    paragraphs+=["","淘宝域在种子 2026 的验证集上锁定最强基线。快手域报告单种子消融。3 个匹配种子完成后计算双侧配对 t 检验。"]
    for v in paired.values():
        paragraphs.append(f"- {v['domain']} 的 {v['metric']} 对照 {v['baseline']}，均值差 {v['mean_delta']:+.5f}，差值标准差 {v['sd_delta']:.5f}，双侧 p 为 {numeric(v['p'])}。")
    paragraphs+=["","## 5. 谱机理与消融","","同一固定样本测量稳定秩与归一化奇异值熵。源模型不存在方阵注意力分数的层以缺测表示。不同模型可能使用不同数量的 token，因此稳定秩同时受实际矩阵尺寸影响。单独的谱轨迹无法建立因果关系。","","![秩轨迹](figures/ranks.png)","","![缩放](figures/scaling.png)","","## 6. 效率与局限性","",
        "各组记录实测稠密参数量。缩放图只对实有多种子结果绘制标准差。固定批量 1、64、512，以 CUDA 同步测量预热后的端到端模型前向。CPU 编码与主机到设备复制单列于训练耗时口径之外。分解及逐元素算子可能不在 PyTorch FLOPs 统计覆盖范围内。",
        "","![延迟](figures/latency.png)","","完整数值见 [实验账本](../experiments/results_ledger.csv) 与 [配对检验](../experiments/paired-tests.json)。"]
    comparison_at = paragraphs.index("## 6. 效率与局限性")
    paragraphs[comparison_at:comparison_at] = coupling_comparison(runs) + [""]
    subprocess.run([sys.executable,"scripts/plot_metrics.py"],check=True)
    path=docs/"ranking-report.md"
    path.with_suffix(".tmp").write_text("\n".join(paragraphs)+"\n")
    path.with_suffix(".tmp").replace(path)
    (docs/f"phase-{completed}.md").write_text(path.read_text())
    if completed==TOTAL:
        if len(paired)!=3: raise RuntimeError("missing paired tests")
        atomic_json(out/"summary.json",{"complete":True,"runs":completed,"selection":winners,"paired":paired,"ledger":str(ledger),"report":str(path)})
