import csv
import json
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
                          parameters=row["parameters"],dense_parameters=row["dense_parameters"],source="experiments/runs/"+c["name"]+".json"))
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
        "传统基线组合 FuxiCTR 的 DIN 和 DCNv2。RankMixer 将目标注意力摘要与静态字段重排，再应用逐 token 前馈网络。谱模型对有效历史与静态表示施加 FP32 奇异值幂变换。值分支保留输入表示。谱注意力覆盖全部历史位置。全混合矩阵作用于每层接受历史信息后的 8 个特征 token，快手另含 1 个视觉交叉 token。联合消融同时移除参数全混合与 GLU。","","![结构图](figures/architecture.png)","",
        "## 3. 实验协议","","官方数据面板使用冻结编码。两张 GPU 共用有效批量 8192。前 5% 计划步数线性预热，随后余弦衰减。验证 AUC 连续两轮未创新高即停止，最多 12 轮。每次训练仅用验证 AUC 选择权重。各模型的微批量依据实测吞吐选取。淘宝典型历史上限 50，快手正负历史各截断至 100。","","## 4. 主结果与显著性","",
        f"已收录 {completed} / {TOTAL} 次独立训练。表中 AUC、gAUC 和 Logloss 为所选权重在官方测试集的实测值。","","|数据集|模型|尺度|种子|变体|AUC|gAUC|Logloss|轮数|","|---|---|---|---:|---|---:|---:|---:|---:|"]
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
    subprocess.run([sys.executable,"scripts/plot_metrics.py"],check=True)
    path=docs/"ranking-report.md"
    path.with_suffix(".tmp").write_text("\n".join(paragraphs)+"\n")
    path.with_suffix(".tmp").replace(path)
    (docs/f"phase-{completed}.md").write_text(path.read_text())
    if completed==TOTAL:
        if len(paired)!=3: raise RuntimeError("missing paired tests")
        atomic_json(out/"summary.json",{"complete":True,"runs":completed,"selection":winners,"paired":paired,"ledger":str(ledger),"report":str(path)})
