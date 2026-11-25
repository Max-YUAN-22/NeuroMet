"""Export the completed UnitedMet and GAZE benchmarks as aggregate data and tables."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

STUDIES=("CPTAC","CPTAC_val","RC18","RC20")
SCOPES=("paper_specimen","strict_donor")
METHODS={"ridge":"Raw RNA Ridge","unitedmet":"UnitedMet",
         "v1_pathway":"GPR v1 Pathway","hierarchical":"GPR v2 Hierarchical","metaridge_rna":"MetaRidge RNA"}
MODES=("cohort","cohort_plus_targets")


def table(out, name, columns, rows):
    with (out/name).open("w",newline="") as f:
        writer=csv.writer(f,delimiter="\t",lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(["NA" if value is None else value for value in row] for row in rows)


def fmt(x):
    return f"{x:.5f}" if x is not None else "—"


def gain(x):
    return f"{x:+.5f}" if x is not None else "—"


def collect(predictions, gaze_path, published, out):
    out.mkdir(parents=True,exist_ok=True)
    scores={scope:json.loads((predictions/scope/"scored-once.json").read_text()) for scope in SCOPES}
    gaze=json.loads(gaze_path.read_text())
    with published.open(newline="") as f:
        prior={r["target"]:r for r in csv.DictReader(f)}
    data=[]
    author=[]
    schedule={}
    for scope in SCOPES:
        schedule[scope]={}
        for study in STUDIES:
            block=scores[scope][study]
            native=block["author_fig2_censored_specimen_score"]
            author.append([scope,study,native["targets"],native.get("mean_spearman"),
                native.get("median_spearman"),native.get("positive_bh_q_lt_0_1"),
                prior[study]["published_numeric_entries"],prior[study]["published_median"],prior[study]["well_predicted_percentage"]])
            log=json.loads((predictions/scope/study/"training.json").read_text())
            schedule[scope][study]=log
            for endpoint in ("common_support","gpr_mapped_common_support"):
                s=block[endpoint]
                for method,label in METHODS.items():
                    if method not in s.get("methods",{}):
                        continue
                    m=s["methods"][method]
                    ci=m.get("paired_delta_mean_95") or (None,None)
                    data.append([scope,endpoint,study,label,s["donors"],m["targets"],m["observations"],
                        m["mean_spearman"],m["median_spearman"],m["paired_delta_mean"],
                        m["paired_delta_median_spearman"],*ci])
    table(out,"comparators.tsv",["scope","endpoint","study","method","scoring_units","targets","observations",
        "mean_spearman","median_spearman","delta_mean_vs_ridge","delta_median_vs_ridge","delta_mean_ci95_low","delta_mean_ci95_high"],data)
    table(out,"unitedmet-author.tsv",["scope","study","rerun_scored_targets","rerun_mean_spearman",
        "rerun_median_spearman","rerun_positive_bh_q_lt_0_1","paper_numeric_targets","paper_median_spearman","paper_predicted_percent"],author)
    table(out,"gaze.tsv",["study","mode","specimens","targets","observations","mean_spearman","median_spearman","median_r2"],[
        [s,mode,*[gaze[s][mode][field] for field in ("specimens","targets","observations","mean_spearman","median_spearman","median_r2")]]
        for s in gaze for mode in MODES])
    (out/"training.json").write_text(json.dumps(schedule,indent=2,allow_nan=False)+"\n")
    per_target=json.dumps({"unitedmet":scores,"gaze":gaze},separators=(",",":"),allow_nan=False)
    (out/"target-scores.json.gz").write_bytes(gzip.compress(per_target.encode(),mtime=0))
    lines=["# 实测评分","",
        "所有方法在同一队列、同一范围和同一组可用标签上配对。跨队列汇总等权平均四个队列的指标。",
        "",
        "| 范围 | 方法 | 四队列平均的 mean ρ | 四队列平均的 median ρ | Δ mean ρ vs Ridge | 目标坐标总数 | 观测总数 |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for scope in SCOPES:
        for label in METHODS.values():
            group=[a for a in data if a[0]==scope and a[1]=="common_support" and a[3]==label]
            if len(group)!=len(STUDIES):
                continue
            m,md,d=[mean(a[c] for a in group) for c in (7,8,9)]
            n,mobs=[sum(a[c] for a in group) for c in (5,6)]
            lines.append(f"| {scope} | {label} | {fmt(m)} | {fmt(md)} | {gain(d)} | {n} | {mobs} |")
    lines.extend(["","## 逐队列的严格供体分数","",
        "| 查询 | 方法 | 供体 | 目标 / 观测 | Mean ρ | Median ρ | Δ mean ρ vs Ridge | 供体配对 95% CI |",
        "|---|---|---:|---:|---:|---:|---:|---:|"])
    for scope,endpoint,study,label,donors,targets,observations,rho,med,delta,_,low,high in data:
        if scope=="strict_donor" and endpoint=="common_support":
            ci=f"[{gain(low)}, {gain(high)}]" if low is not None else "—"
            lines.append(f"| {study} | {label} | {donors} | {targets} / {observations} | {fmt(rho)} | {fmt(med)} | {gain(delta)} | {ci} |")
    lines.extend(["","## UnitedMet 作者指标复跑","",
        "严格范围在通过身份筛选的标本上复算作者删失排名。上面的共同支持成绩按供体聚合。",
        "",
        "| 范围 | 查询 | 本次 median ρ | 论文 median ρ | 本次正相关 BH q<0.1 / 有效目标 | 论文比例 |",
        "|---|---|---:|---:|---:|---:|"])
    for scope,study,n,_,med,pos,_,published_med,pct in author:
        lines.append(f"| {scope} | {study} | {fmt(med)} | {fmt(float(published_med))} | {pos} / {n} | {float(pct):.2f}% |")
    lines.extend(["","## GAZE 官方 checkpoint","",
        "| 查询 | 冻结 checkpoint | 标本 | 目标 / 观测 | Mean ρ | Median ρ | Median R² |",
        "|---|---|---:|---:|---:|---:|---:|"])
    for study in gaze:
        for mode in MODES:
            b=gaze[study][mode]
            lines.append(f"| {study} | {mode} | {b['specimens']} | {b['targets']} / {b['observations']} | {fmt(b['mean_spearman'])} | {fmt(b['median_spearman'])} | {fmt(b['median_r2'])} |")
    lines.extend(["","[全部同支持结果和 GPR 映射子集](comparators.tsv) · [逐目标统计](target-scores.json.gz) · [训练日志及 ELBO](training.json)",""])
    (out/"results.md").write_text("\n".join(lines))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("predictions","gaze-path","published","out"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    collect(**vars(parser.parse_args()))
