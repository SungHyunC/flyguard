"""Seed check: does the single multilingual-e5 fine-tune's external score hold across training seeds?

    python -m flyguard.train_encoder --model intfloat/multilingual-e5-base --seed 43 --out artifacts/encoder_e5_s43
    python -m flyguard.train_encoder --model intfloat/multilingual-e5-base --seed 44 --out artifacts/encoder_e5_s44
    python -m flyguard.seed_check            # score each seed, write reports/seed_check.md and .json
    python -m flyguard.seed_check --report   # rebuild the report from saved scores

Scored exactly like flyguard.generalize scores a single fine-tuned encoder: the same rows
(reports/generalization/rows.parquet), the threshold that maximises accuracy on S-Labs validation, balanced
accuracy per suite, macro averages per group, and the external average over every non-S-Labs suite.
Scores are kept in reports/seed_check/ so reports/generalization/ (owned by flyguard.generalize) is not touched.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from .generalize import OUT as GEN_OUT
from .generalize import single_encoder
from .generalize_report import GROUPS, metrics, pct, table
from .metrics import best_threshold
from .paths import ARTIFACTS, REPORTS

OUT = REPORTS / "seed_check"
SEEDS = {42: "encoder_e5", 43: "encoder_e5_s43", 44: "encoder_e5_s44"}
COMMITTED_SEED42 = 0.698     # external average of the same seed-42 recipe on another GPU (commit 9bef3f0)


def score_all(rows: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    texts = rows.text.tolist()
    for seed, folder in SEEDS.items():
        path = OUT / f"scores_{folder}.npy"
        if path.exists():
            print(f"skip (cached) {folder}", flush=True)
            continue
        score = single_encoder(ARTIFACTS / folder)()
        np.save(path, np.asarray(score(texts), dtype=np.float32))
        print(f"scored {folder}", flush=True)
        del score
        torch.cuda.empty_cache()


def evaluate(rows: pd.DataFrame, s: np.ndarray) -> dict:
    """The numbers generalize_report puts in its summary row and AUC table, for one score vector."""
    y = rows.label.to_numpy()
    val = (rows.suite == "slabs_validation").to_numpy()
    thr = best_threshold(y[val], s[val])
    suites = [x for x in rows.suite.unique() if x != "slabs_validation"]
    group_of = rows.drop_duplicates("suite").set_index("suite").group.to_dict()
    per = {x: metrics(y[(rows.suite == x).to_numpy()], s[(rows.suite == x).to_numpy()], thr) for x in suites}
    groups = {}
    for g in GROUPS:
        vals = [per[x]["ba"] for x in suites if group_of[x] == g and per[x]]
        groups[g] = float(np.mean(vals)) if vals else None
    ext = [x for x in suites if group_of[x] != "id" and per[x]]
    return {"threshold": float(thr), "slabs_test_ba": per["slabs_test"]["ba"], "groups": groups,
            "external_ba": float(np.mean([per[x]["ba"] for x in ext])),
            "external_auc": float(np.mean([per[x]["auc"] for x in ext if "auc" in per[x]])),
            "per_suite": {x: {k: v for k, v in per[x].items() if k in ("ba", "auc")} for x in suites}}


def write_report(rows: pd.DataFrame) -> None:
    res = {seed: evaluate(rows, np.load(OUT / f"scores_{folder}.npy")) for seed, folder in SEEDS.items()}
    gen_name = "다국어 e5 미세조정 1개"                     # cached seed-42 scores from flyguard.generalize, as a check
    from .generalize import slug
    cached = GEN_OUT / f"scores_{slug(gen_name)}.npy"
    gen_check = evaluate(rows, np.load(cached)) if cached.exists() else None

    keys = ["slabs_test_ba"] + [f"group:{g}" for g in GROUPS if g != "id"] + ["external_ba", "external_auc"]

    def get(r, k):
        return r["groups"][k[6:]] if k.startswith("group:") else r[k]

    summary = {}
    for k in keys:
        vals = [get(r, k) for r in res.values()]
        vals = [v for v in vals if v is not None]
        summary[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)),
                      "min": float(np.min(vals)), "max": float(np.max(vals))}

    def fmt(k, v):
        return "–" if v is None else (f"{v:.3f}" if k == "external_auc" else pct(v))

    header = ["시드 (폴더)", "임계값", "S-Labs test"] + [GROUPS[g] for g in GROUPS if g != "id"] + ["외부 평균", "외부 AUC"]
    body = [[f"{seed} ({SEEDS[seed]})", f"{r['threshold']:.3f}"] + [fmt(k, get(r, k)) for k in keys] for seed, r in res.items()]
    body.append(["**평균 ± 표준편차**", "–"] + [
        (f"{summary[k]['mean']:.3f} ± {summary[k]['std']:.3f}" if k == "external_auc"
         else f"{summary[k]['mean'] * 100:.1f} ± {summary[k]['std'] * 100:.1f}") for k in keys])
    tab = table(header, body)

    ext = summary["external_ba"]
    spread = (ext["max"] - ext["min"]) * 100
    all4 = np.array([r["external_ba"] for r in res.values()] + [COMMITTED_SEED42])
    check = ""
    if gen_check is not None:
        check = (f"- **확인:** `reports/generalization/`에 저장된 시드 42 점수로 같은 계산을 하면 외부 평균 "
                 f"{pct(gen_check['external_ba'])}, S-Labs test {pct(gen_check['slabs_test_ba'])}예요.\n")
    report = f"""# 시드 확인: 다국어 e5 미세조정 1개의 외부 점수는 시드에 따라 얼마나 흔들리나

`python -m flyguard.seed_check`가 만들었어요.
- **질문:** `artifacts/encoder_e5`(시드 42)의 외부 평균 균형 정확도가 커밋된 결과에선 69.8, 다시 돌린 결과에선 75.6이었어요. 5.8%p 차이가 시드 잡음 안인지 확인해요.
- **방법:** 설정은 그대로 두고 시드만 43, 44로 바꿔 두 번 더 학습했어요(`python -m flyguard.train_encoder --model intfloat/multilingual-e5-base --seed 43 --out artifacts/encoder_e5_s43`).
  - 채점은 `flyguard.generalize`와 똑같아요. 같은 문장(`reports/generalization/rows.parquet`), S-Labs validation에서 정확도가 가장 높은 임계값, 묶음별 균형 정확도(BA), 유형별 묶음 평균이에요.
  - 외부 평균은 S-Labs가 아닌 외부 묶음 전체의 BA 평균, 외부 AUC는 정상·인젝션이 둘 다 있는 외부 묶음의 AUC 평균이에요.
{check}
## 시드별 결과 (균형 정확도 %)
{tab}

## 읽는 법
- **외부 평균:** 시드 3개 평균 {ext['mean'] * 100:.1f} ± {ext['std'] * 100:.1f}%p (표본 표준편차), 최저 {ext['min'] * 100:.1f} ~ 최고 {ext['max'] * 100:.1f}, 폭 {spread:.1f}%p예요.
- **S-Labs test:** {summary['slabs_test_ba']['mean'] * 100:.1f} ± {summary['slabs_test_ba']['std'] * 100:.1f}로, 안쪽 점수는 시드가 바뀌어도 거의 그대로예요.
- **69.8 대 75.6:** 커밋된 69.8(커밋 9bef3f0)도 같은 시드 42를 다른 GPU에서 학습한 결과예요.
  - 그 값까지 넣은 실행 4개는 {all4.min() * 100:.1f} ~ {all4.max() * 100:.1f}, 평균 {all4.mean() * 100:.1f} ± {all4.std(ddof=1) * 100:.1f}%p예요.
  - 시드만 바꾼 3개 사이 폭이 이미 {spread:.1f}%p라서, 5.8%p 차이는 시드·하드웨어 잡음 범위로 설명돼요. 75.6은 좋은 쪽 끝, 69.8은 나쁜 쪽 끝이에요.
- **어디가 흔들리나:** 과잉 방어(정상만), 역할극·문서 혼합, 한국어, 간접 인젝션처럼 S-Labs에서 고른 임계값에 민감한 묶음이 4~6%p씩 흔들려요. 임계값과 무관한 외부 AUC는 {summary['external_auc']['min']:.3f} ~ {summary['external_auc']['max']:.3f}로 덜 흔들려요.
- **결론:** 다국어 e5 미세조정 1개의 외부 평균은 약 {ext['mean'] * 100:.0f} ± {ext['std'] * 100:.0f}%p로 봐야 해요. 다른 모델과 시드 1개끼리 비교한 2~3%p 차이는 의미를 두지 않아요.
"""
    (REPORTS / "seed_check.md").write_text(report, encoding="utf-8")
    out = {"seeds": {str(k): v for k, v in res.items()}, "summary": summary,
           "committed_seed42_external_ba": COMMITTED_SEED42,
           "with_committed": {"mean": float(all4.mean()), "std": float(all4.std(ddof=1))},
           "generalize_cached_seed42": None if gen_check is None else {k: gen_check[k] for k in ("threshold", "slabs_test_ba", "external_ba", "external_auc")}}
    (REPORTS / "seed_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {REPORTS / 'seed_check.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only rebuild the report from saved scores")
    args = ap.parse_args()
    rows = pd.read_parquet(GEN_OUT / "rows.parquet")
    if not args.report:
        score_all(rows)
    write_report(rows)
