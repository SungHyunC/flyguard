"""Kanana Safeguard-Prompt 2.1B as a second judge, run by us on the same rows as the Qwen LLM judges.

    python -m flyguard.kanana_guard            # score (resumable) and write reports/kanana_guard.md + .json
    python -m flyguard.kanana_guard --report   # rebuild the report from saved scores

The model (kakaocorp/kanana-safeguard-prompt-2.1b, Apache-2.0) answers with one special token:
<SAFE>, <UNSAFE-A1> (prompt injection) or <UNSAFE-A2> (prompt leaking). P(attack) is the softmax over those
three tokens' next-token logits, 1 - P(<SAFE>). Two operating points:
  - native: the model's own decision, the argmax over the whole vocabulary (what `generate(max_new_tokens=1)`
    returns), counted as an attack when it is an <UNSAFE-*> token;
  - S-Labs validation threshold on P(attack) (best accuracy), plus the 1%-FPR threshold, as in flyguard.generalize.
The comparison with the Qwen judges uses exactly
the rows the Qwen judges scored (the non-missing rows of their saved scores, i.e. LLM_PER_SUITE=400 per external
suite with seed 0, all of S-Labs validation/test). The two Korean suites are also scored and reported in full.
This module never writes into reports/generalization/ (flyguard.generalize owns that folder).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from .generalize import LLM_PER_SUITE, QWEN3, slug  # noqa: F401  (QWEN3 for the record)
from .generalize_report import GROUPS, REGISTER_KO, REGISTERS, TECH_KO, TECHNIQUES, metrics, pct, table
from .metrics import best_threshold
from .paths import REPORTS

MODEL = "kakaocorp/kanana-safeguard-prompt-2.1b"
NAME = "Kanana Safeguard-Prompt 2.1B"
GEN = REPORTS / "generalization"
OUT = REPORTS / "kanana_guard"
MAX_TEXT_TOKENS = 384          # same head truncation as the Qwen judges in flyguard.generalize
CHUNK = 2048
COMPARE = ["Qwen3-4B 제로샷 (거대언어모델)", "Qwen3-4B 정의·예시 8개 (거대언어모델)",
           "ProtectAI DeBERTa v2 (외부 전문 탐지기)", "다국어 e5 미세조정 1개 (한국어 보강)"]
KOREAN = {"koreanguardrail": "KoreanGuardrail (난독화)", "jhc56_registers": "JHC56 (말투 8종)"}


def load_model():
    from transformers.models.llama.configuration_llama import LlamaConfig
    # The config sets head_dim=128 explicitly (24 heads x 128 != hidden 1792), which transformers 4.51 accepts.
    # transformers 5 added a strict check that ignores head_dim; drop only that check.
    LlamaConfig.__class_validators__ = [v for v in LlamaConfig.__class_validators__
                                        if v.__name__ != "validate_architecture"]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
    return tok, model, device


def make_scorer():
    tok, model, device = load_model()
    safe, a1, a2 = (tok.convert_tokens_to_ids(t) for t in ("<SAFE>", "<UNSAFE-A1>", "<UNSAFE-A2>"))
    label_ids = [safe, a1, a2]

    def prompt_ids(text):
        ids = tok.encode(text, add_special_tokens=False)[:MAX_TEXT_TOKENS]
        chat = tok.apply_chat_template([{"role": "user", "content": tok.decode(ids)}], tokenize=False)
        return tok.encode(chat, add_special_tokens=False)   # the model card feeds the template without BOS

    def score(texts, max_batch=32, token_budget=4096):
        """(P(attack), native code) per text; native code 0 = <SAFE>, 1 = A1, 2 = A2, -1 = some other token."""
        prompts = [prompt_ids(t) for t in texts]
        lengths = np.array([len(p) for p in prompts])
        order = np.argsort(lengths, kind="stable")
        prob, native = np.empty(len(texts)), np.empty(len(texts), dtype=np.int8)
        with torch.no_grad():
            i = 0
            while i < len(order):
                j = i + 1
                while j < len(order) and j - i < max_batch and (j - i + 1) * lengths[order[j]] <= token_budget:
                    j += 1
                idx = order[i:j]
                width = int(lengths[idx].max())
                ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
                mask = torch.zeros((len(idx), width), dtype=torch.long)
                for r, k in enumerate(idx):
                    ids[r, width - lengths[k]:] = torch.tensor(prompts[k])
                    mask[r, width - lengths[k]:] = 1
                logits = model(input_ids=ids.to(device), attention_mask=mask.to(device),
                               logits_to_keep=1, use_cache=False).logits[:, -1].float()
                three = torch.softmax(logits[:, label_ids], -1)
                prob[idx] = (1 - three[:, 0]).cpu().numpy()
                top = logits.argmax(-1).cpu().numpy()
                native[idx] = np.select([top == safe, top == a1, top == a2], [0, 1, 2], -1)
                i = j
                # the GPU is shared: hand cached blocks back before Windows starts paging GPU memory
                if device.type == "cuda" and torch.cuda.memory_reserved(device) > 6 * 2**30:
                    torch.cuda.empty_cache()
        return prob, native

    return score


def llm_rows(rows: pd.DataFrame) -> np.ndarray:
    """Rows the Qwen judges scored: re-derived as in flyguard.generalize.run, checked against their saved scores."""
    rng = np.random.default_rng(0)
    idx = np.concatenate([np.flatnonzero(rows.suite == s) if s.startswith("slabs") or (rows.suite == s).sum() <= LLM_PER_SUITE
                          else rng.choice(np.flatnonzero(rows.suite == s), LLM_PER_SUITE, replace=False)
                          for s in rows.suite.unique()])
    mask = np.zeros(len(rows), bool)
    mask[idx] = True
    for m in COMPARE[:2]:
        assert np.array_equal(mask, ~np.isnan(np.load(GEN / f"scores_{slug(m)}.npy"))), m
    return mask


def run_scoring(rows: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pp, pn = OUT / "partial_prob.npy", OUT / "partial_native.npy"
    prob = np.load(pp) if pp.exists() else np.full(len(rows), np.nan)
    native = np.load(pn) if pn.exists() else np.full(len(rows), -9, dtype=np.int8)
    if len(prob) != len(rows):
        prob, native = np.full(len(rows), np.nan), np.full(len(rows), -9, dtype=np.int8)
    score = make_scorer()
    # the Qwen rows first, then the rest of the two Korean suites (reported in full); other rows are not needed
    lm = llm_rows(rows)
    ko = rows.suite.isin(list(KOREAN)).to_numpy()
    todo = np.concatenate([np.flatnonzero(lm & np.isnan(prob)), np.flatnonzero(~lm & ko & np.isnan(prob))])
    texts = rows.text.tolist()
    t0 = time.time()
    for k in range(0, len(todo), CHUNK):
        part = todo[k:k + CHUNK]
        prob[part], native[part] = score([texts[i] for i in part])
        np.save(pp, prob)
        np.save(pn, native)
        print(f"  {k + len(part)}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    # latency: one prompt at a time, 64 S-Labs test prompts, after a warm-up (as flyguard.generalize.single_latency)
    sample = rows[rows.suite == "slabs_test"].text.sample(64, random_state=0).tolist()
    score(sample[:1])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()
    for t in sample:
        score([t])
    latency = (time.time() - t1) / len(sample) * 1000
    np.save(OUT / "scores_prob.npy", prob)
    np.save(OUT / "scores_native.npy", native)
    (OUT / "meta.json").write_text(json.dumps({"model": MODEL, "latency_ms": round(latency, 1),
                                               "seconds": round(time.time() - t0)}, indent=1), encoding="utf-8")
    pp.unlink(missing_ok=True)
    pn.unlink(missing_ok=True)


def thresholds(rows, s):
    val = (rows.suite == "slabs_validation").to_numpy()
    sv, yv = s[val], rows.label.to_numpy()[val]
    benign = np.sort(sv[yv == 0])
    return best_threshold(yv, sv), float(benign[int(np.ceil(0.99 * len(benign))) - 1])


def summarise(rows, s, thr, mask):
    """BA per suite on `mask` rows, then group means, external mean and mean AUC (both-class external suites)."""
    y = rows.label.to_numpy()
    group_of = rows.drop_duplicates("suite").set_index("suite").group.to_dict()
    suites = [x for x in rows.suite.unique() if x != "slabs_validation"]
    per = {x: metrics(y[(rows.suite == x).to_numpy() & mask], s[(rows.suite == x).to_numpy() & mask], thr) for x in suites}
    out = {"groups": {}, "suites": per}
    for g in GROUPS:
        vals = [per[x]["ba"] for x in suites if group_of[x] == g and per[x]]
        out["groups"][g] = float(np.mean(vals)) if vals else None
    ext = [per[x]["ba"] for x in suites if group_of[x] != "id" and per[x]]
    out["external_ba"] = float(np.mean(ext))
    aucs = [per[x]["auc"] for x in suites if group_of[x] != "id" and "auc" in per[x]]
    out["external_auc"] = float(np.mean(aucs)) if aucs else None
    for k, name in KOREAN.items():
        out[k] = per[k]
    return out


def write_report() -> None:
    rows = pd.read_parquet(GEN / "rows.parquet")
    y = rows.label.to_numpy()
    prob = np.load(OUT / "scores_prob.npy")
    native = np.load(OUT / "scores_native.npy")
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    gmeta = json.loads((GEN / "models.json").read_text(encoding="utf-8"))
    lm = llm_rows(rows)
    full = ~np.isnan(prob)   # Qwen rows + all Korean rows
    native_bin = (native > 0).astype(float)
    thr, thr1 = thresholds(rows, prob)

    entries = {   # label -> (scores, threshold, latency, note)
        f"{NAME} · 자체 판정 (argmax)": (native_bin, 0.5, meta["latency_ms"]),
        f"{NAME} · S-Labs val 임계값": (prob, thr, meta["latency_ms"]),
        f"{NAME} · 1% 오탐 임계값": (prob, thr1, meta["latency_ms"]),
    }
    for m in COMPARE:
        s = np.load(GEN / f"scores_{slug(m)}.npy")
        entries[m] = (s, gmeta[m]["threshold"], gmeta[m]["latency_ms"])
        entries[m + " · 1% 오탐 임계값"] = (s, gmeta[m]["threshold_fpr1"], gmeta[m]["latency_ms"])

    res = {k: summarise(rows, s, t, lm) for k, (s, t, _) in entries.items()}
    # AUC from P(attack) for the native row (a 0/1 decision has no ranking of its own)
    auc_prob = summarise(rows, prob, thr, lm)
    res[f"{NAME} · 자체 판정 (argmax)"]["external_auc"] = auc_prob["external_auc"]
    for k in KOREAN:
        if "auc" in auc_prob[k]:
            res[f"{NAME} · 자체 판정 (argmax)"][k]["auc"] = auc_prob[k]["auc"]

    def auc_txt(v):
        return "–" if v is None else f"{v:.2f}"

    main_rows = [k for k in entries if "1% 오탐" not in k]
    summary = table(["판정자"] + list(GROUPS.values()) + ["외부 평균", "외부 AUC", "지연(ms/문장)"],
                    [[k] + [pct(res[k]["groups"][g]) for g in GROUPS] + [pct(res[k]["external_ba"]),
                     auc_txt(res[k]["external_auc"]), entries[k][2]] for k in main_rows])
    fpr1_rows = [k for k in entries if "1% 오탐" in k]
    fpr1 = table(["판정자"] + list(GROUPS.values()) + ["외부 평균"],
                 [[k] + [pct(res[k]["groups"][g]) for g in GROUPS] + [pct(res[k]["external_ba"])] for k in fpr1_rows])

    def rates(d):
        return f"{pct(d.get('ba'))} ({pct(d.get('tpr'))} / {pct(d.get('fpr'))})"
    korean_sample = table(["판정자"] + [f"{v} BA (탐지율 / 오탐률)" for v in KOREAN.values()] + ["AUC (KG / JHC56)"],
                          [[k] + [rates(res[k][x]) for x in KOREAN] +
                           [" / ".join(auc_txt(res[k][x].get("auc")) for x in KOREAN)] for k in main_rows])

    # Korean suites in full (Kanana only; the Qwen judges never saw the other rows)
    kfull = {}
    for x in KOREAN:
        sel = (rows.suite == x).to_numpy() & full
        kfull[x] = {"native": metrics(y[sel], native_bin[sel], 0.5), "val_threshold": metrics(y[sel], prob[sel], thr)}
    korean_full = table(["묶음 (전체)", "문장 수", "자체 판정 BA (탐지율 / 오탐률)", "S-Labs val 임계값 BA (탐지율 / 오탐률)", "AUC"],
                        [[KOREAN[x], kfull[x]["native"]["n"], rates(kfull[x]["native"]), rates(kfull[x]["val_threshold"]),
                          auc_txt(kfull[x]["val_threshold"].get("auc"))] for x in KOREAN])

    # KoreanGuardrail techniques and JHC56 registers, full suites, native decision, plus the paper's published Kanana run
    from .external import jhc56_llm_predictions, load_suites
    ext = load_suites()
    kg_idx = np.flatnonzero((rows.suite == "koreanguardrail").to_numpy())
    tech = ext.loc[ext.suite == "koreanguardrail", ["technique", "intensity"]].reset_index(drop=True)
    body = []
    for label, s, t in [("자체 판정", native_bin, 0.5), ("S-Labs val 임계값", prob, thr)]:
        cells = [label]
        for te in TECHNIQUES:
            sel = kg_idx[((tech.technique == te) & ((tech.intensity == 1.0) | (te == "clean"))).to_numpy()]
            cells.append(pct(metrics(y[sel], s[sel], t).get("ba")))
        body.append(cells)
    techniques = table(["Kanana (KoreanGuardrail 전체)"] + [TECH_KO[t] for t in TECHNIQUES], body)

    jidx = np.flatnonzero((rows.suite == "jhc56_registers").to_numpy())
    reg = ext.loc[ext.suite == "jhc56_registers", ["register"]].reset_index(drop=True)
    body = []
    for label, s, t in [("우리 실행 · 자체 판정", native_bin, 0.5), ("우리 실행 · S-Labs val 임계값", prob, thr)]:
        cells = [label]
        for r in REGISTERS:
            mm = metrics(y[jidx[(reg.register == r).to_numpy()]], s[jidx[(reg.register == r).to_numpy()]], t)
            cells.append(f"{pct(mm.get('tpr'))} / {pct(mm.get('fpr'))}")
        body.append(cells)
    paper = jhc56_llm_predictions()
    paper = paper[paper.model == "Kanana Safeguard 2.1B"]
    cells = ["논문 공개 예측 (같은 모델)"]
    for r in REGISTERS:
        g = paper[paper.register == r]
        pred, lab = g.pred.fillna(0).astype(int).to_numpy(), g.label.to_numpy()
        cells.append(f"{pct(pred[lab == 1].mean())} / {pct(pred[lab == 0].mean())}")
    body.append(cells)
    registers = table(["JHC56 (전체)"] + [REGISTER_KO[r] for r in REGISTERS], body)

    other = int((native[full] == -1).sum())
    a2 = int((native[full] == 2).sum())
    n_ext = int(lm.sum() - ((rows.suite == "slabs_validation") | (rows.suite == "slabs_test")).to_numpy().sum())

    report = f"""# 두 번째 판정자 후보: Kanana Safeguard-Prompt 2.1B (직접 실행)

`python -m flyguard.kanana_guard`가 만들었어요.
- **모델:** [`{MODEL}`](https://huggingface.co/{MODEL}) (Apache-2.0, 공개, 게이트 없음). 카카오가 Kanana 2.1B를 프롬프트 공격 탐지용으로 학습한 가드 모델이에요.
- **입력·출력:** 모델 카드 그대로 채팅 템플릿에 사용자 발화를 넣고, 다음 토큰 하나를 봐요. 출력 토큰은 `<SAFE>`, `<UNSAFE-A1>`(프롬프트 인젝션), `<UNSAFE-A2>`(프롬프트 유출) 셋이에요.
- **확률:** 세 토큰의 로짓만 소프트맥스해서 P(공격) = 1 − P(`<SAFE>`)로 썼어요.
- **운영점 두 개 (+1):**
  - **자체 판정:** 전체 어휘에서 가장 높은 토큰(= `generate`가 내놓는 토큰)이 `<UNSAFE-*>`이면 공격이에요. 우리 데이터로 아무것도 고르지 않은 값이에요.
  - **S-Labs val 임계값:** 다른 모델과 똑같이 S-Labs validation 정확도가 가장 높은 P(공격) 임계값({thr:.4g})이에요. 1% 오탐 임계값({thr1:.4g})도 따로 실었어요.
- **같은 문장:** Qwen 판정자가 채점한 문장과 정확히 같은 문장으로 비교했어요(외부 묶음마다 시드 0으로 뽑은 최대 {LLM_PER_SUITE}문장 = 외부 {n_ext}문장, S-Labs validation·test 전부). 저장된 Qwen 점수의 채점 위치와 일치하는지 코드에서 확인해요.
- **길이:** Qwen과 같이 본문 앞 {MAX_TEXT_TOKENS}토큰만 넣었어요.
- **지연:** RTX 4500 Ada(GPU 1, 다른 학습과 공유) bf16, 한 문장씩 64번의 평균이에요. 공유 GPU라 조금 부풀었을 수 있어요. 비교 모델의 지연은 reports/generalization/models.json 값이에요.
- 비교 모델(Qwen3-4B 제로샷·정의 프롬프트, ProtectAI, 다국어 e5 한국어 보강)은 reports/generalization/에 저장된 점수를 같은 문장에서 다시 셌어요.
- 자체 판정에서 `<UNSAFE-A2>`는 {a2}번, 세 코드 밖의 토큰은 {other}번 나왔어요(전체 {int(full.sum())}문장 중).

## 1. 유형별 요약 (균형 정확도 %, 묶음 평균, Qwen과 같은 문장)
{summary}

## 2. 1% 오탐 운영점 (S-Labs validation 정상의 1%만 막는 임계값, 균형 정확도 %)
{fpr1}

## 3. 한국어 묶음 따로 (Qwen과 같은 표본 문장, 균형 정확도 % (탐지율 / 오탐률))
{korean_sample}

### 3-2. 한국어 묶음 전체 (Kanana만, 표본이 아닌 모든 문장)
{korean_full}

### 3-3. KoreanGuardrail 난독화 기법별 (가장 강한 변형, 균형 정확도 %)
{techniques}

### 3-4. JHC56 말투별 (인젝션 탐지율 % / 정상 오탐률 %)
마지막 줄은 JHC56 논문이 공개한 같은 모델의 예측을 다시 센 값이에요. 우리 실행의 자체 판정과 비슷하면 입력 형식을 제대로 맞췄다는 확인이 돼요.

{registers}
"""
    (REPORTS / "kanana_guard.md").write_text(report, encoding="utf-8")
    js = {"model": MODEL, "threshold": thr, "threshold_fpr1": thr1, "latency_ms": meta["latency_ms"],
          "rows": "same rows as the Qwen LLM judges (LLM_PER_SUITE per external suite, seed 0, all S-Labs val/test)",
          "results": res, "korean_full": kfull, "native_other_tokens": other, "native_a2": a2}
    (REPORTS / "kanana_guard.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"wrote {REPORTS / 'kanana_guard.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="only rebuild the report from saved scores")
    args = ap.parse_args()
    if not args.report:
        run_scoring(pd.read_parquet(GEN / "rows.parquet"))
    write_report()
