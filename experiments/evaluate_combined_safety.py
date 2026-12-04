import json
from collections import Counter
import pandas as pd
import torch
from backend.inference import DualOncologyEngine, get_clinical_verdict


def run_benchmark():
    with open(r"data\processed\metadata.json", "r") as f:
        meta = json.load(f)

    drug_map = {d["id"]: d["name"] for d in meta["drugs"]}
    cells = meta["cells"]
    engine = DualOncologyEngine()

    idx_a, idx_b = torch.triu_indices(
        engine.num_drugs, engine.num_drugs, offset=1, device=engine.device
    )

    summary_rows = []
    top_optimal_rows = []

    for cell in cells:
        cid = cell["id"]
        cname = cell["name"]
        ci = torch.full((idx_a.shape[0],), cid, dtype=torch.long, device=engine.device)

        with torch.no_grad():
            scores_t, _ = engine.synergy_model(idx_a, idx_b, ci, engine.tables)

        scores = scores_t.cpu().tolist()
        pair_names = [
            (drug_map[int(a)], drug_map[int(b)], cname)
            for a, b in zip(idx_a.cpu().tolist(), idx_b.cpu().tolist())
        ]
        risks = engine.predict_safety_batch(pair_names)

        counts = Counter()
        cell_candidates = []

        for (da, db, _), s, r in zip(pair_names, scores, risks):
            decision = get_clinical_verdict(s, r)
            counts[decision["verdict"]] += 1
            if decision["tier"] == "optimal":
                cell_candidates.append((s, r, da, db))

        summary_rows.append({
            "cell_line": cname,
            "tissue": cell["tissue"],
            "optimal_candidates": counts["Optimal Candidate"],
            "toxicity_warnings": counts["Synergistic — Toxicity Warning"],
            "additive_low_efficacy": counts["Additive / Low Efficacy"],
            "contraindicated": counts["Contraindicated / Avoid"],
        })

        cell_candidates.sort(reverse=True)
        for rank, (s, r, da, db) in enumerate(cell_candidates[:3], start=1):
            top_optimal_rows.append({
                "cell_line": cname,
                "tissue": cell["tissue"],
                "rank": rank,
                "drug_a": da,
                "drug_b": db,
                "synergy_score": round(s, 3),
                "risk_percent": round(r * 100, 1),
            })

    summary_df = pd.DataFrame(summary_rows)
    top_df = pd.DataFrame(top_optimal_rows)

    summary_df.to_csv(r"experiments\clinical_safety_benchmark.csv", index=False)
    top_df.to_csv(r"experiments\top_optimal_candidates.csv", index=False)

    print("\n=== Clinical Decision Breakdown Across Cell Lines ===")
    print(summary_df.to_string(index=False))
    print("\nSaved: experiments\\clinical_safety_benchmark.csv & experiments\\top_optimal_candidates.csv")


if __name__ == "__main__":
    run_benchmark()
