import joblib
import pandas as pd


def canonical_pair(drug_a: str, drug_b: str):
    return tuple(sorted([str(drug_a).strip(), str(drug_b).strip()], key=str.casefold))


class SafetyPredictor:
    def __init__(self, model_path: str = r"checkpoints\safety_pair_classifier.joblib"):
        self.model = joblib.load(model_path)

    def predict_batch(self, pairs: list[tuple[str, str, str]]) -> list[float]:
        """
        pairs: list of (drug_a_name, drug_b_name, cell_line_name)
        Returns list of adverse-event risk probabilities in [0.0, 1.0].
        """
        rows = []
        for da, db, cell in pairs:
            d_low, d_high = canonical_pair(da, db)
            rows.append({
                "drug_low": d_low,
                "drug_high": d_high,
                "cell_line": str(cell).strip(),
            })
        df = pd.DataFrame(rows, columns=["drug_low", "drug_high", "cell_line"])
        probs = self.model.predict_proba(df)[:, 1]
        return [round(float(p), 4) for p in probs]


if __name__ == "__main__":
    sp = SafetyPredictor()
    test_probs = sp.predict_batch([
        ("Vemurafenib", "AZD8055", "MCF7"),
        ("Palbociclib", "Tipifarnib", "T47D"),
    ])
    print("Safety Risk Probabilities:", test_probs)
