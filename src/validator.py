from pathlib import Path
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
bundle = joblib.load(BASE / "models" / "steel_energy_bundle.joblib")

def predict_mode(df_input):
    if df_input is None or df_input.empty:
        return "Ошибка: передана пустая таблица."
    df = df_input.rename(columns={
        "Lagging_Current_Reactive.Power_kVarh": "Lagging_Current_Reactive_Power_kVarh",
        "CO2(tCO2)": "CO2_tCO2",
    })
    cols = bundle["features"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return f"Ошибка: отсутствуют столбцы {missing}"
    if df[cols].isna().any().any() or (df["Usage_kWh"] < 0).any():
        return "Ошибка: в данных есть пропуски или отрицательные значения."
    X = bundle["scaler"].transform(df[cols])
    return [bundle["cluster_names"][int(p)] for p in bundle["model"].predict(X)]

if __name__ == "__main__":
    df = pd.read_csv(BASE / "data" / "Steel_industry_data.csv")
    print("Норма:", predict_mode(df.iloc[100:105]))
    print("Ошибка:", predict_mode(df.iloc[100:105].drop(columns=["CO2(tCO2)"])))