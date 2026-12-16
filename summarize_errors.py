
import pandas as pd
import numpy as np

df = pd.read_csv(
    "oof_errors.csv",
    dtype=str,
    keep_default_na=False
)

df["error_type"] = np.select(
    [
        (df["target"] != "NONE") & (df["pred"] == "NONE"),
        (df["target"] == "NONE") & (df["pred"] != "NONE"),
        (df["target"] != "NONE") & (df["pred"] != "NONE")
    ],
    [
        "MISSED_PRICE",
        "FALSE_PRICE",
        "WRONG_PRICE"
    ],
    default="OTHER"
)

print("\n=== ОШИБКИ ПО ВЕРТИКАЛЯМ ===")
print(
    pd.crosstab(df["vertical"], df["error_type"])
)

print("\n=== САМЫЕ ЧАСТЫЕ НЕВЕРНЫЕ ЦЕНЫ ===")

for vertical in df["vertical"].unique():
    part = df[
        (df["vertical"] == vertical) &
        (df["error_type"] == "WRONG_PRICE")
    ]

    print(f"\n{vertical}")
    print(
        part.groupby(["target", "pred"])
        .size()
        .sort_values(ascending=False)
        .head(10)
    )

# Компактная выборка: до 8 примеров каждого типа
# ошибок для каждой вертикали.
samples = []

for vertical in df["vertical"].unique():
    for error_type in df["error_type"].unique():
        part = df[
            (df["vertical"] == vertical) &
            (df["error_type"] == error_type)
        ]

        if len(part):
            samples.append(
                part.sample(
                    n=min(8, len(part)),
                    random_state=42
                )
            )

result = pd.concat(samples, ignore_index=True)

result["buyer_texts"] = (
    result["buyer_texts"].str.slice(0, 1200)
)

result.to_csv(
    "oof_errors_sample.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nСоздан oof_errors_sample.csv")
print("Количество примеров:", len(result))
