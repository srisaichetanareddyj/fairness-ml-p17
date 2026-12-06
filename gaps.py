import pandas as pd

df = pd.read_csv("results.csv")
wide = df.pivot_table(index=["dataset", "attr", "model", "method", "seed"],
                      columns="split", values=["dp", "eo", "di"]).reset_index()
wide.columns = ["_".join(c).strip("_") for c in wide.columns]
for m in ["dp", "eo", "di"]:
    wide["gap_" + m] = wide[m + "_test"] - wide[m + "_train"]

out = wide.groupby(["dataset", "attr", "model", "method"])[["gap_dp", "gap_eo", "gap_di"]] \
          .agg(["mean", "std"]).round(3)
pd.set_option("display.width", 200)
print(out)