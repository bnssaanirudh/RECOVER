from __future__ import annotations
import pandas as pd
import numpy as np

def build_atlas(df):
    required={"fault_id","severity","outcome"}
    missing=required-set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    work=df.copy()
    pivot=(work.groupby(["fault_id","severity","outcome"]).size()
           .rename("n").reset_index())
    totals=pivot.groupby(["fault_id","severity"])["n"].transform("sum")
    pivot["rate"]=pivot["n"]/totals
    return pivot.sort_values(["fault_id","severity","outcome"]).reset_index(drop=True)
