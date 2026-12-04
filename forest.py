# -*- coding: utf-8 -*-
"""Inferensi Random Forest murni NumPy dari parameter pohon yang diekspor (forest.json).
Menghindari ketergantungan pada versi scikit-learn saat memuat model (pickle),
sehingga app tetap jalan lintas versi/library. Hasil identik dengan sklearn."""
import json
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


class Forest:
    def __init__(self, forest, config):
        self.forest = forest
        self.config = config
        self.trees = forest["trees"]
        self.order = forest["feature_order"]

    def build_vector(self, row):
        d = {}
        for n in self.config["numeric"]:
            d["num__" + n] = float(row[n])
        start = 1 if self.config.get("drop_first", True) else 0
        for col, cats in self.config["categorical"].items():
            for c in cats[start:]:
                d["cat__%s_%s" % (col, c)] = 1.0 if str(row[col]) == str(c) else 0.0
        return np.array([d.get(k, 0.0) for k in self.order], dtype=np.float32)

    @staticmethod
    def _tree(t, x):
        node = 0
        f, th, l, r, v = t["f"], t["t"], t["l"], t["r"], t["v"]
        while l[node] != -1:
            node = l[node] if x[f[node]] <= np.float32(th[node]) else r[node]
        return v[node]

    def predict_one(self, row):
        x = self.build_vector(row)
        preds = np.array([self._tree(t, x) for t in self.trees], dtype=np.float64)
        return float(preds.mean()), float(preds.std())


def load_model(model_dir=None):
    d = model_dir or os.path.join(_HERE, "model")
    with open(os.path.join(d, "forest.json"), encoding="utf-8") as f:
        forest = json.load(f)
    with open(os.path.join(d, "model_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    return Forest(forest, config)
