"""Wine ratings from reviews: text features next to tabular columns
================================================================

Wine Enthusiast rates wines from 80 to 100 points and publishes a short
tasting note with each rating. Price, country and grape variety explain part
of the rating; the words of the note ("delicious", "simple") explain much
more. With ``text_features``, the model tokenizes a text column itself and
splits on the presence of its most frequent words, next to the other columns.
The vocabulary is stored in the model, which predicts from raw text, in
Python as in JavaScript.
"""

# %%
# Data
# ----
# 30 000 of the 150 930 reviews (the full set takes longer to fit, for the same
# picture).
import re

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

import bamboo_forest

reviews = fetch_openml("wine_reviews", version=1, as_frame=True).data.sample(30_000, random_state=0)
y = reviews["points"].to_numpy(float)
X = reviews[["price", "country", "province", "variety"]].astype(
    {"country": "category", "province": "category", "variety": "category"}
)
X["description"] = reviews["description"].astype(object)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
X.head(3)

# %%
# With and without the tasting note
# ---------------------------------
# By default the 1 000 most frequent words of the column (seen in at least two
# reviews) become yes/no features; ``text_processing`` sets their number, the
# minimum count and word n-grams.
tabular = bamboo_forest.BoostRegressor().fit(X_train.drop(columns="description"), y_train)
with_text = bamboo_forest.BoostRegressor(text_features=["description"]).fit(X_train, y_train)
r2 = {
    "price, country,\nprovince, variety": tabular.score(X_test.drop(columns="description"), y_test),
    "+ tasting note": with_text.score(X_test, y_test),
}
for name, value in r2.items():
    print(f"{name.replace(chr(10), ' '):>36}: R² = {value:.3f}")

# %%
# Which words move the rating
# ---------------------------
# SHAP values give every word its contribution to each prediction. For each
# word, average its contribution over the reviews that contain it: points it
# adds or removes, everything else equal.
sample = X_test.iloc[:3000]
shap = with_text.shap_values(sample)
names = with_text.feature_names_
words = {n.split(":", 1)[1]: i for i, n in enumerate(names) if n.startswith("description:")}
tokens = [set(re.findall(r"\w+", text.lower())) for text in sample["description"]]
effect = {}
for word, column in words.items():
    has = np.array([word in t for t in tokens])
    if has.sum() >= 30:
        effect[word] = shap[has, column].mean()
ranked = sorted(effect, key=effect.get)
shown = ranked[:12] + ranked[-12:]

fig, (ax_r2, ax_words) = plt.subplots(
    1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1.6]}, layout="constrained"
)
ax_r2.bar(list(r2), list(r2.values()), color=["#9c9c9c", "#257de0"])
for i, value in enumerate(r2.values()):
    ax_r2.text(i, value + 0.01, f"{value:.3f}", ha="center")
ax_r2.set(ylabel="held-out R²", title="Predicting the points", ylim=(0, 0.85))
ax_words.barh(
    shown,
    [effect[w] for w in shown],
    color=["#1757ac" if effect[w] < 0 else "#b8292a" for w in shown],
)
ax_words.axvline(0, color="#999999", lw=0.8)
ax_words.set(
    title="Average effect of a word on the rating",
    xlabel="points (mean SHAP value where the word appears)",
)
plt.show()

# %%
# Praise ("complex", "beautiful", "delicious", "long", "elegant") and promise
# ("years" of aging; "sample", for barrel samples of top wines) raise the
# rating; faults ("thin", "lacks", "simple", "hot", "sour", "short") lower
# it. The model reads the review's words directly: saved and reloaded, in
# Python or in Node.js, it takes the same raw text.
