# Notes — week3-classification-and-regularization

Detailed theory notes, Q&A, and the author's originally-recorded results from the training plan — moved out of the code for readability. See the .py files for the implementation.

## preprocessing.py — why this exact cleaning pipeline

Each script in this folder does `from preprocessing import preprocess`, so the cleaning is identical everywhere. The pipeline wasn't picked because it's "the usual one" — each step was tested in isolation on the validation set, keeping only what measurably helped sentiment classification:

| Cleaning step | Old | New | Effect when changed (macro F1) |
|---|---|---|---|
| lowercase | ✓ | ✓ | removing it didn't matter (+0.0003) |
| strip HTML | ✓ | ✓ | removing it didn't matter (+0.0008) |
| strip links | ✓ | ✓ | removing it didn't matter (-0.0001) |
| punctuation | stripped | kept as tokens | +0.0026 (e.g. "?" is ~2x more common in negative reviews) |
| numbers | stripped | kept | +0.0036 (ratings like 7/10, 8/10) |
| stopwords | stripped | kept | +0.0052 (contains "no", "wasn't", "couldn't"...) |
| stemming | on | off | +0.0041 |
| negation (`not_good`) | off | on | +0.0095 (the single biggest improvement) |

**Result on the test set (C=1): 0.8750 → 0.8923.**

Important finding: keeping "not" as its own token didn't help (-0.0007), but merging it with the next word (`not_good`) helped a lot. This demonstrates the hypothesis-space idea: a Logistic Regression model with one weight per word can't represent that "not" flips the meaning of the next word unless given a new feature that represents the pair together.

## classification_metrics.py

**Why is a single metric not enough sometimes? When do we need multiple metrics?**
If 95% of the data is positive, and a dumb model always predicts positive, accuracy comes out to 95% — but the model is a complete failure, never once correctly identifying a negative case. Accuracy hides this because it only counts overall right/wrong. Metrics like precision and recall per class reveal the full picture. Multiple metrics matter especially when the cost of errors differs by type — e.g. a false negative in a medical context is far more dangerous than a false positive.

**TP / TN / FP / FN:**
- TP: predicted positive, actually positive (correct)
- TN: predicted negative, actually negative (correct)
- FP: predicted positive, actually negative ("false alarm")
- FN: predicted negative, actually positive ("missed" the case)

(The first word says whether the prediction was correct; the second says what the prediction was.)

**Precision** = TP / (TP + FP): out of everything the model called positive, how much was actually correct — i.e. the accuracy of the model's positive predictions specifically, not its accuracy overall.

**Recall** = TP / (TP + FN): out of everything that's actually positive, how much did the model catch — the model's ability to find all the real positives without missing them. Precision starts from the model's predictions; recall starts from reality.

**F1-score** is the harmonic mean (not a plain average) of precision and recall. A plain average lets a high score cover up a low one (precision=1.0, recall=0.1 → average = 0.55, looks fine). The harmonic mean punishes that imbalance hard (same example → F1 ≈ 0.18). F1 is only high when both precision and recall are high together.

**Experiment — removing half of one class from training only:** IMDB is balanced 50/50, so accuracy alone is honest here. Real-world data is often imbalanced (fraud, rare disease, spam), so the negative class was cut in half in training (test set left untouched) to show that accuracy can hide a per-class weakness that precision/recall expose.

Expected effects: the model sees fewer negative examples and leans positive — recall(positive) rises, precision(positive) falls, and accuracy only drops slightly even though recall(negative) drops a lot.

**Author's original results (their own data split/vectorizer run):**

| Metric | Baseline | Class 0 (negative) cut in half |
|---|---|---|
| Accuracy | 0.8992 | 0.8864 (-1.3%) |
| Precision (positive) | 0.8952 | 0.8517 |
| Recall (positive) | 0.9042 | 0.9358 |
| F1 (positive) | 0.8997 | 0.8917 |
| Precision (negative) | 0.9032 | 0.9288 |
| Recall (negative) | 0.8942 | 0.8370 (-5.7%) |
| F1 (negative) | 0.8987 | 0.8805 |

Accuracy dropped only 1.3%, but recall for the negative class dropped 5.7% — the overall accuracy almost hides the problem; the per-class metrics reveal it. (See `classification_metrics_output.txt` in this folder for the numbers from re-running this script in this repo's environment, on a freshly-downloaded copy of the IMDB dataset — the split differs, so exact numbers won't match, but the pattern should.)

## hyperparameter_tuning.py

**Why do we need a separate validation set?**
A hyperparameter (like C) is a setting chosen before training — the model can't learn it itself (unlike the weights, learned in `fit`). If the test set were used to choose hyperparameters, it becomes indirectly "known" and the final evaluation looks more optimistic than reality. The fix: use a validation set to try hyperparameters and pick the best one, keeping the test set untouched for one final evaluation. Training learns the model; validation is a practice quiz for hyperparameter choices; test is the real, one-time final evaluation.

**Two hyperparameter tuning methods:**
1. **Grid Search:** tries every combination of predefined values (e.g. C ∈ [0.1,1,10] × l1_ratio ∈ [0.3,0.5,0.7] = 9 runs), picks the best on the validation set. Exhaustive and systematic but slow for large search spaces (5 hyperparameters × 10 values = 100,000 runs).
2. **Random Search:** tries a random sample of combinations instead of all of them. Much faster with many hyperparameters/wide ranges, and in practice often gets close to Grid Search's result in far less time.

This file implements Grid Search manually, over one hyperparameter (C).

**Metric chosen: F1-score** — more robust to imbalance than plain accuracy (per the class-reduction experiment in `classification_metrics.py`).

**Why performance peaks then drops as C increases (bias-variance trade-off):** small C (0.01) is too constrained → close to underfitting (high bias) → slightly lower score. C=0.1 was the best balance → highest F1. Large C (10-100) is too free → starts memorizing training data (high variance) → score drops again. The optimum is found experimentally, not by always increasing/decreasing C.

**K-Fold Cross-Validation:** k is the number of equal parts the training data is split into; the model trains on k-1 parts and tests on the remaining one, repeating k times with a different held-out part each time, then averaging the results. Benefit: instead of depending on one fixed validation split, the model is tested on different parts of the data, giving a more stable, reliable evaluation.

**Author's original results** (their own data split/vectorizer run — training 30000 / validation 10000 / test 10000):

| C | Validation F1 |
|---|---|
| 0.01 | 0.8943 |
| 0.1 | **0.9002** (best) |
| 1 | 0.8915 |
| 10 | 0.8823 |
| 100 | 0.8800 |

Final model (C=0.1) on the test set: Accuracy 0.9047, Precision 0.9014, Recall 0.9088, **F1 0.9051** — close to the validation F1, meaning C=0.1 wasn't a lucky fit to validation; the model generalizes. (For reference, before the improved `preprocessing.py` pipeline: best C was still 0.1 but test F1 was only 0.8869.)

K-Fold CV re-evaluating C=0.1 (note: best_C was chosen on X_val, which is now part of the CV data, so these scores may be slightly optimistic vs. the test-set F1 above):

| k | mean F1 | std |
|---|---|---|
| 3 | 0.8972 | 0.0021 |
| 5 | 0.8999 | 0.0024 |
| 10 | 0.9024 | 0.0034 |

Mean F1 rises slightly with larger k because each model trains on more data (k=3 → ~67% of data, k=10 → 90%). But std also rises, because larger k means smaller validation folds, which are more affected by chance. So increasing k doesn't always make results more stable, and it increases training time (the model trains k times) — choosing k is a trade-off between evaluation quality, stability, and training time (k=5 or 10 are common choices).

## logistic_regression.py

**Supervised vs. unsupervised learning:**
- Supervised: the model learns from data with input features (X) and known labels (y), learning the relationship `f(X) -> y` to predict labels for new data. Here X = review, y = positive/negative.
- Unsupervised: the model learns from data with features but no labels, finding patterns/groups/structure by itself: `f(X) -> patterns or structure`.

**Why a manual vectorizer instead of sklearn's `CountVectorizer`?** Same counting logic as the project's earlier `count_vectorize()` (word frequency + filtered vocabulary), reused deliberately instead of a library call. The vocabulary is built from the training words only (not the full dataset) to avoid data leakage — e.g. a word appearing 3 times in train and 2 in test: from train alone (3 < 5) it's excluded from the vocabulary, but from the combined data (3+2=5) it would wrongly be included, letting the test set influence feature selection and making results look better than they really are.

**Author's original results:** trained on 40,000 reviews, tested on 10,000 unseen reviews, using 37,822 vocabulary features → **89.9% accuracy**, F1 ≈ 0.90 for both negative and positive reviews. (Before the improved `preprocessing.py` pipeline: 25,988 features and 88.1% accuracy — same model, better cleaning, +1.8 points.)

## regularization.py

**Interpolation vs. extrapolation:** interpolation predicts within the range the model trained on; extrapolation predicts outside it (e.g. data covering 10–100: predicting at 50 is interpolation, at 150 is extrapolation). Extrapolation leans more on the model's assumptions, so its predictions need more caution. In this project: a new movie review is interpolation (same kind of data as training); a restaurant review or an emoji-heavy tweet is extrapolation/out-of-distribution — many of its words aren't in the vocabulary and get ignored, so the model is guessing more.

**True model error, in-sample error, out-of-sample error:**
- True model error: the model's real error across *all* possible data — purely theoretical, since we never have the full population.
- In-sample (training) error: error on the data the model was trained on.
- Out-of-sample (test) error: error on unseen data — our best honest (but still estimated) approximation of the true error, assuming the test set represents the real population reasonably.

This is exactly why train/test splits exist: in-sample error can look very low but be misleading (overfitting), while out-of-sample error is the honest estimate. Example: training error 1%, test error 25% → the gap means the model memorized training data.

**Local vs. global optimum:** the global optimum is the best possible solution across the entire solution space; a local optimum is only the best within a limited region — every nearby direction looks worse, but a better solution exists elsewhere. This depends on the error function's shape and the search's starting point, not on data size. Logistic Regression has a convex loss (one bowl-shaped minimum), so any minimum found is the global one — local optima are a real problem for non-convex models like neural networks, not here.

**Hypothesis space:** all possible solutions a model can choose from during training — e.g. for Logistic Regression, every possible set of weights. Logistic Regression can only draw linear decision boundaries (a limited space); a neural network can learn curved patterns (a wider space). If the space is too limited for the real data, the model can't represent the true pattern even at its best solution within that space.

Concrete example from this project: Logistic Regression assigns one fixed weight per word, so no set of weights can make "not bad" positive and "not good" negative at the same time, since "not" has one constant weight — the solution simply isn't in that hypothesis space, no matter how much training happens. The fix applied here was to widen the hypothesis space with new features: merging negation with the following word (`not_bad`, `not_good`) as independent tokens in `preprocessing.py`. The experiment confirmed it — keeping "not" on its own didn't help, but merging it did.

**Bias-variance trade-off:** too-simple models have high bias → underfitting (don't learn the data well). Too-complex models have high variance → overfitting (memorize training data, don't generalize). The goal is a good balance for generalization.

Quick diagnosis: high train error + high test error → high bias (underfitting). Low train error + high test error → high variance (overfitting). Low train error + low test error → good fit.

Examples: a deep decision tree has low bias (learns complex patterns) but high variance (can overfit). A linear model on a complex problem has low variance (less sensitive to the training data) but high bias (may underfit).

**What regularization does:** reduces model complexity by penalizing large weights, to prevent overfitting and help generalization. A large weight lets one word dominate the decision; if that weight is from chance (a rare word that happened to appear only in one class), the model is memorizing noise — regularization only allows a large weight when a word truly earns it through a frequent, clear pattern.

- **Ridge (L2):** shrinks weights, usually doesn't zero them out.
- **Lasso (L1):** can zero out weights entirely — performs feature selection.
- **Elastic Net (L1 + L2):** combines Ridge and Lasso.

(The names Ridge/Lasso come from linear regression; here the same L1/L2 penalties are applied to Logistic Regression.)

**Pipeline:** IMDB reviews → preprocessing → train/test split → text → numbers → Logistic Regression → {Ridge (L2) | Lasso (L1) | Elastic Net (L1+L2)} → compare accuracy & other metrics.

**Author's original results** (training 40,000 / testing 10,000 / vocabulary 37,822):

| Model | Accuracy | Non-zero weights |
|---|---|---|
| Ridge (L2) | 0.8991 | 37822 / 37822 |
| Lasso (L1) | 0.8986 | 6704 / 37822 |
| Elastic Net (L1+L2) | 0.8749 | 32174 / 37822 |

Observations: Ridge and Lasso are nearly tied (0.0005 difference = 5 reviews out of 10,000 — too small to call a winner). Lasso kept only ~18% of the vocabulary (6,704 of 37,822 words) and still reached nearly the same accuracy, demonstrating L1 feature selection in practice — most words aren't needed for the decision. Ridge with C=1.0 matches the default `LogisticRegression()` used in `logistic_regression.py` (same 0.8991 accuracy). Elastic Net scored lower, most likely because it was trained with loosened settings (`max_iter=100`, `tol=1e-2`) to keep training time reasonable, so `saga` likely didn't fully converge — not because Elastic Net is inherently worse (the loss is convex, so with enough iterations it should land close to the others).
