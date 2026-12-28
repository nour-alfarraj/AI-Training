# ML / DL / NLP Training

I wrote these Python exercises during my AI training to explore how text preprocessing, feature selection and model choice affect sentiment classification.

Two examples to start with:
- [Tweet sentiment](phase1-ml/assignment-twitter-sentiment/RESULTS.md) — I tuned Logistic Regression and a linear SVM on TF-IDF features for four sentiment classes, then served the selected model through FastAPI.
- [IMDB sentiment](phase2-deep-learning/) — I implemented an MLP, a 1D CNN, an LSTM and self-attention in PyTorch. The [attention experiment](phase2-deep-learning/transformer_model.py) compares models with and without positional encoding.

## Structure

```
phase1-ml/
  week1-numpy/                        NumPy vs. pure Python performance, vectorized stats
  week2-text-processing-and-search/   preprocessing, tokenization, TF-IDF, N-grams, fuzzy
                                       matching, Elasticsearch indexing
  week3-classification-and-regularization/
                                       logistic regression, classification metrics,
                                       ridge/lasso/elastic-net, hyperparameter tuning
  week4-rest-api/                     serving the trained model via FastAPI + load-testing it
  assignment-twitter-sentiment/       final phase 1 assignment — tuned model + REST API
                                       (see RESULTS.md)

phase2-deep-learning/
  deep_learning.py                    tensors, computation graphs, manual gradient descent
  mlp.py / mlp_regularization.py      MLP classifier, regularization & numerical stability
  cnn.py                               1D CNN for text classification
  rnn.py                               LSTM classifier (GRU theory in NOTES.md)
  autoencoder.py                      autoencoder for learned word embeddings
  activation_optimizer.py             activation function & optimizer comparison
  transformer_model.py                self-attention from scratch, with/without positional
                                       encoding
  pretrained_models.py                small BERT classifier trained from scratch on IMDB
  model_selection/mnist/              manual, grid, and Optuna hyperparameter search (MNIST)
  model_selection/imdb/               same hyperparameter search methods (IMDB)
```

## Results

These results summarize individual runs. The tweet scores use the validation set used for model selection. They do not measure performance on an independent test set.

**Phase 1 — classical ML / NLP**

| Task | Result |
|---|---|
| Twitter sentiment (final model: Linear SVM, TF-IDF) | **99.2% accuracy / 99.14% F1-macro** on validation — see [RESULTS.md](phase1-ml/assignment-twitter-sentiment/RESULTS.md) |
| Hashtag handling experiment | Removing hashtags gave the highest macro-F1 in both runs. See the [original and rerun scores](phase1-ml/assignment-twitter-sentiment/RESULTS.md). |
| Logistic regression, negation-aware preprocessing (IMDB) | 89.2% accuracy — matches the preprocessing write-up's own reported improvement |
| Hyperparameter tuning + k-fold CV, logistic regression (IMDB) | Best C=0.1, 89.87% test accuracy, stable across 3/5/10-fold CV (~90%) |
| SVM hard vs. soft margin (IMDB) | Hard margin overfits (99.99% train / 86.8% val); soft margin (C=0.01) generalizes better — **89.71% test accuracy** |
| REST API load test (IMDB model, FastAPI) | Peak throughput **~658 req/sec at 10 parallel requests**; tapers off above 60 parallel — see [NOTES.md](phase1-ml/week4-rest-api/NOTES.md) |

**Phase 2 — deep learning**

| Task | Result |
|---|---|
| MLP + mini-batch training & early stopping (IMDB) | 89.88% test accuracy, early-stopped at epoch 4 (~35s training time) |
| 1D CNN (IMDB) | 86.6% test accuracy |
| MLP with regularization (IMDB) | 89.37% vs. 89.58% unregularized — regularization didn't help in this run |
| Autoencoder word embeddings + SVM (IMDB) | 79.18% test accuracy (bottleneck embeddings are a weaker representation than TF-IDF here) |
| Activation function comparison (IMDB, TF-IDF MLP) | Softplus best, 89.78% validation accuracy |
| Optimizer comparison (IMDB, TF-IDF MLP) | AMSGrad best in this run (89.84% val, edging out RMSProp at 89.32%); final model (Softplus + AMSGrad) scored **89.60% test accuracy** |
| MNIST model selection (100-epoch full run) | **97.88% test accuracy**; clear overfitting visible after ~epoch 60 (train accuracy hits 100%, validation plateaus) |
| MNIST learning-rate search — manual grid vs. Optuna | Manual grid picked LR=0.001 (97.64% test); Optuna independently converged on a nearby LR≈0.0037 (97.52% test) — both close to the full run |
| IMDB (TF-IDF MLP) model selection, 100-epoch run | 90.0% test accuracy |
| IMDB learning-rate search — manual grid vs. Optuna | Manual grid picked LR=0.0001 (90.08% test); Optuna converged on a nearby LR≈0.00015 (90.06% test) — same conclusion as MNIST: both search methods agree closely with each other and with the full run |
| LSTM sentiment classifier (IMDB, quick-test: 1 epoch instead of the full 10) | 75.96% test accuracy, 41 min for that single epoch on CPU — confirms the full 10-epoch run isn't practical without a GPU |
| IMDB architecture comparison (original training run) | LSTM 85.76%, self-attention without positional encoding 86.92%, with positional encoding 86.98% accuracy. [Experiment notes](phase2-deep-learning/NOTES.md#original-imdb-runs) |

## Running the exercises

Create a virtual environment and run `python -m pip install -r requirements.txt` from the repository root. The list covers all exercises and is unpinned. For individual exercises you can install only the relevant packages.

Run scripts from their own folders and check the input paths first. For example, the tweet assignment expects `twitter_training.csv` and `twitter_validation.csv`. The BERT exercise needs `IMDB Dataset.csv` and a local WordPiece vocabulary named `vocab.txt`. Neither file is included. Some exercises download NLTK resources or MNIST on first use.

## Notes

- Datasets (IMDB 50K, Twitter Entity Sentiment, MNIST) and trained model checkpoints are not included — they're large and publicly available on Kaggle / via `torchvision.datasets`. Scripts expect them in a sibling `data/` folder or the working directory.
- `preprocessing.py` is duplicated into the two folders that import it so each one runs standalone.
- `elasticsearch_test.py` needs a running Elasticsearch instance and wasn't executed here.
