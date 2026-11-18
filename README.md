# LLM / AI Agents Training

Code from a self-directed personal development track covering classical ML, deep learning, and NLP fundamentals — building up from NumPy and text preprocessing to transformers, fine-tuning, and a deployed sentiment-analysis API.

Each topic was implemented from scratch first (tokenizer, vectorizers, N-gram/edit distance, gradient descent, self-attention, etc.) before comparing against standard libraries, with a short write-up of the reasoning for each design choice inline in the code.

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
  rnn.py                               LSTM/GRU sequence classifier
  autoencoder.py                      autoencoder for learned word embeddings
  activation_optimizer.py             activation function & optimizer comparison
  transformer_model.py                self-attention from scratch, with/without positional
                                       encoding
  pretrained_models.py                BERT from scratch vs. fine-tuning vs. embeddings + SVM
  model_selection/mnist/              manual, grid, and Optuna hyperparameter search (MNIST)
  model_selection/imdb/               same hyperparameter search methods (IMDB)
```

## Results highlights

| Task | Result |
|---|---|
| Twitter sentiment (final model: Linear SVM, TF-IDF) | **99.2% accuracy / 99.14% F1-macro** on validation — see [RESULTS.md](phase1-ml/assignment-twitter-sentiment/RESULTS.md) |
| MLP + mini-batch training & early stopping (IMDB) | Test accuracy 88.34% → **90.16%**, training time 176.5s → 34.2s |
| Activation function comparison (MNIST) | Softplus best, 90.28% validation accuracy |
| Optimizer comparison (MNIST) | RMSProp best, 90.64% validation accuracy; 90.40% test accuracy |
| Self-attention vs. LSTM (IMDB) | LSTM 85.76% acc / 85.36% F1 → self-attention **86.92% acc / 87.15% F1** |
| Hashtag handling experiment (sentiment) | Removing hashtags outperformed keeping/splitting them (0.9845 vs. 0.9806 F1-macro) |

## Notes

- Datasets (IMDB 50K, Twitter Entity Sentiment, MNIST) and trained model checkpoints are not included — they're large and publicly available on Kaggle / via `torchvision.datasets`. Scripts expect them in a sibling `data/` folder or the working directory.
- `preprocessing.py` is duplicated into the two folders that import it so each one runs standalone.
