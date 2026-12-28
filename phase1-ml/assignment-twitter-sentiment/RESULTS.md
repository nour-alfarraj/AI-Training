# Twitter Entity Sentiment Analysis

## 1. Objective

The goal of this assignment was to build a machine learning model to classify tweets into four sentiment classes: **Negative, Positive, Neutral, and Irrelevant**. The model was also tuned, evaluated, and exposed through a REST API.

## 2. Dataset and Preprocessing

The **Twitter Entity Sentiment Analysis** dataset was used. The training set contains **74,682 tweets**, while the validation set contains **1,000 tweets**.

The text preprocessing included:

* Removing URLs and user mentions.
* Removing HTML tags.
* Removing empty or missing tweets.
* Normalizing whitespace.

TF-IDF was then used to convert the text into numerical features using unigrams and bigrams. The resulting vocabulary contained **180,682 features**.

## 3. Models and Hyperparameter Tuning

Two models were tested:

* Logistic Regression
* Linear SVM

GridSearchCV was used to tune the `C` parameter using 3-fold cross-validation and **F1-macro** as the scoring metric.

| Model               | Best C |  Accuracy |   F1-macro |
| ------------------- | -----: | --------: | ---------: |
| Logistic Regression |    100 |     98.9% |     98.88% |
| **Linear SVM**      | **10** | **99.2%** | **99.14%** |

The **Linear SVM** was selected as the final model because it achieved the best validation Accuracy and F1-macro.

## 4. Evaluation

The final SVM achieved:

* **Accuracy: 99.2%**
* **F1-macro: 99.14%**

The confusion matrix showed that most tweets were classified correctly, with only a small number of misclassifications between the sentiment classes.

The high Precision, Recall, and F1-scores across all four classes indicate that the model performs well and is relatively balanced across the different sentiment categories.

## 5. REST API

The final model was exposed using **FastAPI** through a `/predict` endpoint.

The API receives a tweet, applies the same preprocessing and TF-IDF transformation, and returns the predicted sentiment.

The API was tested using four example tweets. All requests returned **HTTP 200**, confirming that the API was working correctly.

## 6. Additional Hashtag Experiment

I compared three ways of handling hashtags. The two runs gave slightly different macro-F1 scores, with the same ranking in both.

| Hashtag handling | Original training report | [Saved rerun](hashtag_experiment_output.txt) |
|---|---:|---:|
| Attached | 0.9806 | 0.9818 |
| Separated | 0.9806 | 0.9818 |
| Removed | 0.9845 | 0.9857 |

## 7. Conclusion

The final Linear SVM model achieved strong performance on the validation dataset, with **99.2% accuracy** and **99.14% F1-macro**. Hyperparameter tuning helped select the best model and configuration. The model was also successfully deployed through a FastAPI REST API and tested with example tweets.
