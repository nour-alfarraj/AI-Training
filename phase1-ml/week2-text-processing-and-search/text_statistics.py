import pandas as pd
import re
import nltk
import math
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords')

data = pd.read_csv("IMDB Dataset.csv")


stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


def preprocess(text):
    text = text.lower()
    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = text.split()
    words = [word for word in words if word not in stop_words]

    words = [stemmer.stem(word) for word in words]
    return ' '.join(words)


data['clean_review'] = data['review'].apply(preprocess)
all_text = " ".join(data['clean_review'])

print(type(all_text))
print(all_text[:200])

tokens = all_text.split()
print(len(tokens))
print(tokens[:10])


def get_review_length(text):
    words = text.split()
    return len(words)


data['review_length'] = data['clean_review'].apply(get_review_length)
print(data['review_length'].head())


# ---------------- TTR ----------------

def ttr(tokens):
    num_tokens = len(tokens)
    unique_tokens = set(tokens)
    num_types = len(unique_tokens)
    ttr_value = num_types / num_tokens  # # كل ما أقرب لـ1 كل ما تنوع أكتر
    return ttr_value


# ---------------- N-grams ----------------

def generate_ngrams(tokens, n): # n بتمثل كم عنصر باخذ في كل مرة مش كم عنصر رح يطلع -- home = ["ho", "om", "me"]
    all_ngrams = []
    for i in range(len(tokens) - n + 1):
        ngram = " ".join(tokens[i:i+n])
        all_ngrams.append(ngram)
    return all_ngrams


# ---------------- Unique Words ----------------

def unique_words(tokens):
    unique_tokens = set(tokens)
    return unique_tokens


# ---------------- Word Frequency ----------------

def word_frequency(tokens):
    word_freq = {}
    for word in tokens:
        if word in word_freq:
            word_freq[word] += 1
        else:
            word_freq[word] = 1
    return word_freq


# ---------------- Top 10 Words ----------------

word_freq = word_frequency(tokens)

top10 = sorted(
    word_freq.items(), # تحويل dictionary لقائمة أزواج حتى نقدر نرتبها 
    key=lambda x: x[1],
    reverse=True
)[:10]

print("Top 10 words:", top10)


# ---------------- Hapax & Dis Legomena ----------------

def legomena(word_freq):
    hapax_count = 0
    dis_count = 0

    for word in word_freq:
        if word_freq[word] == 1:
            hapax_count += 1
        if word_freq[word] == 2:
            dis_count += 1

    hapax_ratio = hapax_count / len(word_freq)
    dis_ratio = dis_count / len(word_freq)

    return hapax_ratio, dis_ratio


# ---------------- Shannon Entropy ----------------

def shannon_entropy(word_freq):  # entropy = surprise
    total_words = sum(word_freq.values())
    entropy = 0

    for word in word_freq:
        probability = word_freq[word] / total_words
        entropy -= probability * math.log2(probability)

    return entropy


# ---------------- Review Length Statistics ----------------

def review_length_statistics(review_lengths):
    mean_length = np.mean(review_lengths)
    median_length = np.median(review_lengths)
    variance_length = np.var(review_lengths)
    return mean_length, median_length, variance_length


# ---------------- Top 10 N-grams for N=2,3,4 ----------------

def top_n_ngrams(tokens, n, top_k=10):
    ngrams_list = generate_ngrams(tokens, n)
    ngram_freq = word_frequency(ngrams_list)
    top_ngrams = sorted(ngram_freq.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return top_ngrams

# ------------------------------------------------------------

ttr_value = ttr(tokens)
print("TTR:", ttr_value)

hapax_ratio, dis_ratio = legomena(word_freq)
print("Hapax legomena ratio:", hapax_ratio)
print("Dis legomena ratio:", dis_ratio)

entropy_value = shannon_entropy(word_freq)
print("Shannon entropy:", entropy_value)

mean_len, median_len, variance_len = review_length_statistics(data['review_length'])
print("Mean review length:", mean_len)
print("Median review length:", median_len)
print("Variance review length:", variance_len)

for n in [2, 3, 4]:
    print(f"Top 10 {n}-grams:", top_n_ngrams(tokens, n))

