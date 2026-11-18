import pandas as pd
import re
import nltk
import math 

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


# ---------------- Basic Text Vectorization ----------------
"""
Machine learning models don't understand text, only numbers. Vectorization
converts text into numerical vectors so models can process them.
"""


# ---------------- Word Frequency ---------------- 

def word_frequency(tokens):
    word_freq = {}
    for word in tokens:
        if word in word_freq:
            word_freq[word] += 1
        else:
            word_freq[word] = 1
    return word_freq


# بناء الـ vocabulary -- كل الكلمات الفريدة، مرتبة أبجديًا حتى يكون
# نفس الترتيب ثابت لكل المستندات (وإلا ما نقدر نقارن الـ vectors مع بعض)
all_words = []

for review in data['clean_review']:
    all_words.extend(review.split())

vocabulary = sorted(set(all_words))


# ---------------- One-Hot Vectorizer ---------------- ما بتتأثر بالتكرار بس 0/1

def one_hot_vectorize(document_words, vocabulary):
    document_words = set(document_words)  # تحويل لـ set -- فحص أسرع بكثير
    vector = []  # الـ vector لازم يكون بنفس طول الـ vocabulary دايمًا، مش بس بعدد الكلمات الموجودة بالمستند
    for word in vocabulary:              # لكل كلمة بالـ vocabulary (الترتيب الثابت)
        if word in document_words:        # هل هاي الكلمة موجودة بالمستند؟
            vector.append(1)
        else:
            vector.append(0)
    return vector


review0_words = data['clean_review'].iloc[0].split()

one_hot_vector = one_hot_vectorize(review0_words, vocabulary)

print("One-Hot vector length:", len(one_hot_vector))
print("Sum of 1s:", sum(one_hot_vector))

# يعني إذا الـ vocabulary فيها 30,000 كلمة، فالـ vector لازم يكون طوله 30,000،
# حتى لو الـ review نفسها فيها مثلاً 150 كلمة فقط.


# ---------------- Count Vectorizer ---------------- بتحسب كم مرة تكررت كل كلمة، مش بس موجودة أو لأ

def count_vectorize(document_words, vocabulary):
    freq = word_frequency(document_words)   # يحسب مرة وحدة بس، مش لكل كلمة بالـ vocabulary
    vector = []

    for word in vocabulary:
        count = freq.get(word, 0)            # لو موجودة رجع القيمة، لو لأ رجع 0
        vector.append(count)

    return vector


count_vector = count_vectorize(review0_words, vocabulary)

print("Count vector length:", len(count_vector))
print("Sum of counts:", sum(count_vector))


# ---------------- Inverted Index (محتاجينها لـ TF-IDF Vectorizer) ----------------

def build_inverted_index(reviews):
    inverted_index = {}

    for review_id, review_text in enumerate(reviews):
        words = review_text.split()

        for word in words:
            if word not in inverted_index:
                inverted_index[word] = set()

            inverted_index[word].add(review_id)

    return inverted_index


inverted_index = build_inverted_index(data['clean_review'])


# ---------------- TF-IDF Vectorizer ---------------- كل كلمة بالـ vocabulary بتاخد قيمتها TF-IDF، أو 0 لو مش موجودة

def tfidf_vectorize(document_words, vocabulary, total_documents, inverted_index):
    freq = word_frequency(document_words)   # نحسب مرة وحدة بس (dictionary)
    total_words = len(document_words)
    vector = []

    for word in vocabulary:
        count = freq.get(word, 0)            # قراءة سريعة من dictionary بدل count()

        if count > 0:
            tf = count / total_words
            df = len(inverted_index[word])
            idf = math.log(total_documents / df)
            tfidf = tf * idf
        else:
            tfidf = 0

        vector.append(tfidf)

    return vector


tfidf_vector = tfidf_vectorize(
    review0_words,
    vocabulary,
    len(data),
    inverted_index
)

print("TF-IDF vector length:", len(tfidf_vector))
print("Sum of TF-IDF scores:", sum(tfidf_vector))


# ---------------- Filtering the Vocabulary ----------------
"""
It's not feasible to vectorize all 124,160 words -- most of them are
either too rare to be useful (appeared once or twice in the whole
dataset, likely noise or typos) or don't add real distinguishing value.
So instead of using the full vocabulary, we keep only words that
appeared at least `min_count` times across the whole corpus.
"""


def build_filtered_vocabulary(all_words, min_count=5):
    word_freq = word_frequency(all_words)  # نفس فنكشن text statistics

    filtered_vocab = []

    for word in word_freq:
        if word_freq[word] >= min_count:   # الشرط: تكرار أكبر من أو يساوي الحد
            filtered_vocab.append(word)

    return sorted(filtered_vocab)


filtered_vocabulary = build_filtered_vocabulary(all_words, min_count=5)

print("Original vocabulary size:", len(vocabulary))
print("Filtered vocabulary size:", len(filtered_vocabulary))


# ---------------- Test Vectorizers with Filtered Vocabulary ----------------

one_hot_vector = one_hot_vectorize(review0_words, filtered_vocabulary)

count_vector = count_vectorize(review0_words, filtered_vocabulary)

tfidf_vector = tfidf_vectorize(
    review0_words,
    filtered_vocabulary,
    len(data),
    inverted_index
)

print("Filtered One-Hot vector length:", len(one_hot_vector))
print("Filtered Count vector length:", len(count_vector))
print("Filtered TF-IDF vector length:", len(tfidf_vector))