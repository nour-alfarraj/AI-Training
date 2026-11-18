import pandas as pd
import re
import nltk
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


# ---------------- Hamming Distance ----------------

def hamming_distance(word1, word2):
    if len(word1) != len(word2):
        return None  # ما بقدر احسب Hamming distance لكلمتين بطول مختلف

    distance = 0

    for i in range(len(word1)):
        if word1[i] != word2[i]:
            distance += 1

    return distance


print(hamming_distance("movie", "moive"))
print(hamming_distance("night", "light"))
print(hamming_distance("cat", "dog"))
print(hamming_distance("cat", "catt"))


# ---------------- N-gram Distance ----------------

def generate_char_ngrams(word, n):
    all_ngrams = []
    for i in range(len(word) - n + 1):
        ngram = word[i:i+n]   # ما بحتاج join -- slice على string بترجع string جاهز
        all_ngrams.append(ngram)
    return all_ngrams


def ngram_distance(word1, word2, n):
    ngrams1 = set(generate_char_ngrams(word1, n)) # from list ["mo"] to set {"mo"}
    ngrams2 = set(generate_char_ngrams(word2, n))

    shared = ngrams1 & ngrams2          # القطع المشتركة بين الكلمتين (intersection)
    total = ngrams1 | ngrams2           # كل القطع بدون تكرار (union)

    if len(total) == 0:
        return None 
    
    distance = 1 - (len(shared) / len(total))  # كل ما اشتركوا أكتر، كل ما distance أصغر
    return distance  # shared / total = similarity, 1 - similarity = distance


print(generate_char_ngrams("movie", 2))
print(ngram_distance("movie", "movies", 2))
print(ngram_distance("movie", "moive", 2))
print(ngram_distance("cat", "dog", 2))
print(ngram_distance("cat", "dog", 5))