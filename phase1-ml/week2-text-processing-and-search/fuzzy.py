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


"""
What is fuzzy string matching?
A way to measure how close two strings are to each other, instead of
just checking if they're exactly equal. It's useful because users can
make typing mistakes (e.g. "moive" instead of "movie"), so we use the
smallest distance value to still return the correct result despite the
typo.

What is a distance measure for strings?
A number that represents how different or similar two strings are --
the smaller it is, the closer they are. There are several ways to
calculate it (e.g. Hamming distance, N-gram distance).
"""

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
"""
What is N-gram distance?

N-gram distance measures how similar two strings are by breaking each into overlapping chunks of n characters (n-grams), 
instead of comparing letter by letter.

    Split both strings into their sets of n-grams.
    distance = 1 - (shared / total), using the intersection and union of those sets.

Identical strings give a distance of 0; completely unrelated ones give a distance closer to 1. 
Unlike Hamming distance, it doesn't require the strings to be the same length.
"""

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
    return distance  # shared / total = similarity // 1 - similarity = distance
                      # ما في أي n-grams مشتركة = 1


"""
# ملاحظة: ليش 1 - (shared/total)؟
# similarity = 1.0 (متطابقتين) → distance = 1 - 1.0 = 0 (لا فرق، متوقع لأنها نفس الكلمة)
# similarity = 0.0 (ولا قطعة مشتركة) → distance = 1 - 0.0 = 1 (أقصى اختلاف ممكن)
# صفر = تطابق تام، رقم أكبر = اختلاف أكبر
"""

print(generate_char_ngrams("movie", 2))
print(ngram_distance("movie", "movies", 2))
print(ngram_distance("movie", "moive", 2))
print(ngram_distance("cat", "dog", 2))
print(ngram_distance("cat", "dog", 5))