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


# ---------------- Inverted Index ---------------- 

"""
Q1: What is indexing and how do documents get indexed?

Indexing means organizing the data in a way that lets you find information quickly, instead of scanning everything from scratch every time.

The most common approach is the inverted index: instead of asking "what words are in this document?", you flip it around to "which documents contain this word?".

So each word becomes a key, and its value is a list of the IDs of every document that word appears in.
______________________________________________________________

enumerate -- بتعطيني زوج (review_id + review_text) 
Review 0 → movie great boring
Review 1 → movie amazing
Review 2 → boring movie
بصير : 
movie   → {0, 1, 2}
great   → {0}
boring  → {0, 2}
amazing → {1}

بدل "شو كلمات هالمستند؟"، صار "بأي مستندات هاي الكلمة؟"
"""

def build_inverted_index(reviews):
    inverted_index = {}

    for review_id, review_text in enumerate(reviews):
        words = review_text.split()  # بتقسم هاي المراجعة تحديدًا (مش كل الداتا)
        for word in words:

            # الشرط هاد يحمي من (KeyError) -- لما تكون الكلمة مش موجودة
            # أصلاً بالـ dictionary، فلازم نجهزله set فاضية قبل ما نضيف عليه أي شي
            if word not in inverted_index:
                inverted_index[word] = set()

            # add لأنه استخدمت set // نضيف رقم المراجعة عطول -- set بترفض التكرار تلقائيًا
            inverted_index[word].add(review_id)

    return inverted_index

inverted_index = build_inverted_index(data['clean_review'])

print(inverted_index["boring"])  # ارقام ال reviews
print(len(inverted_index["movi"]))   # عدد العناصر الموجودة داخل الـ set // عدد ال reviews

# ---------------- TF-IDF ----------------
"""
Q2: What is TF-IDF?

TF-IDF measures how important a word is in one review, compared to how common it is across all the other reviews.

- TF (Term Frequency): how often the word appears in that review.
- IDF (Inverse Document Frequency): how rare the word is across all reviews — common words get a low IDF, rare words get a high one.
- TF-IDF = TF × IDF

The higher the score, the more that word stands out for that specific review.
"""

def calculate_tf_idf(words, total_documents, inverted_index): # documents = reviews
    scores = {} # بخزن TF-IDF لكل كلمة
    total_words = len(words)

    for word in set(words): # set(words) -- تجنب إعادة حساب نفس النتيجة لنفس الكلمة عدة مرات
        # TF:نسبة ظهورها من إجمالي كلمات الـ Review
        tf = words.count(word) / total_words

        # DF: في كم document ظهرت الكلمة 
        df = len(inverted_index[word])

        # IDF:هل الكلمة شائعة جدًا  أم نادرة في ال reviews
        idf = math.log(total_documents / df) #عدد ال reviews يلي بتحتوي على الكلمة 
        # # IDF: كلما كانت الكلمة أندر بين الـ Reviews، تكون قيمة IDF أكبر !!

        # TF-IDF -- ما مدى أهمية الكلمة في هذه الـ Review
        scores[word] = tf * idf

    return scores # رجّعلي الـ dictionary اللي فيه الكلمات وTF-IDF تبعها


# Choose one review
review_words = data['clean_review'].iloc[0].split() # split = list

# Calculate TF-IDF for every word
scores = calculate_tf_idf(
    review_words,
    len(data),
    inverted_index
)
# Print the results
for word, score in scores.items():
    print(word, ":", score)

"""
Review
   ↓
الكلمات
   ↓
TF
كم مرة ظهرت الكلمة داخل الـ Review؟
   ↓
DF
في كم Review ظهرت الكلمة؟
   ↓
IDF
هل الكلمة نادرة أم شائعة؟
   ↓
TF × IDF
   ↓
TF-IDF
   ↓
مدى أهمية الكلمة في الـ Review

احيانا لو مستند معين عنده TF-IDF -- عالية جدًا  ( الكلمة نادرة بباقي المستندات بس موجودة بكثافة هون)-
"""
"""
Q3: How does ranking work for any query the user types?

1. The query itself goes through the same preprocessing (lowercase, stopword removal, stemming) as every review.
2. For each word in the query, we go back to the inverted index and get which reviews contain that word.
3. For each of those reviews, we sum up the precomputed TF-IDF scores of the query words present in it — this is the relevance score.
4. We sort the reviews in descending order by that score → the highest score = the most relevant to the query.
__________________________________________
Q4: How do most search engines work?

Preparation phase (happens once, on the whole dataset, before any search):
First, the text is split into tokens. Then, an inverted index is built to
know which documents contain each word. After that, TF-IDF is computed
for every word in every document, to know how often each word appears
and how rare it is. All of this is precomputed and stored ready to use.

Search phase (happens every time a user submits a query):
The prebuilt inverted index is used to quickly find which documents
contain the query's words, without scanning the whole dataset again.
Then, the precomputed TF-IDF values for those words are retrieved for
each matching document. Finally, ranking is done by summing the TF-IDF
scores of the query's words for each document, and sorting documents
from highest score (most relevant) to lowest.

Why separate the two phases? If a search engine had to rebuild the index
and recompute TF-IDF from scratch for every single search, each query
would take way too long. So the heavy work (tokenization, indexing,
TF-IDF) is done once in advance, and at search time only the precomputed
results are used -- which is why results come back so fast even over
massive datasets.
"""