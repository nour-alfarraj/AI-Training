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