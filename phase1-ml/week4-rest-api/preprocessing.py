"""
preprocessing.py -- shared cleaning for the scripts in this folder.
Each one does `from preprocessing import preprocess` so the cleaning
is identical everywhere. See the week3 folder's NOTES.md for why this
exact pipeline was chosen (each step was tested in isolation on the
validation set; test accuracy went from 0.8750 to 0.8923).
"""

import re

NEGATIONS = {'not', 'no', 'nor', 'never'}


def expand_contractions(text):
    """
    didn't → did not ، won't → will not ، can't → can not
    لازم تصير قبل ما نفصل علامات الترقيم، وإلا didn't بتتقسم لـ didn ' t
    """
    text = text.replace("’", "'")
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    return text


def mark_negation(words):
    """
    بيدمج كلمة النفي مع الكلمة اللي بعدها:
        not good  → not_good
        never bad → not_bad
    هيك not_good بتصير عمود لحالها بالـ vocabulary وبتاخد وزنها الخاص.
    (ما بندمج مع علامة ترقيم: "not ." بتضل زي ما هي)
    """
    result = []
    i = 0
    while i < len(words):
        word = words[i]
        if word in NEGATIONS and i + 1 < len(words) and re.match(r'\w', words[i + 1]):
            result.append('not_' + words[i + 1])
            i += 2
        else:
            result.append(word)
            i += 1
    return result


def preprocess(text):
    text = text.lower()                                # توحيد الأحرف
    text = re.sub(r'<.*?>', ' ', text)                 # شيل HTML tags زي <br />
    text = re.sub(r'http\S+|www\S+', '', text)         # شيل الروابط
    text = expand_contractions(text)                   # didn't → did not
    text = re.sub(r'([^\w\s])', r' \1 ', text)         # كل علامة ترقيم token لحالها: great! → great !
    text = re.sub(r'\s+', ' ', text).strip()           # مسافة وحدة بين الكلمات

    words = text.split()
    words = mark_negation(words)                       # not good → not_good

    return ' '.join(words)
