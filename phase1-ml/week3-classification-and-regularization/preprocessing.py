"""
preprocessing.py -- التنظيف المشترك للأربع ملفات

كل ملف بيعمل:  from preprocessing import preprocess
عشان يكون التنظيف واحد بالضبط بكل الملفات.

ليش هاد التنظيف بالذات؟
ما اخترناه عشان "المعتاد". اختبرنا كل خطوة لحالها بـ preprocessing_experiment.py
على الـ validation set، وخلّينا بس اللي أثبت إنه بيفيد مسألة الـ sentiment:

  خطوة التنظيف            | القديم     | الجديد      | أثرها لما غيّرناها (macro F1)
  ------------------------|------------|-------------|-------------------------------
  lowercase               | ✓          | ✓           | الإلغاء ما فرق (+0.0003)
  شيل HTML                | ✓          | ✓           | الإلغاء ما فرق (+0.0008)
  شيل الروابط             | ✓          | ✓           | الإلغاء ما فرق (-0.0001)
  علامات الترقيم          | بنشيلها    | tokens      | +0.0026  (مثلاً "?" أكتر بمرتين بالـ negative)
  الأرقام                 | بنشيلها    | بنخليها     | +0.0036  (تقييمات زي 7/10 و 8/10)
  الـ stopwords           | بنشيلها    | بنخليها     | +0.0052  (فيها no, wasn't, couldn't...)
  stemming                | ✓          | ✗           | +0.0041
  النفي (not_good)        | ✗          | ✓           | +0.0095  (أكبر تحسن لحاله)

  النتيجة على الـ test (C=1):  0.8750 → 0.8923

ملاحظة مهمة: الإبقاء على "not" لحاله ما حسّن (-0.0007)، بس دمجه مع
الكلمة اللي بعده (not_good) حسّن كتير. هاد بيثبت فكرة الـ hypothesis space:
Logistic Regression بوزن لكل كلمة ما بيقدر يمثّل إنه "not" بتقلب معنى
الكلمة اللي بعدها، إلا إذا عطيناه feature جديدة بتمثّل الزوج مع بعض.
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
