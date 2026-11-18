from elasticsearch import Elasticsearch


# ---------------- Connect to Elasticsearch ----------------

client = Elasticsearch(
    "h",
    api_key="c"
)

# Check the connection
print(client.info()) # معلومات عن السيرفر


# ---------------- Check the Index ----------------

index_name = "imdb_reviews"

# Check if the index already exists
print("Index exists:", client.indices.exists(index=index_name))  # متل "الجدول" أو "المجلد" يلي رح تتخزن فيه الداتا


# ---------------- Add Documents ----------------
"""
Add Documents == indexing

كل مرة بتنادي client.index(...):

- الـ document: بياخد الداتا يلي بعتيتيها ({"review": "...", "sentiment": "..."})
- يعمل tokenize: بيقسم النص لكلمات (tokens) -- بيعمل preprocessing شبيه يلي عملناه يدويًا
- يبني inverted index تلقائيًا بالخلفية: يربط كل كلمة برقم الـ document
- يخزن كل شي: الـ document الأصلي + الـ index بحيث يصير جاهز للبحث
"""

documents = [
    {
        "review": "This movie was amazing and I really enjoyed it.",
        "sentiment": "positive"
    },
    {
        "review": "The movie was boring and the acting was terrible.",
        "sentiment": "negative"
    },
    {
        "review": "I loved the story and the acting was great.",
        "sentiment": "positive"
    }
]

# Add each document to the index
for document in documents:
    response = client.index(
        index=index_name,
        document=document,
        refresh="wait_for"
    )

    # Print the ID of the added document
    print("Added document:", response["_id"])


# ---------------- Search ---------------- Elasticsearch = inverted index + TF-IDF/scoring + ranking

# Search for documents that contain the word "amazing"
query = {
    "match": {
        "review": "amazing"
    }
}

# Send the search query to Elasticsearch
response = client.search(  # "دور عن مستندات فيها كلمة amazing"
    index=index_name,
    query=query
)

print("\nSearch response:")
print(response)


# ---------------- Display Search Results ----------------

# Elasticsearch finds the matching documents
# Each document gets a score based on how well it matches the query
# The results are returned sorted by score

for hit in response["hits"]["hits"]:

    # "_source" contains the original document that we stored
    print(hit["_source"])

"""
"amazing"
   ↓
Elasticsearch يبحث عنها
   ↓
يجد الـ documents المطابقة
   ↓
يعطي كل document Score
   ↓
يرتب النتائج حسب الـ Score
   ↓
يعرض النتائج
   ↓
"_source" = الـ document نفسه اللي خزناه
"""
