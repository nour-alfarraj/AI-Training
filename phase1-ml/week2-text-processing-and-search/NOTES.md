# Notes — week2-text-processing-and-search

Detailed theory notes and Q&A from the training plan — moved out of the code for readability. See the .py files for the implementation.

## fuzzy.py

**What is fuzzy string matching?**
A way to measure how close two strings are to each other, instead of just checking if they're exactly equal. It's useful because users can make typing mistakes (e.g. "moive" instead of "movie"), so we use the smallest distance value to still return the correct result despite the typo.

**What is a distance measure for strings?**
A number that represents how different or similar two strings are — the smaller it is, the closer they are. There are several ways to calculate it (e.g. Hamming distance, N-gram distance).

**What is N-gram distance?**
N-gram distance measures how similar two strings are by breaking each into overlapping chunks of n characters (n-grams), instead of comparing letter by letter.

- Split both strings into their sets of n-grams.
- `distance = 1 - (shared / total)`, using the intersection and union of those sets.

Identical strings give a distance of 0; completely unrelated ones give a distance closer to 1. Unlike Hamming distance, it doesn't require the strings to be the same length.

Why `1 - (shared/total)`: similarity = 1.0 (identical) → distance = 0 (no difference, expected since it's the same word). Similarity = 0.0 (no shared n-grams) → distance = 1 (maximum possible difference).

## indexing.py

**Q1: What is indexing and how do documents get indexed?**
Indexing means organizing the data in a way that lets you find information quickly, instead of scanning everything from scratch every time.

The most common approach is the inverted index: instead of asking "what words are in this document?", you flip it around to "which documents contain this word?". So each word becomes a key, and its value is a list of the IDs of every document that word appears in.

Example:
```
Review 0 → movie great boring
Review 1 → movie amazing
Review 2 → boring movie
```
becomes
```
movie   → {0, 1, 2}
great   → {0}
boring  → {0, 2}
amazing → {1}
```

**Q2: What is TF-IDF?**
TF-IDF measures how important a word is in one review, compared to how common it is across all the other reviews.

- TF (Term Frequency): how often the word appears in that review.
- IDF (Inverse Document Frequency): how rare the word is across all reviews — common words get a low IDF, rare words get a high one.
- TF-IDF = TF × IDF

The higher the score, the more that word stands out for that specific review. Sometimes a document gets a very high TF-IDF for a word that's rare across the whole corpus but appears densely in that one document.

**TF-IDF pipeline:**
```
Review → words → TF (how often in this review?) → DF (in how many reviews?)
       → IDF (rare or common?) → TF × IDF → importance of the word in this review
```

**Q3: How does ranking work for any query the user types?**
1. The query itself goes through the same preprocessing (lowercase, stopword removal, stemming) as every review.
2. For each word in the query, go back to the inverted index and get which reviews contain that word.
3. For each of those reviews, sum up the precomputed TF-IDF scores of the query words present in it — this is the relevance score.
4. Sort the reviews in descending order by that score → the highest score = the most relevant to the query.

**Q4: How do most search engines work?**
*Preparation phase* (happens once, on the whole dataset, before any search): the text is split into tokens, an inverted index is built, and TF-IDF is computed for every word in every document. All of this is precomputed and stored ready to use.

*Search phase* (happens every time a user submits a query): the prebuilt inverted index is used to quickly find which documents contain the query's words, without scanning the whole dataset again. Then the precomputed TF-IDF values for those words are retrieved and ranking is done by summing scores and sorting.

Why separate the two phases? If a search engine had to rebuild the index and recompute TF-IDF from scratch for every single search, each query would take way too long. So the heavy work is done once in advance, and at search time only the precomputed results are used — which is why results come back so fast even over massive datasets.

## nlp_preprocessing.py

**Regex cheatsheet used in `preprocess()`:** `\d` digit, `\s` space, `\w` word, `\S` not space, `+` one or more, `*` zero or more, `|` OR, `[]` group, `^` NOT.

**Tokenizer comparison** (on the first review): my tokenizer (plain `split()`) produced 307 tokens, NLTK's `word_tokenize` produced 380, spaCy's blank-English tokenizer produced 359. The counts differ because each tokenizer uses different rules for what counts as a token — e.g. `"you'll"` stays one token with plain `split()`, but NLTK/spaCy split it into `"you"` + `"'ll"`; `"hooked."` stays one token with `split()` but splits into `"hooked"` + `"."` with the others.

**What is tokenization and why is it crucial for NLP?**
Splitting text into smaller pieces called tokens (e.g. `"this is a good movie"` → `["this", "is", "a", "good", "movie"]`). It's important because NLP models process text as tokens, not raw strings.

**Word-level vs. subword-level vs. character-level tokenization:**
- Word-level: uses complete words — `"playing football"` → `["playing", "football"]`.
- Subword-level: breaks words into smaller pieces — `"unhappiness"` → `["un", "happi", "ness"]`.
- Character-level: breaks words into individual characters — `"cat"` → `["c", "a", "t"]`.

**BPE, WordPiece, SentencePiece — what they are and when to use each:**
- **BPE (Byte Pair Encoding):** learns common pieces that appear frequently and combines them into tokens. Useful for general NLP tasks and modern language models.
- **WordPiece:** breaks words into common subword pieces; used by BERT. Useful when working with models such as BERT.
- **SentencePiece:** works directly with raw text (doesn't need `split()` first) and uses a trained model to decide how to divide text into tokens. Useful for raw text and languages where spaces don't clearly separate words.

## elasticsearch_test.py

**Adding documents == indexing.** Every `client.index(...)` call: takes the document data, tokenizes it (preprocessing similar to what's done manually elsewhere in this project), builds an inverted index automatically in the background (links each word to the document's ID), and stores both the original document and the index so it's ready for search.

**Search pipeline:** query → Elasticsearch searches for it → finds matching documents → scores each one → sorts results by score → returns them → `"_source"` is the original document we stored. Elasticsearch is conceptually the same inverted-index + TF-IDF/scoring + ranking pipeline built by hand in `indexing.py`, just production-grade.
