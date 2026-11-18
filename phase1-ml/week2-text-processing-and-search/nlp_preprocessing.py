import pandas as pd
import re          #to clean the text
import nltk        #for NLP tasks such as stopwords and stemming.

from nltk.corpus import stopwords    #remove common words
from nltk.stem import PorterStemmer  #reduce words to their root 
from nltk.tokenize import word_tokenize  #split text into tokens

nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')


data = pd.read_csv("IMDB Dataset.csv")


stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


def preprocess(text):
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text) # ''   → remove HTML and add NOTHING /// ' '  → remove HTML and add a SPACE

    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text) # sub means replace

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text) # re.sub(pattern, replacement, text)

    # Remove digits
    text = re.sub(r'\d+', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    # Stopwords are common words like: "a", "the", "and"

    words = text.split() # ["this", "is", "a", "good", "movie"]
    words = [w for w in words if w not in stop_words]

    # Stemming
    # reduces words to their basic/root form  --- Example: playing, played, plays → play

    words = [stemmer.stem(word) for word in words]
    return ' '.join(words) # Put the words back together


# Take every review and send it through my preprocess() function.
data['clean_review'] = data['review'].apply(preprocess) #Create a new column called clean_review

# Print the first 5 cleaned reviews
print(data['clean_review'].head())


# ---------------- Tokenization comparison ----------------

# Take the original review, NOT the processed review
raw = data['review'][0]


# My tokenizer -- split() separates words based on spaces.
my_tokens = raw.split()

print("My tokenizer:")
print(my_tokens[:20]) # Print first 20 tokens


# NLTK tokenizer
nltk_tokens = word_tokenize(raw)

print("NLTK tokenizer:")
print(nltk_tokens[:20])


# spaCy tokenizer
import spacy

nlp = spacy.blank("en")
spacy_tokens = [token.text for token in nlp(raw)]

print("spaCy tokenizer:")
print(spacy_tokens[:20]) 


# Compare number of tokens
print("Number of tokens:")
print("My tokenizer:", len(my_tokens))
print("NLTK:", len(nltk_tokens))
print("spaCy:", len(spacy_tokens))

