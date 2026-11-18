def ttr(tokens):
    ntokens = len(tokens)
    types = set(tokens)
    ntypes = len(types)
    ttr = ntypes / ntokens
    return ttr  # بستخدمها بدل امر الطباعة حتى اقدر احفظ القيم و استخدمها بمكان ثاني


def gr(tokens, n):
    all_grams = []
    for i in range(len(tokens) - n + 1):
        new = " ".join(tokens[i:i+n])
        all_grams.append(new)
    return all_grams


def unique_words(tokens):
    x = set(tokens)
    return x




tokens = ["I", "love", "this", "movie"]

print("TTR:", ttr(tokens))

print("Bigrams:", gr(tokens, 2))  # bigram = زوج كلمات
print("Trigrams:", gr(tokens, 3)) #trigram = 3 كلمات

print("Unique words:", unique_words(tokens))




def word_frequency(tokens):
    freq = {}  # to save {key:value}
    for word in tokens:
        if word in freq:
            freq[word] = freq[word] + 1   # أو freq[word] += 1
        else:
            freq[word] = 1
    return freq

freq = word_frequency(tokens)
top10 = sorted(freq.items(), key = lambda x: x[1], reverse = True)[:10]
print("Top 10 :", top10)



def legomena(freq):
    hapax_c = 0
    dis_c = 0

    for word in freq:
        if freq[word] == 1:
          hapax_c =+1
        if freq[word] == 2:
            dis_c =+1

    hapax_ratio = hapax_c / len(freq)
    dis_ratio = dis_c / len(freq)

    return hapax_ratio, dis_ratio



