

import re
import string
from collections import Counter
import pandas as pd
import nltk
from nltk.corpus import twitter_samples, stopwords
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import WordNetLemmatizer

# Download the data NLTK needs (only downloads the first time)
nltk.download("twitter_samples", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)


# ---------- helpers to print the output neatly ----------
def print_title(text):
    print()
    print("=" * 70)
    print(" " + text)
    print("=" * 70)

def print_table(headers, rows):
    # width of each column = longest value in that column
    widths = [max(len(str(x)) for x in [h] + [r[i] for r in rows]) for i, h in enumerate(headers)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(line)
    print("| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, widths)) + " |")
    print(line)
    for r in rows:
        print("| " + " | ".join(str(x).ljust(w) for x, w in zip(r, widths)) + " |")
    print(line)


# ---------- 1. Load the dataset ----------
positive = twitter_samples.strings("positive_tweets.json")
negative = twitter_samples.strings("negative_tweets.json")
df = pd.DataFrame({"text": positive + negative,
                   "label": ["positive"] * len(positive) + ["negative"] * len(negative)})

print_title("1. DATASET")
print_table(["Item", "Value"], [
    ["Number of records (tweets)", len(df)],
    ["Positive tweets", len(positive)],
    ["Negative tweets", len(negative)],
    ["Columns", ", ".join(df.columns)],
])


# ---------- 2. Missing data ----------
print_title("2. MISSING DATA")
print_table(["Check", "Count"], [
    ["Missing values in 'text'", df["text"].isnull().sum()],
    ["Missing values in 'label'", df["label"].isnull().sum()],
    ["Empty tweets", (df["text"].str.strip() == "").sum()],
])


# ---------- 3. Example tweets ----------
print_title("3. EXAMPLE TWEETS")
examples = df.sample(5, random_state=1)
rows = []
for i, (text, label) in enumerate(zip(examples["text"], examples["label"]), start=1):
    text = text.replace("\n", " ")
    rows.append([i, label, text[:60] + ("..." if len(text) > 60 else "")])
print_table(["#", "Label", "Tweet"], rows)


# ---------- 4. Preprocessing ----------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = text.lower()                                           # a) lowercase
    text = re.sub(r"http\S+|@\w+", "", text)                      #    (remove links and @usernames)
    tokens = wordpunct_tokenize(text)                             # b) tokenization
    tokens = [t for t in tokens if t.isalpha()]                   # c) remove punctuation, numbers, emojis
    tokens = [t for t in tokens if t not in stop_words]           # d) remove stop words
    tokens = [lemmatizer.lemmatize(t) for t in tokens]            # e) lemmatization
    return tokens

# show every step on one short example tweet (first tweet with 6-10 words and a @username)
example = next(t for t in df["text"] if 6 <= len(t.split()) <= 10 and "@" in t)
a = " ".join(re.sub(r"http\S+|@\w+", "", example.lower()).split())
b = wordpunct_tokenize(a)
c = [t for t in b if t.isalpha()]
d = [t for t in c if t not in stop_words]
e = [lemmatizer.lemmatize(t) for t in d]

print_title("4. PREPROCESSING STEPS (one example tweet)")
print_table(["Step", "Result"], [
    ["Original tweet", example.replace("\n", " ")],
    ["a) Lowercase (+ no links/@users)", a],
    ["b) Tokenization", b],
    ["c) Remove punctuation", c],
    ["d) Remove stop words", d],
    ["e) Lemmatization", e],
])

df["tokens"] = df["text"].apply(preprocess)          # clean all 10,000 tweets
print(f"\nAll {len(df)} tweets were cleaned with the same steps.")


# ---------- 5. Most common words ----------
counts = Counter()
for tokens in df["tokens"]:
    counts.update(tokens)
top10 = counts.most_common(10)

print_title("5. TOP 10 MOST COMMON WORDS")
print_table(["Rank", "Word", "Count"], [[i, w, c] for i, (w, c) in enumerate(top10, start=1)])


# ---------- 6. Visualization (text bar chart) ----------
print_title("6. VISUALIZATION: TOP 10 WORDS")
biggest = top10[0][1]
print("+" + "-" * 63 + "+")
for word, count in top10:
    bar = "#" * round(count / biggest * 40)          # longest bar = 40 characters
    print(f"| {word:>12} | {bar:<40} {count:>5} |")
print("+" + "-" * 63 + "+")


# ---------- 7. Why preprocessing is important ----------
print_title("7. WHY TEXT PREPROCESSING IS IMPORTANT")
print_table(["Reason", "Explanation"], [
    ["Consistency", "'Happy', 'happy' and 'happy!' become the same word"],
    ["Removes noise", "Links, punctuation and stop words carry little meaning"],
    ["Smaller vocabulary", "Lemmatization joins forms of a word (thanks -> thank)"],
    ["Better AI results", "Models learn from clean, meaningful words"],
])
