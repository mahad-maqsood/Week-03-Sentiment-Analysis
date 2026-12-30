# Import libraries
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor", "never", "but"}

# "not happy" -> "not_happy", "never good" -> "never_good", "don't like" -> "dont_like"
def mark_negation(t):
    t = re.sub(r"\b(not|never|no|cannot|can't|don't|didn't|isn't|wasn't|won't|doesn't)\s+(\w+)",
               lambda m: f"{m.group(1).replace(chr(39), '')}_{m.group(2)}", t)
    return t


def preprocess_text(text):
    # Handle empty or missing text
    if not isinstance(text, str):
        return ""

    # Lowercase (and turn "wasn't" into "was not")
    text = text.lower().replace("’", "'")
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = text.replace("n't", " not")

    # Remove punctuation
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = mark_negation(text)

    # Remove extra spaces
    text = " ".join(text.split())

    # Tokenization
    tokens = word_tokenize(text)

    # Remove stop words
    tokens = [word for word in tokens if word not in STOP_WORDS]

    return " ".join(tokens)