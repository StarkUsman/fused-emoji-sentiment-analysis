"""Emoji handling and text pre-processing used in the paper implementation.

The code below is extracted verbatim from notebooks/emoji_sentiment_mlflow.ipynb (the version executed on Kaggle)
so that the local analysis (Part B of the notebook) applies exactly the same pre-processing.
`load_inbuilt_dictionary(path)` must be called once with the Kaggle `Emoji_Dict.p` file before using the
'inbuilt' / 'emojixt' modes.
"""
import html
import io
import pickle
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

for _res in ("stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"):
    nltk.download(_res, quiet=True)

VS_RE = re.compile("[︎️‍⃣\U0001F3FB-\U0001F3FF]")          # variation selectors, ZWJ, skin tones
FLAG_RE = re.compile("[\U0001F1E6-\U0001F1FF]{2}")                               # regional-indicator flags
EMOJI_RE = re.compile("[\U0001F1E6-\U0001F1FF\U0001F000-\U0001FAFF☀-➿"
                      "⬀-⯿←-⇿⌀-⏿⤴⤵〰〽㊗㊙]")
EMOTICON_RE = re.compile(r"(?<!\S)(:-?\)+|:-?\(+|:-?D|;-?\)+|:-?[Pp]|:'\(|<3+|:-?/|:-?\||[xX]D|=\)|=\(|:-?[oO])(?=\s|$|[.!,?])")

def canon_emoticon(e):
    e = e.replace("-", "")
    e = re.sub(r"\)+", ")", e); e = re.sub(r"\(+", "(", e); e = re.sub(r"<3+", "<3", e)
    return {"XD": "xD", ":p": ":P", ":O": ":o"}.get(e, e)


INBUILT_EMOJI = {}

INBUILT_EMOTICON = {
    ":)": "smiley happy face", ":(": "frowning sad face", ";)": "winking face", ":D": "laughing big grin",
    ":P": "face with tongue", ":'(": "crying face", "<3": "heart", ":/": "skeptical face", ":|": "straight face",
    "xD": "laughing face", "=)": "smiley happy face", "=(": "frowning sad face", ":o": "surprised face",
}

EMOJIXT = {
    # --- emojis that occur in the airline dataset -------------------------------------------------
    "🙏": "thankful grateful please", "😂": "laughing hilarious funny", "✈": "flight travel", "😭": "crying sad upset",
    "👍": "good great approve", "😡": "angry furious", "😢": "sad disappointed", "❤": "love wonderful",
    "😊": "happy pleased", "👏": "applause excellent well done", "😉": "playful wink happy", "✌": "peace good",
    "😩": "weary frustrated tired", "😁": "happy grinning", "😒": "annoyed unamused", "😃": "happy excited",
    "👎": "bad disapprove", "👌": "perfect good okay", "🆘": "help emergency problem", "💙": "love",
    "😄": "happy joyful", "😔": "sad disappointed", "☺": "happy content", "😍": "love adore amazing",
    "💔": "heartbroken sad", "😕": "confused disappointed", "❄": "snow cold", "💗": "love",
    "🎉": "celebration happy", "😤": "frustrated angry", "🙌": "celebrate praise great", "😞": "disappointed sad",
    "😜": "playful joking", "😑": "annoyed expressionless", "💕": "love", "😎": "cool awesome", "😀": "happy",
    "🎀": "gift cute", "🌴": "vacation holiday", "👠": "fashion", "⭐": "star excellent", "🇺🇸": "usa",
    "🇬🇧": "uk", "😥": "sad worried", "💩": "terrible awful crap", "😏": "smug sarcastic", "😳": "shocked embarrassed",
    "😐": "neutral unimpressed", "👀": "watching", "💺": "seat", "😘": "kiss love", "♥": "love", "🙅": "no refuse",
    "😫": "tired exhausted frustrated", "😖": "frustrated upset", "💝": "love gift", "☀": "sunny", "💯": "perfect excellent",
    "😠": "angry mad", "🚶": "walking", "🍅": "tomato", "🌞": "sunny happy", "😱": "shocked scared", "😻": "love adore",
    "💁": "helpful information", "😆": "laughing happy", "🔵": "blue", "💜": "love", "🍷": "wine relax",
    "🍸": "cocktail relax", "👸": "princess", "🌏": "world travel", "✨": "sparkle amazing", "👋": "hello goodbye",
    "👿": "angry evil", "😬": "awkward nervous", "😋": "delicious tasty", "🌟": "star excellent", "🍻": "cheers celebration",
    "😷": "sick ill", "👊": "fist bump respect", "☕": "coffee", "👺": "angry", "⛄": "snow winter",
    "😓": "stressed disappointed", "🙉": "not listening", "💤": "sleepy bored", "🆖": "no good bad", "✔": "done correct good",
    "✅": "done correct good", "❌": "no wrong bad", "😈": "mischievous", "💪": "strong", "😪": "sleepy tired",
    "😣": "struggling frustrated", "📱": "phone", "💖": "love", "😅": "relieved nervous", "🚫": "prohibited no",
    "↔": "", "🎵": "music", "❗": "important", "🐴": "horse", "🐩": "dog", "📲": "phone call", "🙈": "embarrassed",
    "💘": "love", "👉": "", "🚪": "door", "😵": "dizzy shocked", "🎲": "gamble risk", "⌚": "time waiting",
    "🐳": "whale", "😮": "surprised", "😲": "astonished shocked", "😦": "frowning worried", "➡": "",
    # --- other common emojis ---------------------------------------------------------------------
    "🤬": "furious angry", "🤔": "thinking doubtful", "🙄": "annoyed eye roll", "😴": "sleepy bored", "🤮": "disgusted",
    "🤢": "sick disgusted", "😇": "blessed grateful", "🥰": "love adore", "🤩": "amazing excited", "😌": "relieved calm",
    "🥺": "pleading sad", "😰": "anxious worried", "😨": "scared fearful", "🤗": "hug grateful", "🤦": "facepalm frustrated",
    "🤷": "unsure whatever", "😶": "speechless", "💀": "dead exhausted", "🔥": "awesome amazing", "🎊": "celebration",
    "🥳": "celebration happy", "😹": "laughing", "🤣": "laughing hilarious", "🙂": "happy", "🙃": "sarcastic",
    "😟": "worried", "😧": "anguished", "😯": "surprised", "🤯": "shocked", "😪": "sleepy", "🤐": "silent",
    "👍🏻": "good great approve", "🖕": "angry insult", "💸": "expensive money", "💰": "money", "⏰": "time late",
    "⌛": "waiting delay", "⏳": "waiting delay", "🛫": "departure flight", "🛬": "arrival flight", "🧳": "luggage",
    "💼": "luggage", "🎒": "bag", "🏆": "winner best", "🥇": "best winner", "😗": "kiss", "😙": "kiss happy",
    "😚": "kiss love", "😛": "playful", "😝": "playful laughing", "🤑": "money", "🤓": "nerd", "😺": "happy",
    "😸": "happy grinning", "😼": "smug", "😽": "kiss", "🙀": "shocked", "😿": "crying sad", "😾": "angry",
    "💓": "love", "💞": "love", "💟": "love", "❣": "love", "💛": "love", "💚": "love", "🖤": "sad", "💋": "kiss love",
    "👻": "playful", "🙆": "okay", "🙋": "hello", "🙇": "sorry apologize", "🤝": "agreement deal", "👐": "welcome",
    "🤞": "hopeful luck", "🤘": "awesome", "🤙": "call", "✋": "stop", "👆": "", "👇": "", "👈": "",
    "🌈": "hope happy", "☔": "rain", "⚡": "storm", "🌧": "rain", "⛈": "storm", "🌨": "snow", "🌪": "storm",
    "🍾": "celebration", "🎁": "gift", "🎂": "birthday happy", "🍕": "food", "🍔": "food", "🍺": "beer",
    "🚀": "fast awesome", "🚨": "alert emergency", "⚠": "warning", "💥": "boom", "💫": "dizzy", "😷": "sick",
    "🤒": "sick", "🤕": "hurt", "🤧": "sick", "🥵": "hot", "🥶": "cold freezing", "😵": "dizzy", "🤡": "clown stupid",
    "👹": "angry monster", "💢": "angry", "👑": "king best", "🎶": "music", "😨": "scared", "🆗": "okay",
    "🆒": "cool", "🆕": "new", "🆓": "free", "❓": "question confused", "❔": "question", "‼": "important",
    "⁉": "confused shocked", "💬": "message", "📞": "phone call", "☎": "phone call", "📧": "email", "🔙": "back",
    "🔝": "top best", "🔜": "soon", "👎🏻": "bad disapprove", "🥴": "dizzy confused", "🥱": "bored tired",
    "🫠": "embarrassed", "🫤": "disappointed", "😤": "frustrated angry",
}
EMOJIXT = {VS_RE.sub("", k): v for k, v in EMOJIXT.items()}
EMOJIXT_EMOTICON = {
    ":)": "happy pleased", ":(": "sad disappointed", ";)": "playful happy", ":D": "very happy laughing",
    ":P": "playful joking", ":'(": "crying sad", "<3": "love", ":/": "annoyed unsure", ":|": "unimpressed neutral",
    "xD": "laughing funny", "=)": "happy pleased", "=(": "sad disappointed", ":o": "surprised shocked",
}
EMOJIXT_FULL = dict(EMOJIXT)   # filled with the in-built fallback by load_inbuilt_dictionary()


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_inbuilt_dictionary(path):
    """Load the Kaggle emoji dictionary (name -> emoji) without allowing any object construction."""
    with open(path, "rb") as fh:
        name2emoji = _SafeUnpickler(io.BytesIO(fh.read())).load()
    INBUILT_EMOJI.clear()
    for name, emo in name2emoji.items():
        INBUILT_EMOJI.setdefault(VS_RE.sub("", emo), name.strip(":").replace("_", " ").replace("-", " ").lower())
    EMOJIXT_FULL.clear()
    EMOJIXT_FULL.update({**INBUILT_EMOJI, **EMOJIXT})


NEGATIONS = {"not", "no", "nor", "never", "against", "don", "didn", "doesn", "isn", "wasn", "weren", "aren",
             "couldn", "shouldn", "wouldn", "won", "hasn", "haven", "hadn", "mustn", "needn"}
STOP = set(stopwords.words("english")) - NEGATIONS
LEMMATIZER, STEMMER = WordNetLemmatizer(), PorterStemmer()
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")

def handle_emojis(text, mode):
    """mode: 'remove' (Variant I) | 'inbuilt' (Variant II) | 'emojixt' (Variant III)"""
    emo_map, emot_map = {"remove": ({}, {}), "inbuilt": (INBUILT_EMOJI, INBUILT_EMOTICON),
                         "emojixt": (EMOJIXT_FULL, EMOJIXT_EMOTICON)}[mode]
    text = VS_RE.sub("", html.unescape(text))
    text = EMOTICON_RE.sub(lambda m: f" {emot_map.get(canon_emoticon(m.group()), '')} ", text)
    text = FLAG_RE.sub(lambda m: f" {emo_map.get(m.group(), '')} ", text)
    text = EMOJI_RE.sub(lambda m: f" {emo_map.get(m.group(), '')} ", text)
    return text

def preprocess_ml(text, mode):
    t = handle_emojis(text, mode)
    t = URL_RE.sub(" ", t); t = MENTION_RE.sub(" ", t)
    t = t.lower().replace("#", " ")
    t = re.sub(r"n't\b", " not", t)
    t = re.sub(r"[^a-z\s]", " ", t)                 # digits, special symbols, punctuation
    tokens = [w for w in word_tokenize(t) if w not in STOP and len(w) > 1]
    tokens = [STEMMER.stem(LEMMATIZER.lemmatize(w)) for w in tokens]
    return " ".join(tokens)

def preprocess_bert(text, mode):
    t = handle_emojis(text, mode)
    t = URL_RE.sub(" ", t); t = MENTION_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


MODES = {"V1": "remove", "V2": "inbuilt", "V3": "emojixt"}
