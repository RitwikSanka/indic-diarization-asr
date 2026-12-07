"""Text cleanup applied identically to reference transcripts and model outputs before WER.

The references write English words twice, as a native-script spelling plus the English in
brackets: "कॉफी(coffee)", "ट्राई {try}", "பிஹைண்ட்வுட்ஸ் [behindwoods]" (three bracket styles),
"स्पेशल(special)-चा", and numbers as "एक(1)".
No ASR model writes that double form. Decision (2026-12-02): keep the original-language
(native-script) word only and drop the bracket -> "कॉफी", "एक", "स्पेशलचा".

Other steps:
  - Non-speech tags such as <noise>, <laughter>, <unintelligible> are removed (they aren't words).
  - Punctuation (. , ? ! । ॥ " ' : ; etc.) is removed when keep_punct=False, kept when True.
    Only punctuation is touched: vowel signs, nasal marks (anusvara ं, chandrabindu ँ), nukta
    and virama are part of the spelling and are never removed.
  - Latin letters (e.g. English words a model writes in Latin script) are lower-cased;
    whitespace is collapsed.

Usage:
  from textnorm import normalize
  normalize("तुमचं कॉफी(coffee) क्रिकेट(cricket)-वर स्वागत.")                    # no punctuation
  normalize("तुमचं कॉफी(coffee) क्रिकेट(cricket)-वर स्वागत.", keep_punct=True)   # with punctuation
"""
import re
import unicodedata

TAG_RE = re.compile(r"<[^>]*>")
# native word + optional space + (english) or {english}, optionally followed by "-" before a suffix
GLOSS_RE = re.compile(r"(\S+?)\s?[\(\{\[][^\)\}\]]*[\)\}\]]-?")


def _strip_punct(text: str) -> str:
    # Unicode category P* = punctuation. Indic vowel signs/nasal marks are M*, so untouched.
    return "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)


def normalize(text: str, keep_punct: bool = False) -> str:
    """Return the cleaned text. See module docstring for the rules."""
    text = unicodedata.normalize("NFC", text)
    text = TAG_RE.sub(" ", text)
    # "स्पेशल(special)-चा" -> "स्पेशलचा"  (suffix stays attached, as in native spelling)
    # otherwise a space follows, so a missing space in the labels ("ಫಸ್ಟ್ (first)ಸಾಂಗ್(song)",
    # 293 cases) doesn't glue two words together
    text = GLOSS_RE.sub(lambda m: m.group(1) + ("" if m.group(0).endswith("-") else " "), text)
    if not keep_punct:
        text = _strip_punct(text)
    text = re.sub(r"[A-Za-z]+", lambda m: m.group(0).lower(), text)
    return " ".join(text.split())


if __name__ == "__main__":
    examples = [
        "आणि तुमचं सगळ्यांचं कॉफी(coffee) क्रिकेट(cricket) आणि बरंच काही म्हणजे सीसीबीके(CCBK)-वर स्वागत",
        "हुँ। कब से ट्राई {try} कर रही हूँ मैं। ये लैपटॉप {laptop} में कुछ प्रॉब्लम {problem} है।",
        "<laughter> आज आपण हा अजून एक(1) भाग, बरोबर?",
        "मुझे बिल्कुल ही मैं इडनी फ़ाइन (fine) महसूस कर रहा हूँ।",
    ]
    for e in examples:
        print("RAW        :", e)
        print("no punct   :", normalize(e))
        print("with punct :", normalize(e, keep_punct=True))
        print()
