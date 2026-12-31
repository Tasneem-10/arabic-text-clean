#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean and normalise Arabic text before NLP training.

Single file, standard library only, Python 3.8+.

    python arabic_text_clean.py input.txt -o clean.txt
    python arabic_text_clean.py --json
    python arabic_text_clean.py --text "كِتَابٌ" --remove-punctuation

What it does, in order:
  1. Unicode NFC (so a decomposed hamza composes back onto its alef)
  2. strips tashkeel (harakat and Quranic marks) unless --keep-diacritics
  3. strips tatweel (kashida)
  4. strips zero-width and bidi control characters
  5. normalises alef variants (أ إ آ ٱ) to bare alef
  6. normalises taa marbuta (ة -> ه) and alef maqsura (ى -> ي) unless kept
  7. converts Arabic-Indic and extended Arabic-Indic digits to ASCII
  8. removes punctuation (optional)
  9. collapses whitespace
 10. removes stopwords (optional), keeping negation words by default

Library use:

    from arabic_text_clean import clean
    clean("كَتَبَ الطَّالِبُ الدَّرْسَ")          # -> "كتب الطالب الدرس"
    clean("لا أحب هذا الكتاب", remove_stopwords=True)  # -> "لا احب كتاب"
"""

import argparse
import json
import re
import sys
import unicodedata

__version__ = "1.0.0"
__all__ = [
    "clean",
    "clean_tokens",
    "tokenize",
    "strip_diacritics",
    "normalise_alef",
    "normalise_digits",
    "remove_punctuation",
    "normalise_whitespace",
    "NEGATION_WORDS",
    "STOPWORDS",
    "DEMO_TEXT",
]

# --------------------------------------------------------------------------
# Character classes
# --------------------------------------------------------------------------

TATWEEL = "\u0640"

# Harakat (064B-0652), shadda/sukun/tanween, superscript alef (0670),
# hamza and madda marks (0653-0655), and the Quranic annotation marks
# (06D6-06ED) that people also want gone from training text.
_DIACRITIC_CODES = (
    list(range(0x064B, 0x0660))
    + [0x0670]
    + list(range(0x06D6, 0x06DD))
    + [0x06DF, 0x06E0, 0x06E1, 0x06E2, 0x06E3, 0x06E4,
       0x06E7, 0x06E8, 0x06EA, 0x06EB, 0x06EC, 0x06ED]
)
DIACRITICS = "".join(chr(c) for c in _DIACRITIC_CODES)
_DIACRITIC_TABLE = {c: None for c in _DIACRITIC_CODES}

# Zero-width and bidirectional control characters. These survive copy/paste
# from PDFs and web pages and quietly break tokenisers and model training.
ZERO_WIDTH = {
    0x061C,  # arabic letter mark
    0x200B,  # zero width space
    0x200C,  # zero width non-joiner
    0x200D,  # zero width joiner
    0x200E,  # left-to-right mark
    0x200F,  # right-to-left mark
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E,  # bidi embeddings/overrides
    0x2066, 0x2067, 0x2068, 0x2069,          # bidi isolates
    0xFEFF,  # byte order mark / zero width no-break space
}
_ZERO_WIDTH_TABLE = {c: None for c in ZERO_WIDTH}

# Alef variants -> bare alef. Order does not matter, it is one pass.
ALEF_MAP = {
    0x0622: "\u0627",  # alef with madda above
    0x0623: "\u0627",  # alef with hamza above
    0x0625: "\u0627",  # alef with hamza below
    0x0671: "\u0627",  # alef wasla
}
_ALEF_TABLE = dict(ALEF_MAP)

TAA_MARBUTA = "\u0629"
HEH = "\u0647"
ALEF_MAQSURA = "\u0649"
YEH = "\u064A"

# Arabic-Indic (0660-0669) and extended Arabic-Indic / Persian (06F0-06F9).
_DIGIT_TABLE = {}
for _i in range(10):
    _DIGIT_TABLE[0x0660 + _i] = str(_i)
    _DIGIT_TABLE[0x06F0 + _i] = str(_i)

# Negation words. Removing these flips the meaning of a sentence in sentiment
# and stance work ("I do not like it" becomes "I like it"), so they are kept
# by default even when stopwords are removed.
NEGATION_WORDS = ("لا", "لم", "لن", "ما", "غير")

# Hand-curated Modern Standard Arabic function words. Single-letter clitics
# (و ف ب ل ك) are deliberately absent: in Arabic they are prefixes attached to
# the word, so a word-level stopword list that contains them only removes real
# content words. Replace or extend this with --stopwords-file.
_STOPWORD_TEXT = """
أنا أنت أنتِ أنتما أنتم أنتن إنت إنتي هو هي هما هم هن نحن إياه إياها إياك إياكم إياي
هذا هذه هذان هاتان ذلك تلك ذاك أولئك هؤلاء هنا هناك هنالك
الذي التي الذين اللذان اللتان اللاتي اللواتي اللائي
في من إلى على عن مع حتى منذ خلال بين تحت فوق أمام خلف وراء حول دون ضد نحو
عند لدى بعد قبل سوى غير مثل ضمن إثر حسب وفق رغم بدل عوض تجاه إزاء
أو أم ثم بل لكن لكنه إن أن إنما كأن ليت لعل إذا إذ لو لولا كلما حيث كما
بينما عندما حين حينما أما إما أي أيا
كان كانت كانوا يكون تكون كن كنت كنا صار أصبح أمسى ظل بات ليس ليست ليسوا
لا لم لن ما قط أبدا
كل جميع بعض معظم عدة بضع سائر
هل ماذا لماذا كيف متى أين
أيضا كذلك هكذا جدا فقط ربما إذن حسنا نعم الآن سوف قد لقد وقد فإن
كي لكي بحيث طالما حيثما بعدما أيها أيتها
"""

STOPWORDS = tuple(sorted(set(_STOPWORD_TEXT.split())))

# A deliberately messy sample for the --json demo: diacritics, tatweel,
# a right-to-left mark, a zero-width space, Arabic-Indic digits, extra spaces.
DEMO_TEXT = (
    "\u200f  وَقَــالَ الْمُعَلِّمُ: «إِنَّ الطُّلَّابَ نَـجَحُوا "
    "فِي الامْتِحَانِ ٢٠٢٦». \u200b "
)

_WHITESPACE_RE = re.compile(r"\s+")
_SPACES_RE = re.compile(r"[^\S\n]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_ASTRAL_RE = re.compile(r"[\U00010000-\U0010FFFF]")

# Punctuation tables are built once, on first use, over the Basic
# Multilingual Plane (every Arabic and ASCII punctuation mark lives there).
# Text containing astral characters takes the slower per-character path.
_PUNCTUATION_TABLES = {}


def _punctuation_table(replacement):
    if replacement not in _PUNCTUATION_TABLES:
        table = {}
        for code in range(0x10000):
            if unicodedata.category(chr(code)).startswith("P"):
                table[code] = replacement or None
        _PUNCTUATION_TABLES[replacement] = table
    return _PUNCTUATION_TABLES[replacement]


# --------------------------------------------------------------------------
# Low level helpers
# --------------------------------------------------------------------------

def strip_diacritics(text):
    """Remove tashkeel, tanween, shadda, sukun and Quranic marks."""
    return text.translate(_DIACRITIC_TABLE)


def remove_tatweel(text):
    """Remove the kashida/tatweel elongation character (U+0640)."""
    return text.replace(TATWEEL, "")


def remove_control_chars(text):
    """Remove zero-width characters and bidi control characters."""
    return text.translate(_ZERO_WIDTH_TABLE)


def normalise_alef(text):
    """Map alef with madda/hamza/wasla (آ أ إ ٱ) to bare alef (ا)."""
    return text.translate(_ALEF_TABLE)


def normalise_taa_marbuta(text):
    """Map taa marbuta (ة) to heh (ه)."""
    return text.replace(TAA_MARBUTA, HEH)


def normalise_alef_maqsura(text):
    """Map alef maqsura (ى) to yeh (ي)."""
    return text.replace(ALEF_MAQSURA, YEH)


def normalise_digits(text):
    """Convert Arabic-Indic and extended Arabic-Indic digits to ASCII 0-9."""
    return text.translate(_DIGIT_TABLE)


def remove_punctuation(text, replace_with=" "):
    """Remove Unicode punctuation (Arabic ، ؛ ؟ and ASCII .,:;!? etc.).

    Uses the Unicode general category so Arabic punctuation is covered
    without a hand-written list. Digits, letters and symbols are untouched.

    Each punctuation character becomes `replace_with`, a space by default:
    deleting punctuation outright glues words together ("قال:«لا»" would
    become "قاللا"), so the default keeps a boundary and the following
    whitespace pass collapses the extra spaces. Pass replace_with="" if you
    really want the characters deleted with no boundary.
    """
    if _ASTRAL_RE.search(text):
        return "".join(
            replace_with if unicodedata.category(ch).startswith("P") else ch
            for ch in text
        )
    return text.translate(_punctuation_table(replace_with))


# Internal alias so clean() can take a parameter with the public name without
# shadowing the function above.
_strip_punctuation = remove_punctuation


def normalise_whitespace(text, keep_newlines=False):
    """Collapse runs of whitespace to a single space and strip the ends.

    With keep_newlines=True line breaks survive (spaces around them are
    trimmed, runs of blank lines collapse to one) instead of becoming spaces.
    """
    if keep_newlines:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = _SPACES_RE.sub(" ", text)
        text = "\n".join(line.strip() for line in text.split("\n"))
        text = _BLANK_LINES_RE.sub("\n\n", text)
        return text.strip()
    return _WHITESPACE_RE.sub(" ", text).strip()


def tokenize(text):
    """Split normalised text on whitespace."""
    return text.split()


def _word_key(token):
    """Comparison key for a token: no punctuation, no diacritics.

    The text has already been normalised by the time this runs, so only the
    punctuation still attached to the token has to go. Diacritics go too, so
    that stopword matching still works with keep_diacritics=True.
    """
    return token.translate(_punctuation_table("")).translate(_DIACRITIC_TABLE)


def _normalise_word(word, keep_taa_marbuta=True, keep_alef_maqsura=True):
    """Character-level normalisation used for stopword matching."""
    word = unicodedata.normalize("NFC", word)
    word = strip_diacritics(word)
    word = remove_tatweel(word)
    word = remove_control_chars(word)
    word = normalise_alef(word)
    if not keep_taa_marbuta:
        word = normalise_taa_marbuta(word)
    if not keep_alef_maqsura:
        word = normalise_alef_maqsura(word)
    return normalise_digits(word)


def _build_stopword_set(stopwords, keep_taa_marbuta, keep_alef_maqsura,
                        keep_negation):
    words = set()
    for word in stopwords:
        key = _normalise_word(word, keep_taa_marbuta, keep_alef_maqsura)
        if key:
            words.add(key)
    if keep_negation:
        for word in NEGATION_WORDS:
            words.discard(_normalise_word(word, keep_taa_marbuta, keep_alef_maqsura))
    return words


def load_stopwords(path):
    """Read a stopword list: one word per line, # starts a comment."""
    words = []
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.split("#", 1)[0].strip()
            if line:
                words.extend(line.split())
    if not words:
        raise ValueError("no stopwords found in %s" % path)
    return tuple(words)


# --------------------------------------------------------------------------
# Main entry points
# --------------------------------------------------------------------------

def clean(text, keep_diacritics=False, keep_taa_marbuta=False,
          keep_alef_maqsura=False, remove_punctuation=False,
          remove_stopwords=False, keep_negation=True, keep_newlines=False,
          stopwords=None):
    """Return cleaned Arabic text.

    Args:
        text: input string.
        keep_diacritics: keep tashkeel instead of stripping it.
        keep_taa_marbuta: keep ة (default maps it to ه).
        keep_alef_maqsura: keep ى (default maps it to ي).
        remove_punctuation: drop Unicode punctuation.
        remove_stopwords: drop stopwords from the bundled list or `stopwords`.
        keep_negation: with remove_stopwords, keep لا لم لن ما غير.
        keep_newlines: preserve line breaks instead of collapsing them.
        stopwords: iterable of extra/alternative stopwords.
    """
    if text is None:
        return ""

    text = unicodedata.normalize("NFC", text)

    if not keep_diacritics:
        text = strip_diacritics(text)
    text = remove_tatweel(text)
    text = remove_control_chars(text)
    text = normalise_alef(text)
    if not keep_taa_marbuta:
        text = normalise_taa_marbuta(text)
    if not keep_alef_maqsura:
        text = normalise_alef_maqsura(text)
    text = normalise_digits(text)
    if remove_punctuation:
        text = _strip_punctuation(text)
    text = normalise_whitespace(text, keep_newlines=keep_newlines)

    if remove_stopwords:
        stopset = _build_stopword_set(
            STOPWORDS if stopwords is None else stopwords,
            keep_taa_marbuta, keep_alef_maqsura, keep_negation,
        )
        if keep_newlines:
            kept_lines = []
            for line in text.split("\n"):
                kept_lines.append(
                    " ".join(t for t in line.split() if _word_key(t) not in stopset)
                )
            text = normalise_whitespace("\n".join(kept_lines), keep_newlines=True)
        else:
            text = " ".join(
                t for t in text.split() if _word_key(t) not in stopset
            )
    return text


def clean_tokens(text, **kwargs):
    """Clean the text and return it as a list of tokens."""
    return clean(text, **kwargs).split()


def text_stats(text):
    """Character, word and Arabic-letter counts for a string."""
    arabic = sum(1 for ch in text if "\u0621" <= ch <= "\u064A")
    return {
        "chars": len(text),
        "words": len(text.split()),
        "arabic_letters": arabic,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="arabic_text_clean.py",
        description="Clean and normalise Arabic text before NLP training.",
        epilog="Examples:\n"
               "  python arabic_text_clean.py input.txt -o clean.txt\n"
               "  python arabic_text_clean.py --json\n"
               "  python arabic_text_clean.py input.txt --remove-stopwords "
               "--remove-punctuation -o clean.txt\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", nargs="?",
        help="UTF-8 text file to clean. Omit to use --text, stdin, or the "
             "built-in demo sample with --json.",
    )
    parser.add_argument("-o", "--output", help="Write cleaned text here (UTF-8).")
    parser.add_argument("--text", help="Clean this string instead of a file.")
    parser.add_argument(
        "--json", action="store_true",
        help="Print JSON (input, output, options, stats) instead of text. "
             "With no input, runs the built-in demo sample.",
    )
    parser.add_argument("--keep-diacritics", action="store_true",
                        help="Keep tashkeel instead of removing it.")
    parser.add_argument("--keep-taa-marbuta", action="store_true",
                        help="Keep ة instead of mapping it to ه.")
    parser.add_argument("--keep-alef-maqsura", action="store_true",
                        help="Keep ى instead of mapping it to ي.")
    parser.add_argument("--remove-punctuation", action="store_true",
                        help="Remove punctuation, including Arabic ، ؛ ؟")
    parser.add_argument("--remove-stopwords", action="store_true",
                        help="Remove stopwords (negation words are kept).")
    parser.add_argument("--drop-negation", action="store_true",
                        help="Also remove negation words لا لم لن ما غير.")
    parser.add_argument("--keep-newlines", action="store_true",
                        help="Keep line breaks instead of collapsing them.")
    parser.add_argument("--stopwords-file",
                        help="Use this stopword list (one word per line) "
                             "instead of the bundled one.")
    parser.add_argument("--version", action="version",
                        version="arabic_text_clean " + __version__)
    return parser


def _read_input(args):
    if args.text is not None:
        return args.text, "text argument"
    if args.input:
        try:
            with open(args.input, encoding="utf-8-sig") as handle:
                return handle.read(), args.input
        except FileNotFoundError:
            sys.stderr.write("error: no such file: %s\n" % args.input)
            raise SystemExit(2)
        except UnicodeDecodeError as exc:
            sys.stderr.write("error: %s is not valid UTF-8 (%s)\n"
                             % (args.input, exc))
            raise SystemExit(2)
    if not sys.stdin.isatty():
        data = sys.stdin.read()
        if data:
            return data, "stdin"
    if args.json:
        return DEMO_TEXT, "built-in demo sample"
    sys.stderr.write(
        "error: no input. Pass a file, --text \"...\", or pipe text on stdin.\n"
        "       Try: python arabic_text_clean.py --json\n"
    )
    raise SystemExit(2)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    raw, source = _read_input(args)

    stopwords = None
    if args.stopwords_file:
        try:
            stopwords = load_stopwords(args.stopwords_file)
        except (OSError, ValueError) as exc:
            sys.stderr.write("error: cannot use stopword file: %s\n" % exc)
            raise SystemExit(2)

    options = dict(
        keep_diacritics=args.keep_diacritics,
        keep_taa_marbuta=args.keep_taa_marbuta,
        keep_alef_maqsura=args.keep_alef_maqsura,
        remove_punctuation=args.remove_punctuation,
        remove_stopwords=args.remove_stopwords,
        keep_negation=not args.drop_negation,
        keep_newlines=args.keep_newlines,
        stopwords=stopwords,
    )
    result = clean(raw, **options)

    if args.json:
        payload = {
            "source": source,
            "input": raw,
            "output": result,
            "options": {
                "keep_diacritics": args.keep_diacritics,
                "keep_taa_marbuta": args.keep_taa_marbuta,
                "keep_alef_maqsura": args.keep_alef_maqsura,
                "remove_punctuation": args.remove_punctuation,
                "remove_stopwords": args.remove_stopwords,
                "keep_negation": not args.drop_negation,
                "keep_newlines": args.keep_newlines,
            },
            "stats": {"before": text_stats(raw), "after": text_stats(result)},
        }
        json.dump(payload, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(result)
            if not result.endswith("\n"):
                handle.write("\n")
    else:
        sys.stdout.write(result + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
