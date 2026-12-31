# arabic-text-clean

Clean and normalise Arabic text before you train on it.

One Python file, no dependencies, and a CLI:

```bash
python arabic_text_clean.py lecture.txt -o lecture.clean.txt
```

Every Arabic NLP project starts with the same boring step: the raw text has
tashkeel on some words and not others, tatweel stretched through words copied
from a PDF, invisible bidi characters from a web page, Arabic-Indic digits in
one document and ASCII digits in the next, and five different spellings of the
same alef. Tokenisers and models treat those as different words. This removes
that noise in a fixed, testable order.

## Why this and not a copy-pasted snippet

Most snippets on Stack Overflow are one regex for diacritics. They miss
tatweel, the zero-width and bidi controls, the digit forms, and the alef
variants. Two details here that the snippets get wrong:

**Negation words are kept by default.** A stopword list that quietly deletes
لا، لم، لن، ما، غير turns "I do not like this book" into "I like this book".
For sentiment, stance or any task where polarity matters, that is a silent
label flip. So `--remove-stopwords` keeps negation words unless you ask for
`--drop-negation`.

**Stopwords are matched after normalisation, not before.** Once ة becomes ه and
أ becomes ا, a stopword list written with the original spellings stops
matching. The bundled list is normalised with the same rules as your text, so
`فِي` matches `في`, and it still matches when you keep the diacritics.

## Install

Nothing to install. Python 3.8 or newer, standard library only.

```bash
git clone https://github.com/Tasneem-10/arabic-text-clean.git
cd arabic-text-clean
python arabic_text_clean.py --json      # demo on a built-in sample
```

## Usage

Clean a file:

```bash
python arabic_text_clean.py input.txt -o clean.txt
```

The full preprocessing pipeline, the one you would actually use for training:

```bash
python arabic_text_clean.py input.txt --remove-punctuation --remove-stopwords -o clean.txt
```

Quick demo as JSON, no input file needed:

```bash
python arabic_text_clean.py --json
```

```json
{
  "source": "built-in demo sample",
  "input": "‏  وَقَــالَ الْمُعَلِّمُ: «إِنَّ الطُّلَّابَ نَـجَحُوا فِي الامْتِحَانِ ٢٠٢٦». ​ ",
  "output": "وقال المعلم: «ان الطلاب نجحوا في الامتحان 2026».",
  "options": {
    "keep_diacritics": false,
    "keep_taa_marbuta": false,
    "keep_alef_maqsura": false,
    "remove_punctuation": false,
    "remove_stopwords": false,
    "keep_negation": true,
    "keep_newlines": false
  },
  "stats": {
    "before": {"chars": 82, "words": 10, "arabic_letters": 36},
    "after": {"chars": 48, "words": 8, "arabic_letters": 33}
  }
}
```

Pipe text in, or clean a string directly:

```bash
cat input.txt | python arabic_text_clean.py
python arabic_text_clean.py --text "عَلَى الْمَكْتَبِ"
```

### Options

| Option | Effect |
| --- | --- |
| `-o, --output FILE` | Write the result to a file instead of stdout |
| `--json` | Print JSON: input, output, options used, before/after stats |
| `--text STRING` | Clean this string instead of a file |
| `--keep-diacritics` | Keep tashkeel (removed by default) |
| `--keep-taa-marbuta` | Keep ة (default maps it to ه) |
| `--keep-alef-maqsura` | Keep ى (default maps it to ي) |
| `--remove-punctuation` | Remove punctuation, Arabic and ASCII |
| `--remove-stopwords` | Remove stopwords, keeping negation words |
| `--drop-negation` | Also remove لا لم لن ما غير |
| `--keep-newlines` | Keep line breaks instead of joining lines |
| `--stopwords-file FILE` | Use your own list, one word per line |

### From Python

```python
from arabic_text_clean import clean, clean_tokens

clean("كَتَبَ الطَّالِبُ الدَّرْسَ")                 # 'كتب الطالب الدرس'
clean("على المستشفى")                              # 'علي المستشفي'
clean("على المستشفى", keep_alef_maqsura=True)      # 'على المستشفى'
clean("لا أحب هذا الكتاب", remove_stopwords=True)  # 'لا احب كتاب'
clean_tokens("كَتَبَ الطَّالِبُ الدَّرْسَ")          # ['كتب', 'الطالب', 'الدرس']
```

`clean_tokens()` is the one you want before feeding a tokeniser, because
stopword removal is a token-level operation.

## What it does, in order

1. **Unicode NFC.** A decomposed hamza (ا + U+0654) becomes أ, so the alef rule
   below catches it.
2. **Tashkeel** removed: harakat, tanween, shadda, sukun, superscript alef, and
   the Quranic annotation marks (U+06D6-U+06ED).
3. **Tatweel** (kashida, U+0640) removed.
4. **Zero-width and bidi controls** removed: ZWSP, ZWNJ, ZWJ, LRM, RLM, ALM,
   the bidi embeddings and isolates, and the BOM.
5. **Alef variants** unified: أ إ آ ٱ → ا.
6. **Taa marbuta** ة → ه and **alef maqsura** ى → ي, each with a flag to keep it.
7. **Digits**: ٠-٩ and ۰-۹ → 0-9.
8. **Punctuation** (optional). Uses the Unicode punctuation category, so Arabic
   ، ؛ ؟ ٪ are covered without a hand-written list.
9. **Whitespace** collapsed, ends trimmed. Non-breaking spaces and tabs go too.
10. **Stopwords** (optional), with negation kept by default.

The bundled stopword list has 159 Modern Standard Arabic function words:
pronouns, demonstratives, relatives, prepositions, conjunctions, question
words, auxiliaries and quantifiers. Single-letter clitics (و ف ب ل ك) are
deliberately absent, because in Arabic they are prefixes attached to the word,
so listing them as words only removes real content words. Swap in your own
list with `--stopwords-file`.

## Measured

On the Arabic Wikipedia article for مصر (94 KB, 15,456 words, 544 diacritics),
Python 3.10 on Linux, best of five runs:

| Pipeline | Time | Words out |
| --- | --- | --- |
| default | 18 ms | 15,456 |
| `--remove-punctuation` | 22 ms | 15,552 |
| `--remove-punctuation --remove-stopwords` | 33 ms | 13,151 |

A 4.4 MB file through the full pipeline takes 0.9 s, about 5 MB/s.

The word count goes *up* with `--remove-punctuation` because punctuation
between two words without a space becomes a boundary: "مصر،القاهرة" is one
token before and two after. That is the intended behaviour.

## Tests

46 tests, standard library `unittest`, every assertion on a real Arabic
sentence with an exact expected string:

```bash
python -m unittest -v
```

```
Ran 46 tests in 0.150s

OK
```

They cover each normalisation step, the flags that turn steps off, stopword
matching through diacritics and attached punctuation, negation preservation,
idempotence, and the CLI (file in/out, `--json`, stdin, missing file).

## What it does not do

Being straight about the edges:

- **It does not fix spelling or grammar.** "انا ذهبة" stays "انا ذهبه". It
  normalises characters, it does not correct words.
- **It does not transliterate** Arabic to Latin script, and **does not
  segment** words into clitics (و + ال + كتاب). Those are separate problems.
- **It does not stem or lemmatise.** No root extraction, no ISRI stemmer.
- **Taa marbuta → ه is lossy and irreversible.** If you need to reconstruct the
  original spelling, use `--keep-taa-marbuta` (or keep a copy of the raw text).
- **`--remove-punctuation` splits decimals and drops percent signs.** "3.5"
  becomes "3 5" and "80%" becomes "80". If your task cares about numbers, run
  without it, or normalise numbers first.
- **The stopword list is Modern Standard Arabic and hand-curated.** It will
  remove prepositions you may want for some tasks, and it does not know
  Egyptian or Gulf dialect function words. Replace it for dialect work.
- **It does not map Persian or Urdu letter forms** (ی ک ے) to Arabic ones.
- **It does not reshape or reorder letters.** Arabic presentation forms
  (U+FB50-U+FEFF, the glyphs you get from some PDF extractors) are left alone,
  because turning them back into letters is a separate step.

## العربية

تنظيف وتوحيد النص العربي قبل تدريب أي موديل.

**المشكلة:** النص العربي الخام فيه تشكيل في كلمة وسايبه في التانية، وكشيدة
مطوّلة، وحروف اتجاه مستخبية جاية من النسخ من الويب، وأرقام عربية-هندية في
ملف وأرقام إنجليزية في ملف، وألف بتتكتب بأربع طرق. كل ده بيخلي الموديل يشوف
الكلمة الواحدة كأنها كلمات مختلفة.

**التثبيت:** مفيش حاجة تتثبت. بايثون 3.8 أو أحدث، ومكتبات بايثون القياسية بس.

```bash
python arabic_text_clean.py input.txt -o clean.txt
python arabic_text_clean.py input.txt --remove-punctuation --remove-stopwords -o clean.txt
python arabic_text_clean.py --json      # تجربة سريعة على مثال جاهز
```

**اللي بيعمله:** يشيل التشكيل والكشيدة وحروف الاتجاه المخفية، ويوحّد الألف
(أ إ آ ٱ → ا)، ويحوّل التاء المربوطة (ة) لهاء (ه) والألف المقصورة (ى) لياء (ي)،
وفيه فلاج بيسيبهم زي ما هما. وكمان بيحوّل الأرقام العربية-الهندية لأرقام
إنجليزية، وينضّف المسافات، وبيشيل علامات الترقيم لو حبيت.

**نقطة مهمة:** فلتر كلمات التوقف بيحتفظ بكلمات النفي (لا، لم، لن، ما، غير)
افتراضيًا، لأن حذفها بيقلب المعنى في مهام المشاعر. لو عايز تحذفها كمان، استخدم
`--drop-negation`.

**اللي مش بيعمله:** مش بيصحّح الإملاء أو القواعد، مش بيعمل نطق لاتيني
(transliteration)، مش بيقسّم الكلمة لبادئاتها، ومش بيعمل stemming. وقائمة كلمات
التوقف للعربية الفصحى بس، فلو شغال على عامية استبدلها بملفك عن طريق
`--stopwords-file`.

## License

MIT. See [LICENSE](LICENSE).
