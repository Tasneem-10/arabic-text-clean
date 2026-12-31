#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for arabic_text_clean.py. Run with:  python -m unittest -v

Every assertion uses a real Arabic sentence and an exact expected string, so
a regression shows up as a diff rather than a vague "looks fine".
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arabic_text_clean import (  # noqa: E402
    DEMO_TEXT,
    NEGATION_WORDS,
    STOPWORDS,
    clean,
    clean_tokens,
    normalise_digits,
    normalise_whitespace,
    remove_punctuation,
    strip_diacritics,
    text_stats,
)


class TestDiacritics(unittest.TestCase):
    def test_tashkeel_is_stripped(self):
        self.assertEqual(clean("كَتَبَ الطَّالِبُ الدَّرْسَ"), "كتب الطالب الدرس")

    def test_sukun_and_shadda(self):
        self.assertEqual(clean("مُدَرِّسٌ مُجْتَهِدٌ"), "مدرس مجتهد")

    def test_quranic_marks_are_stripped(self):
        # ۖ (06D6) and ۗ (06D7) are annotation marks, not letters.
        self.assertEqual(clean("ذَٰلِكَ ٱلْكِتَابُ ۖ لَا رَيْبَ ۗ"), "ذلك الكتاب لا ريب")

    def test_keep_diacritics(self):
        self.assertEqual(
            clean("كَتَبَ الطَّالِبُ", keep_diacritics=True), "كَتَبَ الطَّالِبُ"
        )


class TestShapingCharacters(unittest.TestCase):
    def test_tatweel_removed(self):
        self.assertEqual(clean("جميـــل جداً"), "جميل جدا")

    def test_zero_width_and_bidi_removed(self):
        messy = "\u200fمر\u200bحبا \u200eبك\u200cم في \u202bالجامعة\u202c"
        # (the taa marbuta in الجامعة is normalised too, as it is by default)
        self.assertEqual(clean(messy), "مرحبا بكم في الجامعه")

    def test_byte_order_mark_removed(self):
        self.assertEqual(clean("\ufeffالسلام عليكم"), "السلام عليكم")


class TestLetterNormalisation(unittest.TestCase):
    def test_alef_variants_become_bare_alef(self):
        self.assertEqual(
            clean("أَحْمَد وَإِبْرَاهِيم آمَنَا بِٱللَّهِ"), "احمد وابراهيم امنا بالله"
        )

    def test_decomposed_hamza_alef_is_handled(self):
        # alef + combining hamza above (U+0654) is the same letter as أ.
        self.assertEqual(clean("ا\u0654حمد"), "احمد")

    def test_taa_marbuta_mapped_to_heh_by_default(self):
        self.assertEqual(clean("الطالبة في المدرسة"), "الطالبه في المدرسه")

    def test_taa_marbuta_can_be_kept(self):
        self.assertEqual(
            clean("الطالبة في المدرسة", keep_taa_marbuta=True),
            "الطالبة في المدرسة",
        )

    def test_alef_maqsura_mapped_to_yeh_by_default(self):
        self.assertEqual(clean("على المستشفى"), "علي المستشفي")

    def test_alef_maqsura_can_be_kept(self):
        self.assertEqual(
            clean("على المستشفى", keep_alef_maqsura=True), "على المستشفى"
        )

    def test_latin_and_code_are_untouched(self):
        self.assertEqual(clean("استخدم Python 3 مع NumPy"), "استخدم Python 3 مع NumPy")


class TestDigits(unittest.TestCase):
    def test_arabic_indic_digits(self):
        self.assertEqual(normalise_digits("٢٠٢٦"), "2026")

    def test_extended_arabic_indic_digits(self):
        self.assertEqual(normalise_digits("۱۹۹۹"), "1999")

    def test_digits_inside_sentence(self):
        self.assertEqual(
            clean("عدد سكان مصر ١٠٩ مليون سنة ٢٠٢٦"), "عدد سكان مصر 109 مليون سنه 2026"
        )


class TestWhitespace(unittest.TestCase):
    def test_runs_of_spaces_and_tabs_collapse(self):
        self.assertEqual(clean("  كلمة \t أخرى  "), "كلمه اخري")

    def test_newlines_collapse_by_default(self):
        self.assertEqual(clean("سطر أول\n\nسطر ثان"), "سطر اول سطر ثان")

    def test_keep_newlines(self):
        self.assertEqual(
            clean("  سطر أول  \n\n\nسطر ثان ", keep_newlines=True),
            "سطر اول\n\nسطر ثان",
        )

    def test_windows_line_endings(self):
        self.assertEqual(clean("أول\r\nثان", keep_newlines=True), "اول\nثان")


class TestPunctuation(unittest.TestCase):
    def test_arabic_and_ascii_punctuation_removed(self):
        self.assertEqual(
            clean("قال: «لا»، ثم خرج!", remove_punctuation=True), "قال لا ثم خرج"
        )

    def test_question_mark_and_percent(self):
        # ٪ and % are punctuation too, so "80%" becomes "80". Removing
        # punctuation leaves the spaces that normalise_whitespace collapses,
        # which is exactly what clean() does.
        cleaned = normalise_whitespace(remove_punctuation("هل نجح؟ ٨٠٪ فقط."))
        self.assertEqual(cleaned, "هل نجح ٨٠ فقط")

    def test_punctuation_does_not_glue_words_together(self):
        # Deleting ":" and the guillemets would give "قاللا".
        self.assertEqual(
            clean("قال:«لا»", remove_punctuation=True), "قال لا"
        )

    def test_punctuation_can_be_deleted_outright(self):
        self.assertEqual(remove_punctuation("كتاب.", replace_with=""), "كتاب")

    def test_punctuation_kept_by_default(self):
        self.assertEqual(clean("قال: لا."), "قال: لا.")


class TestStopwords(unittest.TestCase):
    def test_basic_removal(self):
        self.assertEqual(
            clean("هذا كتاب في المدرسة", remove_stopwords=True), "كتاب المدرسه"
        )

    def test_diacritised_stopword_matches(self):
        self.assertEqual(
            clean("الْكِتَابُ فِي الْحَقِيبَةِ", remove_stopwords=True),
            "الكتاب الحقيبه",
        )

    def test_stopword_with_attached_punctuation(self):
        # The comma stays attached to the word but must not stop the match.
        self.assertEqual(
            clean("الكتاب، في المدرسة", remove_stopwords=True), "الكتاب، المدرسه"
        )

    def test_stopwords_match_with_diacritics_kept(self):
        self.assertEqual(
            clean("هَذَا كِتَابٌ فِي الْمَدْرَسَةِ", remove_stopwords=True,
                  keep_diacritics=True),
            "كِتَابٌ الْمَدْرَسَهِ",
        )

    def test_negation_is_kept_by_default(self):
        self.assertEqual(
            clean("أنا لا أحب هذا الكتاب", remove_stopwords=True), "لا احب الكتاب"
        )

    def test_all_negation_words_survive(self):
        sentence = "لا لم لن ما غير"
        self.assertEqual(clean(sentence, remove_stopwords=True), sentence)

    def test_negation_can_be_dropped(self):
        self.assertEqual(
            clean("أنا لا أحب هذا الكتاب", remove_stopwords=True,
                  keep_negation=False),
            "احب الكتاب",
        )

    def test_custom_stopwords(self):
        self.assertEqual(
            clean("مصر بلد جميل", remove_stopwords=True, stopwords=("مصر",)),
            "بلد جميل",
        )

    def test_stopword_list_is_clean(self):
        self.assertEqual(len(STOPWORDS), len(set(STOPWORDS)))
        self.assertNotIn("و", STOPWORDS)  # single-letter clitics are prefixes
        self.assertNotIn("ب", STOPWORDS)
        for word in NEGATION_WORDS:
            self.assertIn(word, STOPWORDS)


class TestFullPipeline(unittest.TestCase):
    def test_demo_sample(self):
        self.assertEqual(
            clean(DEMO_TEXT),
            "وقال المعلم: «ان الطلاب نجحوا في الامتحان 2026».",
        )

    def test_training_pipeline(self):
        raw = (
            "\u200f  إِنَّ   النَّمَاذِجَ اللُّغَوِيَّةَ لَمْ تَتَدَرَّبْ "
            "عَلَى نَصٍّ عَرَبِيٍّ نَظِيفٍ بَعْدُ. "
        )
        # إن and على and بعد are stopwords, so they go as well.
        expected = "النماذج اللغويه لم تتدرب نص عربي نظيف"
        self.assertEqual(
            clean(
                raw,
                remove_punctuation=True,
                remove_stopwords=True,
            ),
            expected,
        )

    def test_idempotent(self):
        once = clean(DEMO_TEXT, remove_stopwords=True, remove_punctuation=True)
        self.assertEqual(
            clean(once, remove_stopwords=True, remove_punctuation=True), once
        )

    def test_empty_and_whitespace_only(self):
        self.assertEqual(clean(""), "")
        self.assertEqual(clean("   \n\t "), "")

    def test_clean_tokens(self):
        self.assertEqual(
            clean_tokens("كَتَبَ الطَّالِبُ الدَّرْسَ"), ["كتب", "الطالب", "الدرس"]
        )

    def test_stats(self):
        stats = text_stats("كتاب جديد 2026")
        self.assertEqual(stats["words"], 3)
        self.assertEqual(stats["arabic_letters"], 8)


class TestCli(unittest.TestCase):
    def run_cli(self, *args, stdin=None):
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "arabic_text_clean.py")
        return subprocess.run(
            [sys.executable, script, *args],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    def test_file_in_file_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.txt")
            dst = os.path.join(tmp, "out.txt")
            with open(src, "w", encoding="utf-8") as handle:
                handle.write("كَتَبَ الطَّالِبُ الدَّرْسَ\n")
            result = self.run_cli(src, "-o", dst)
            self.assertEqual(result.returncode, 0, result.stderr)
            with open(dst, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "كتب الطالب الدرس\n")

    def test_json_demo_mode(self):
        result = self.run_cli("--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["output"],
                         "وقال المعلم: «ان الطلاب نجحوا في الامتحان 2026».")
        # the raw sample splits into 10 tokens, two of them invisible chars
        self.assertEqual(payload["stats"]["before"]["words"], 10)
        self.assertIn("options", payload)

    def test_json_with_text_flag(self):
        result = self.run_cli("--json", "--text", "مَدْرَسَة", "--remove-stopwords")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["output"], "مدرسه")

    def test_missing_file_exits_2(self):
        result = self.run_cli("no_such_file.txt")
        self.assertEqual(result.returncode, 2)
        self.assertIn("no such file", result.stderr)

    def test_stdin(self):
        result = self.run_cli(stdin="عَلَى السَّطْحِ\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "علي السطح")


if __name__ == "__main__":
    unittest.main(verbosity=2)
