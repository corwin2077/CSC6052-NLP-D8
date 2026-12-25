import unittest

from d8 import contamination as C


class TestContamination(unittest.TestCase):
    def test_normalize_drops_punct_and_space(self):
        self.assertEqual(C.normalize("我， 借了 1万元。\n"), "我借了1万元")

    def test_rouge_identical_and_disjoint(self):
        self.assertEqual(C.rouge_l("abcd", "abcd"), 1.0)
        self.assertEqual(C.rouge_l("abcd", "wxyz"), 0.0)
        self.assertAlmostEqual(C.rouge_l("abxd", "abcd"), 0.75)

    def test_longest_run(self):
        self.assertEqual(C.longest_common_substring("xxabcdyy", "zabcdz"), 4)

    def test_clean_strips_think_and_repeated_prefix(self):
        prefix = "我在门店做前台，2025年9月6日入职，"
        reply = "<think>想一想</think>后半部分：" + prefix[-20:] + "实行12小时工作制"
        self.assertEqual(C.clean_continuation(reply, prefix), "实行12小时工作制")

    def test_score_truncates_to_reference_length(self):
        s = C.score("后半段原文加上很多无关的话无关的话", "后半段原文")
        self.assertEqual(s["rouge_l"], 1.0)
        self.assertEqual(s["max_run"], 5)

    def test_decide(self):
        self.assertEqual(C.decide([{"rouge_l": 0.1, "max_run": 3}, {"rouge_l": 0.55, "max_run": 3}]), "FAIL")
        self.assertEqual(C.decide([{"rouge_l": 0.1, "max_run": 31}]), "FAIL")
        self.assertEqual(C.decide([{"rouge_l": 0.35, "max_run": 10}]), "REVIEW")
        self.assertEqual(C.decide([{"rouge_l": 0.2, "max_run": 10}]), "PASS")

    def test_split_half(self):
        self.assertEqual(C.split_half("abcdef"), ("abc", "def"))


if __name__ == "__main__":
    unittest.main()
