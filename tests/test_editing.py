from dataclasses import asdict
import unittest

from subocr.core import Cue
from subocr.editing import parse_time, cue_errors, consecutive_rows, merge_cues, merge_duplicate_groups, missing_cues
from subocr.review import duplicate_groups


class EditingTests(unittest.TestCase):
    def test_time_formats_and_invalid_values(self):
        self.assertAlmostEqual(parse_time('01:02:03,004'), 3723.004)
        self.assertAlmostEqual(parse_time('1,25'), 1.25)
        self.assertAlmostEqual(parse_time('00:00:01.2'), 1.2)
        for value in ('nan', 'inf', '-1', '00:60:01,000', '00:00:60,000', 'abc'):
            with self.assertRaises(ValueError):
                parse_time(value)

    def test_merge_keeps_exact_chosen_content_and_all_selected_time(self):
        cues = [Cue(.2, 1., 'first', .9), Cue(1.4, 2.6, '你好\nWorld', .82, True), Cue(3., 4., 'last')]
        before = [asdict(cue) for cue in cues]
        result = merge_cues(cues, [0, 1], 1)
        self.assertEqual(len(result), 2)
        self.assertEqual((result[0].start, result[0].end, result[0].text), (.2, 2.6, '你好\nWorld'))
        self.assertEqual(result[0].confidence, .82)
        self.assertTrue(result[0].edited and result[0].review)
        self.assertEqual([asdict(cue) for cue in cues], before)

    def test_merge_duplicates_uses_original_neighbors_and_unrounded_scores(self):
        cues = [Cue(0, 1, '开场'), Cue(1, 2, '我来了', .981, review=True),
                Cue(2.1, 3, '你\n来了！', .984), Cue(3, 4, '你走了', .93),
                Cue(4.101, 5, '你走了', .99), Cue(6, 7, '回家', .95),
                Cue(7, 8, '回去', .95), Cue(8, 9, '最后一行')]
        before = [asdict(cue) for cue in cues]
        result = merge_duplicate_groups(cues, duplicate_groups(cues))
        self.assertEqual(result, [cues[0], Cue(1, 4, '你\n来了！', .984, review=True, edited=True),
                                  cues[4], Cue(6, 8, '回家', .95, edited=True), cues[7]])
        self.assertEqual([asdict(cue) for cue in cues], before)

    def test_only_adjacent_rows_and_a_selected_source_can_merge(self):
        cues = [Cue(0, 1, 'a'), Cue(1, 2, 'b'), Cue(2, 3, 'c')]
        self.assertTrue(consecutive_rows([2, 1]))
        self.assertFalse(consecutive_rows([0, 2]))
        self.assertFalse(consecutive_rows([1]))
        for rows, source in (([0, 2], 0), ([0, 1], 2), ([0], 0)):
            with self.assertRaises(ValueError):
                merge_cues(cues, rows, source)

    def test_empty_source_is_rejected_but_another_source_can_be_chosen(self):
        cues = [Cue(0, 1, ''), Cue(1, 2, 'keep')]
        with self.assertRaises(ValueError):
            merge_cues(cues, [0, 1], 0)
        self.assertEqual(merge_cues(cues, [0, 1], 1)[0].text, 'keep')

    def test_validation_finds_overlap_empty_and_bad_duration(self):
        errors = cue_errors([Cue(0, 2, 'a'), Cue(1.5, 3, 'b'), Cue(4, 3.5, ''), Cue(5, 6, 'ok')])
        self.assertEqual(set(errors), {0, 1, 2})
        self.assertEqual(cue_errors([Cue(0, 1, 'a'), Cue(1, 2, 'b')]), {})

    def test_range_scan_fills_uncovered_time_without_modifying_or_duplicating_cues(self):
        existing = [Cue(.3, .55, 'Edited', edited=True), Cue(1., 1.5, 'Kept subtitle')]
        scanned = [Cue(.25, .9, 'Recovered'), Cue(.99, 1.6, 'Kept\nsubtitle')]
        added = missing_cues(existing, scanned, .08)
        self.assertEqual([(cue.start, cue.end, cue.text) for cue in added], [(.55, .9, 'Recovered')])
        combined = sorted([*existing, *added], key=lambda cue: cue.start)
        self.assertEqual(cue_errors(combined), {})
        self.assertIs(combined[0], existing[0])
        self.assertEqual(missing_cues(combined, scanned, .08), [])


if __name__ == '__main__':
    unittest.main()
