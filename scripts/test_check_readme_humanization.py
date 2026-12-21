"""Unit tests for stateful HTML comment stripping in check_readme_humanization.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from check_readme_humanization import _strip_html_comments, scan_file  # noqa: E402


class ReadmeHumanizationCommentTests(unittest.TestCase):
    def _scan_markdown(self, content: str, suffix: str = ".md") -> list[str]:
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / f"sample{suffix}"
            target.write_text(content, encoding="utf-8")
            return scan_file(target)

    def test_ignores_double_hyphen_inside_single_line_and_multiline_html_comments(self) -> None:
        doc = (
            "Intro paragraph without issues.\n"
            "Before <!-- inline -- comment --> after.\n"
            "<!--\n"
            "  multi-line -- comment body\n"
            "  another -- line\n"
            "-->\n"
            "Multiple <!-- first -- one --> and <!-- second -- two --> comments.\n"
            "Clean closing line.\n"
        )
        self.assertEqual(self._scan_markdown(doc), [])

    def test_flags_double_hyphen_outside_html_comments(self) -> None:
        doc = (
            "<!-- safe -- comment\n"
            "still -- inside --> prose -- outside\n"
            "Plain prose -- flagged too.\n"
        )
        issues = self._scan_markdown(doc)
        self.assertEqual(len(issues), 2)
        self.assertIn(":2: found prose double hyphen '--'", issues[0])
        self.assertIn(":3: found prose double hyphen '--'", issues[1])

    def test_handles_unclosed_comment_and_preserves_prefix_and_code_fences(self) -> None:
        doc = (
            "```bash\n"
            "cargo test -- --nocapture\n"
            "```\n"
            "Prose -- before <!-- unclosed comment\n"
            "ignored -- inside unclosed comment\n"
        )
        issues = self._scan_markdown(doc)
        self.assertEqual(len(issues), 1)
        self.assertIn(":4: found prose double hyphen '--'", issues[0])

    def test_strip_html_comments_handles_degenerate_open_tag(self) -> None:
        cleaned, in_comment = _strip_html_comments("prefix <!--> still open", False)
        self.assertEqual(cleaned, "prefix ")
        self.assertTrue(in_comment)


if __name__ == "__main__":
    unittest.main()
