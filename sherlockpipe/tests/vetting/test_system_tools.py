import logging
import unittest
from unittest import mock

from sherlockpipe.vetting import system_tools


class TestPopplerCheck(unittest.TestCase):
    def test_nothing_is_reported_when_both_commands_exist(self):
        with mock.patch("shutil.which", side_effect=lambda tool: "/usr/bin/" + tool):
            self.assertEqual([], system_tools.missing_poppler_tools())
            with self.assertNoLogs(level=logging.WARNING):
                self.assertEqual([], system_tools.warn_if_poppler_missing())

    def test_the_missing_commands_are_named_in_a_warning_with_the_fix(self):
        with mock.patch("shutil.which", side_effect=lambda tool: None if tool == "pdftoppm" else "/usr/bin/" + tool):
            with self.assertLogs(level=logging.WARNING) as logs:
                self.assertEqual(["pdftoppm"], system_tools.warn_if_poppler_missing())
        message = "\n".join(logs.output)
        self.assertIn("pdftoppm", message)
        self.assertNotIn("pdfinfo and", message)
        self.assertIn("poppler-utils", message)

    def test_both_commands_are_reported_when_poppler_is_not_installed(self):
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(["pdfinfo", "pdftoppm"], system_tools.missing_poppler_tools())


if __name__ == "__main__":
    unittest.main()
