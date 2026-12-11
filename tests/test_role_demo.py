from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[1] / "main.py"


class RolePracticeTests(unittest.TestCase):
    def cli(self, directory, *args, answers=""):
        env = dict(os.environ, OPENAI_API_KEY="", LANGCHAIN_TRACING_V2="false")
        return subprocess.run([sys.executable, str(CLI), *args], cwd=directory, env=env,
                              input=answers, capture_output=True, text=True, timeout=30)

    def test_qa_skip_blank_and_report_privacy(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.cli(directory, "--demo", "--role", "qa", "--report", "trial.md",
                              answers="  \n/skip\nprivate@example.invalid\n/skip\n")
            self.assertEqual(result.returncode, 0, result.stderr)
            for text in ("빈 답변", "응답 순서", "P0", "연습 완료 · 답변 1개"):
                self.assertIn(text, result.stdout)
            report = (Path(directory) / "trial.md").read_text(encoding="utf-8")
            self.assertIn("답변 1: 평가 없음", report)
            self.assertNotIn("private@example.invalid", report)

    def test_backend_quit_and_eof(self):
        with tempfile.TemporaryDirectory() as directory:
            for end in ("/quit\n", ""):
                result = self.cli(directory, "--demo", "--role", "backend", answers="예시\n" + end)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("페이지네이션", result.stdout)
                self.assertIn("연습 중단 · 답변 1개", result.stdout)
                self.assertNotIn("[3/3]", result.stdout)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_invalid_role_or_missing_demo(self):
        with tempfile.TemporaryDirectory() as directory:
            for args in (("--demo", "--role", "other"), ("--role", "qa")):
                result = self.cli(directory, *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--role", result.stderr)
