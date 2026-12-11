import io
import os
from contextlib import chdir, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import main
from practice_report import save_report


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(chdir(directory.name))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fixture-key-private"}))
        self.report = Path("practice.md")

    def test_demo(self):
        self.assertEqual(main.main(["--demo", "--report", str(self.report)]), 0)
        report = self.report.read_text(encoding="utf-8")
        for expected in ("상태: 완료", "답변 수: 2개", "답변 2: 연관성 상, 구체성 중", "한 가지 사례"):
            self.assertIn(expected, report)
        self.assertNotIn("오류 로그", report)

    def test_no_report_option(self):
        self.assertEqual(main.main(["--demo"]), 0)
        self.assertEqual(list(Path(".").iterdir()), [])
        self.assertIn("최종 피드백", self.output.getvalue())

    def test_regular_interview_quit_and_privacy(self):
        resume = Path("private-resume-name.pdf")
        resume.write_text("private-resume-body")
        initial = {"current_question": "private-question", "resume_summary": "private-resume-body"}
        runner = Mock()
        runner.invoke.return_value = dict(initial, conversation=[{"answer": "private-answer"}],
            evaluation=[{"evaluation": {"연관성": "하", "구체성": "private-untrusted-grade",
                                        "평가_의견": "private-answer fixture-key-private"}}])
        run = main.run_interview
        def scripted(state):
            return run(state, graph_runner=runner, input_fn=Mock(side_effect=["", "private-answer", "/quit"]))
        with patch.object(main, "preProcessing_Interview", return_value=initial), patch.object(main, "run_interview", scripted):
            self.assertEqual(main.main([str(resume), "--report", str(self.report)]), 0)
            self.report.unlink()
            self.assertEqual(main.main([str(resume)]), 0)
            self.assertEqual(set(Path(".").iterdir()), {resume})
            self.assertEqual(main.main([str(resume), "--report", str(self.report)]), 0)
        report = self.report.read_text(encoding="utf-8")
        self.assertIn("상태: 중단", report)
        self.assertIn("답변 수: 1개", report)
        self.assertIn("연관성 하", report)
        self.assertNotIn("private", report)

    def test_interrupt_during_evaluation(self):
        runner = Mock()
        runner.invoke.side_effect = KeyboardInterrupt
        state = main.run_interview({"current_question": "질문"}, graph_runner=runner, input_fn=lambda _: "답변")
        save_report(self.report, state)
        report = self.report.read_text(encoding="utf-8")
        self.assertIn("상태: 중단", report)
        self.assertIn("답변 1: 평가 없음", report)

    def test_eof_before_answer(self):
        state = main.run_interview({"current_question": "질문"}, input_fn=Mock(side_effect=EOFError))
        save_report(self.report, state)
        self.assertIn("답변 수: 0개", self.report.read_text(encoding="utf-8"))

    def test_existing_file_is_preserved(self):
        self.report.write_bytes(b"original")
        self.assertEqual(main.main(["--demo", "--report", str(self.report)]), 1)
        self.assertEqual(self.report.read_bytes(), b"original")
        self.assertIn("이미 존재", self.output.getvalue())

    def test_live_and_dangling_symlinks_are_preserved(self):
        target = Path("target")
        self.report.symlink_to(target)
        for exists in (False, True):
            if exists:
                target.write_bytes(b"original")
            self.assertEqual(main.main(["--demo", "--report", str(self.report)]), 1)
            self.assertTrue(self.report.is_symlink())
            self.assertEqual(target.exists(), exists)
            if exists:
                self.assertEqual(target.read_bytes(), b"original")

    def test_missing_parent(self):
        self.assertEqual(main.main(["--demo", "--report", "absent/report.md"]), 1)
        self.assertIn("저장 오류", self.output.getvalue())
        self.assertFalse(Path("absent").exists())
