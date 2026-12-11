"""Opt-in Markdown export. Only fixed labels, validated grades and counts leave memory."""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_report(path, state):
    tips = {
        "연관성": "질문이 요구한 내용을 첫 문장에서 직접 답해 보세요.",
        "구체성": "한 가지 사례에서 본인이 한 행동과 그 결과를 설명해 보세요.",
    }
    answered = state["answered"]
    status = "중단" if state.get("stopped") else "완료"
    lines = ["# 면접 연습 결과", "", f"- 상태: {status}", f"- 답변 수: {answered}개",
             "", "## 답변별 평가", ""]
    evaluations = state.get("evaluation", [])
    practice = set()
    for index in range(answered):
        grades = evaluations[index].get("evaluation", {}) if index < len(evaluations) else {}
        items = []
        for field in tips:
            grade = grades.get(field)
            if grade in ("상", "중", "하"):
                items.append(f"{field} {grade}")
                if grade in ("중", "하"):
                    practice.add(field)
        detail = ", ".join(items) or "평가 없음"
        lines.append(f"- 답변 {index + 1}: {detail}")
    if not answered:
        lines.append("평가할 답변이 없습니다.")
    lines.extend(["", "## 다음 연습", ""])
    for field, tip in tips.items():
        if field in practice:
            lines.append(f"- {field}: {tip}")
    if not practice:
        lines.append("- 일반 연습: 새 질문을 골라 한 가지 사례로 답해 보세요.")

    # Publish only a complete file. link fails if the destination already exists,
    # including when the existing entry is a dangling symbolic link.
    path = Path(path)
    output = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8")
    temporary = Path(output.name)
    try:
        with output:
            output.write("\n".join(lines) + "\n")
        os.link(temporary, path)
    finally:
        temporary.unlink()
