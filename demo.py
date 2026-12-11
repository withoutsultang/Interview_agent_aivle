"""A repeatable interview using synthetic inputs and scripted model replies."""
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel

import agent_nodes
from utils import summarize_interview_report


def transition_state(answer):
    return dict(
        current_question="배포 오류를 어떻게 해결했나요?",
        current_answer=answer,
        current_strategy="문제 해결",
        question_queue=[],
        remaining_topics=["협업"],
        question_strategy={"면접 질문 전략": {"협업": {
            "예시 질문": ["팀원에게 변경 사항을 어떻게 공유했나요?"]
        }}},
        generate_count=0,
        conversation=[],
        evaluation=[],
        next_step="evaluate",
    )


def run_demo(run_interview):
    print("[데모] 가상 사례 · 고정 모델 응답 · API 호출 없음")
    answers = iter(["오류 로그를 비교해 설정 누락을 찾았습니다.",
                    "수정 내용과 재현 방법을 팀 문서에 남겼습니다."])

    def scripted_input(prompt):
        answer = next(answers)
        print(prompt + answer)
        return answer

    grade = '{"연관성":"상","구체성":"중","평가_의견":"판단 근거를 한 가지 더 설명해 보세요."}'
    model = FakeListChatModel(responses=[
        grade, "next_topic",
        "설정 누락을 찾으셨군요. 팀원에게 변경 사항을 어떻게 공유했나요?",
        grade, "summarize",
    ])
    with patch.object(agent_nodes, "get_llm", return_value=model):
        result = run_interview(transition_state(""), input_fn=scripted_input)
    summarize_interview_report(result)
    return result


ROLE_QUESTIONS = {
    "backend": (
        "검색 API에 정렬과 페이지네이션을 추가할 때 요청·응답 계약을 어떻게 정하겠습니까?",
        "정렬 값이 같은 데이터가 여럿일 때 다음 페이지에서 누락이나 중복을 어떻게 줄이겠습니까?",
        "데이터가 계속 추가된다면 오프셋과 커서 방식 중 무엇을 선택하고 어떤 경계를 시험하겠습니까?",
    ),
    "qa": (
        "조회와 저장의 응답 순서가 뒤집히는 오류를 실제 네트워크 없이 어떻게 재현하겠습니까?",
        "저장 전후 화면과 다운로드 결과가 같은 조건을 쓰는지 어떤 값으로 확인하겠습니까?",
        "출시 전 P0 테스트를 어떻게 선정하고 통과·실패를 다시 확인할 수 있는 증거를 무엇으로 남기겠습니까?",
    ),
}


def run_role_practice(role):
    questions = ROLE_QUESTIONS[role]
    print(f"[{role} 연습] 고정 질문 · 자동 채점 없음 · /skip 건너뛰기 · /quit 종료")
    answered = 0
    stopped = False
    for number, question in enumerate(questions, 1):
        print(f"[{number}/{len(questions)}] {question}")
        try:
            answer = input("답변: ").strip()
            while not answer:
                print("빈 답변입니다. 내용을 입력하거나 /skip을 선택해 주세요.")
                answer = input("답변: ").strip()
        except (EOFError, KeyboardInterrupt):
            stopped = True
            break
        if answer == "/quit":
            stopped = True
            break
        if answer != "/skip":
            answered += 1
    print(f"연습 {'중단' if stopped else '완료'} · 답변 {answered}개")
    return {"stopped": stopped, "answered": answered}
