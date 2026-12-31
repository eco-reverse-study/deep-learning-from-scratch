# 밑바닥부터 시작하는 딥러닝 3 — DeZero 직접 구현하기

『밑바닥부터 시작하는 딥러닝 3』(사이토 고키, 한빛미디어)을 따라 딥러닝 프레임워크 **DeZero**를 60단계에 걸쳐 직접 구현하며 공부한 기록입니다.

## 진행 상황

| 고지 | 내용 | 단계 | 상태 |
|---|---|---|---|
| 제1고지 | 미분 자동 계산 | Step 1 ~ 10 | ✅ 완료 |
| 제2고지 | 자연스러운 코드로 | Step 11 ~ 24 | ✅ 완료 |
| 제3고지 | 고차 미분 계산 | Step 25 ~ 36 | ✅ 완료 |
| 제4고지 | 신경망 만들기 | Step 37 ~ 51 | 🔄 진행 중 |
| 제5고지 | DeZero의 도전 | Step 52 ~ 60 | ⏳ 예정 |

## 폴더 구조

```
dezero/   직접 구현한 DeZero 패키지 (core, functions, utils)
notes/    고지별 학습 노트 (Jupyter Notebook)
steps/    단계별 실습 코드 (.py)
```

## 실행 방법

```bash
pip install -r requirements.txt
```

- `notes/`의 노트북을 열고 맨 위 **환경 설정 셀**을 먼저 실행하면 `from dezero import ...`로 바로 불러올 수 있습니다.
- 계산 그래프 시각화(Step 25~)에는 [Graphviz](https://graphviz.org/download/)가 필요합니다.
