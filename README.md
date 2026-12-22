# AI 인테리어 설계

방 사진 한 장으로 **2D 평면도와 3D 공간**을 만들고, 원하는 분위기에 맞는 가구를 **실제 치수**로 배치해 추천하는 웹 서비스입니다.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat&logo=flask&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-8E75B2?style=flat&logo=googlegemini&logoColor=white)
![CLIP](https://img.shields.io/badge/CLIP-412991?style=flat)
![three.js](https://img.shields.io/badge/three.js-000000?style=flat&logo=threedotjs&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat&logo=githubactions&logoColor=white)

<img src="docs/images/int-3d1.jpg" width="640" />

*방 사진으로 만든 3D 공간 (3.20m × 4.00m)*

- **기간**: 2026.06 ~ 진행 중
- **인원**: 4명
- **특허**: 인공지능 기반의 가상 인테리어 설계 방법 및 장치, 가상 인테리어 설계를 위한 객체 정보 생성 방법 (2026.12.07 출원, 10-2026-0252829)

## 주요 기능

| 기능 | 설명 |
| --- | --- |
| 평면도 생성 | 방 사진과 방 치수로 2D 평면도(SVG) 생성 |
| 3D 미리보기 | 같은 평면도 SVG를 돌출시켜 3D 공간으로 보여 줌 (3D 생성용 AI 호출 없음) |
| 평면도 편집 | 가구 드래그, 우클릭 90° 회전, 정보 툴팁 |
| 분위기 검색 | 문장으로 원하는 분위기를 적으면 CLIP으로 비슷한 인테리어 사진 검색 |
| 가구 추천 | 쇼핑 검색 결과에서 상품 실측 크기를 찾아 방에 맞는 가구로 교체 |

## 핵심 구현

### 1. 가구 SVG 하나로 2D와 3D를 함께 만들기

- **문제**: 3D를 만들려면 가구별 치수·높이표를 코드에 하드코딩해야 했음
- **해결**: 2D 그림을 요청할 때 도형별 높이(`data-z0`·`data-z1`)·둥글기·다리를 함께 받아 three.js `SVGLoader`로 돌출. 하드코딩한 치수·높이표 삭제
- **결과**: 2D와 3D가 같은 데이터를 읽고, 3D 생성에 추가 API 호출 없음

### 2. 상품 실측 크기 찾기

- **문제**: 쇼핑 검색 API가 상품 크기를 주지 않아 가구를 실제 치수로 배치할 수 없었음
- **해결**: 상품 제목의 치수를 파싱(축 라벨, cm 환산, 침대 규격, 단독 숫자)하고, 이후 제목 → 상품 페이지 → 사진 속 치수표 → Gemini 사진 추정 순서로 찾음. 찾은 곳은 `dimension_source`에 기록하고, 못 찾으면 지어내지 않음
- **결과**: 상품 160개 기준 크기 인식률 **38% → 100%** (카테고리 평균값은 실측이 아니라서 이후 제거)

### 3. AI 출력은 후보값으로만 쓰기

- Gemini 출력을 바로 쓰지 않고 범위와 관계를 검사한 뒤 실제 방 치수로 변환
- Florence 물체 탐지 결과를 근거로 넣고, 가구 종류별 신뢰도 기준을 적용해 사진에 없는 가구를 빈 사각형으로 채우지 않음
- 값의 출처(AI, 시스템, 사용자)를 구분해 사용자가 고친 가구는 자동 보정에서 고정

### 4. 단일 레포와 CI

- 따로 있던 frontend · backend · model1 · model2 · mood_pipeline 을 한 레포로 합치고 프롬프트를 파일로 분리
- PR과 main 푸시마다 Docker 이미지 안에서 pytest를 돌리고, 통과하면 GHCR에 이미지 업로드

## 구조

![시스템 구조도](docs/images/interior-arch.jpg)

모든 단계가 하나의 **Scene Graph**(가구 이름표, 위치, 크기, 방향, 출처)를 읽고 씁니다. 평면도 생성만 AI를 부르고, 편집·추천·3D는 이 데이터를 바꾸거나 읽기만 합니다.

```
interior/
├── backend/        # Flask 서버 (API + 화면)
├── frontend/       # Jinja2 템플릿, static css/js
├── model1/         # 사진 → 2D 평면도 (폴백 경로)
├── model2/         # 사진 → 평면도 SVG (기본), 상품 치수
├── mood_search_v1/ # CLIP 분위기 검색
├── prompts/        # Gemini 프롬프트 (*.txt)
└── tests/
```

자세한 구조와 환경변수는 [REPO_STRUCTURE.md](REPO_STRUCTURE.md)에 있습니다.

## 실행 방법

```bash
cp .env.example .env        # GEMINI_API_KEY 등 입력
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cd backend && python app.py  # http://127.0.0.1:5000
```

- 웹 서버는 `backend/`에서, 모델 스크립트(`python -m model1.cli --help`)는 루트에서 실행합니다.
- 테스트: 루트에서 `python -m pytest tests`
