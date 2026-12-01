# StyleVision | AI Hairstyle Recommendation

#### 얼굴형을 분류하고 추천 헤어스타일을 촬영 사진에 합성하는 데스크톱 앱

`PyQt5` · `OpenCV` · `InceptionV3` · `MediaPipe FaceMesh`

[동작 흐름](#pipeline) · [실행 참고](#running) · [저장소 구성](#repository-layout)

## Overview

StyleVision은 얼굴 가이드라인이 있는 PyQt5 화면에서 사진을 촬영합니다. Heart, Oblong, Oval, Round, Square의 다섯 얼굴형을 분류하고, 성별과 얼굴형에 따른 헤어스타일을 추천합니다. 선택한 스타일을 얼굴 사진에 합성해 저장할 수 있습니다.

## Pipeline

| 단계 | 처리 |
| --- | --- |
| 촬영 | OpenCV로 카메라 프레임을 가져와 촬영 가이드 표시 |
| 얼굴형 분류 | InceptionV3 모델로 다섯 얼굴형 중 하나를 예측 |
| 합성 | FaceMesh로 얼굴 영역을 찾고 선택한 헤어 PNG를 오버레이 |
| 저장 | 합성 결과를 이미지로 저장 |

## Running

앱 진입점은 [`src/main.py`](src/main.py)입니다. 얼굴형 예측에는 코드가 참조하는 `weights/inceptionv3_model_weights` 경로에 학습 모델이 필요합니다.

## Repository Layout

| 경로 | 내용 |
| --- | --- |
| [`src/`](src/) | PyQt5 앱과 카메라 코드 |
| [`assets/hair_reco/`](assets/hair_reco/) | 합성에 사용하는 헤어스타일 이미지 |
| [`models/`](models/) · [`training/`](training/) | 모델 구성 및 학습 코드 |
| [`experiments/`](experiments/) · [`archive/`](archive/) | 실험 및 초기 GUI 구현 |
