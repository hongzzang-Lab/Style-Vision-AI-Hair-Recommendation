# StyleVision | AI Hairstyle Recommendation

![Interface: PyQt5](https://img.shields.io/badge/Interface-PyQt5-238636.svg) ![Classifier: InceptionV3](https://img.shields.io/badge/Classifier-InceptionV3-0969da.svg) ![Landmarks: MediaPipe](https://img.shields.io/badge/Landmarks-MediaPipe-8250df.svg)

#### 얼굴 사진에서 얼굴형을 분류하고 어울리는 헤어스타일을 합성하는 데스크톱 앱입니다.

> *웹캠으로 촬영한 사진에서 헤어스타일을 미리 봅니다.* 촬영 가이드, 얼굴형 분석, 헤어 합성을 한 PyQt5 화면에서 진행합니다.

## Demo Links

<p align="center">
  <a href="#pipeline"><b>동작 흐름</b></a> &nbsp;·&nbsp;
  <a href="assets/hair_reco/"><b>추천 이미지 자산</b></a> &nbsp;·&nbsp;
  <a href="#installation"><b>실행 준비</b></a>
</p>

## Abstract

StyleVision은 촬영 사진을 Heart, Oblong, Oval, Round, Square 중 하나로 분류합니다. 얼굴형과 성별에 해당하는 헤어 PNG를 찾고, 얼굴 랜드마크로 파악한 위치와 크기에 맞춰 합성합니다.

## Pipeline

**Capture:** OpenCV 웹캠 → 얼굴이 가이드 안에 들어오면 `c`로 촬영

**Classification:** 촬영 사진 → InceptionV3 → 얼굴형과 예측 신뢰도 표시

**Preview:** MediaPipe FaceMesh → 얼굴 영역 → 헤어 PNG 크기 조정·알파 합성 → `saved_image.png`

Details: [PyQt5 앱](src/main.py) · [FaceMesh 카메라 코드](src/camera/FaceMesh.py) · [모델 학습](training/)

## App Output

앱은 얼굴형과 예측 신뢰도, 헤어 합성 미리보기를 표시합니다. [헤어스타일 PNG](assets/hair_reco/)는 합성에 쓰는 입력 이미지입니다.

## Installation

[앱 진입점](src/main.py)에는 PyQt5, OpenCV, TensorFlow, MediaPipe와 웹캠이 필요합니다. 얼굴형 모델은 코드가 참조하는 `weights/inceptionv3_model_weights` 경로에 준비해야 합니다. 다른 PC에서 실행할 때는 소스에 지정된 Windows 촬영·헤어 이미지 경로를 로컬 환경에 맞게 조정해야 합니다.

[모델 구성](models/) · [실험 코드](experiments/) · [초기 GUI 구현](archive/)
