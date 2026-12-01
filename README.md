# StyleVision | AI Hairstyle Recommendation

![Interface: PyQt5](https://img.shields.io/badge/Interface-PyQt5-238636.svg) ![Classifier: InceptionV3](https://img.shields.io/badge/Classifier-InceptionV3-0969da.svg) ![Landmarks: MediaPipe](https://img.shields.io/badge/Landmarks-MediaPipe-8250df.svg)


#### A desktop app that classifies face shape and previews recommended hairstyles on a photo.

> *Take a webcam photo and preview a hairstyle.* A single PyQt5 interface guides capture, face-shape analysis, and compositing.

## Demo Links

<p align="center">
  <a href="#pipeline"><b>Pipeline</b></a> &nbsp;·&nbsp;
  <a href="assets/hair_reco/"><b>Hairstyle assets</b></a> &nbsp;·&nbsp;
  <a href="#installation"><b>Setup</b></a>
</p>

## Abstract

StyleVision classifies a captured face as Heart, Oblong, Oval, Round, or Square. It selects hairstyle PNGs by face shape and gender, then uses facial landmarks to size and position the overlay.

## Pipeline

**Capture:** OpenCV webcam → position the face inside the guide → press `c` to capture

**Classification:** Captured photo → InceptionV3 → predicted face shape and confidence

**Preview:** MediaPipe FaceMesh → face region → resize and alpha-blend hairstyle PNG → `saved_image.png`

Details: [PyQt5 app](src/main.py) · [FaceMesh camera code](src/camera/FaceMesh.py) · [model training](training/)

## App Output

The app displays the predicted face shape, its confidence score, and the hairstyle preview. The [hairstyle PNGs](assets/hair_reco/) provide the source images for compositing.

## Installation

The [app entry point](src/main.py) requires PyQt5, OpenCV, TensorFlow, MediaPipe, and a webcam. Place the trained face-shape model at `weights/inceptionv3_model_weights`. Update the Windows-specific capture and hairstyle image paths in the source to match your local setup.

[Model components](models/) · [Experiments](experiments/) · [Early GUI implementations](archive/)
