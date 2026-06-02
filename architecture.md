# System Architecture

## Overview

This system processes multiple RTSP camera streams and combines face recognition with person re-identification (ReID) to assign stable identities across frames.

At a high level, the architecture has 5 stages:

1. Camera frame ingestion
2. Parallel face and body processing
3. Fusion and tracking
4. Logging
5. Visualization

## High-Level Flow

```text
RTSP Camera Streams
    -> ThreadedStream (frame capture)
    -> Parallel processing:
       - Face Pipeline
       - Body/ReID Pipeline
    -> Fusion & Tracking Logic
    -> ID Assignment & Update
    -> Logging System / Visualizer
```

## Components

### 1. Input Layer

- `RTSP Camera Stream 1 ... N`
  - Multiple camera sources provide live video.
- `ThreadedStream (Frame Capture)`
  - Captures frames asynchronously from each RTSP stream.
  - Decouples camera IO from downstream inference.

### 2. Face Pipeline

The face pipeline is responsible for recognizing known identities from facial information.

- `Face Detector (SCRFD)`
  - Detects face bounding boxes in incoming frames.
- `Face Recognizer (ArcFace)`
  - Extracts face embeddings from detected faces.
- `Face FAISS Index (Known Faces)`
  - Stores embeddings for known people.
  - Supports nearest-neighbor search for face matching.

Flow:

```text
Frame
    -> SCRFD
    -> ArcFace
    -> Face FAISS Index
```

### 3. Body / ReID Pipeline

The body pipeline detects people and extracts appearance features for re-identification.

- `Person Detector (YOLOv11)`
  - Detects person bounding boxes.
- `Feature Extractor (TransReID/ViT)`
  - Extracts body embeddings for each detected person.
- `ReID FAISS Index (Dynamic Gallery)`
  - Stores and updates embeddings for tracked people.
  - Used for identity retrieval across frames and cameras.

Flow:

```text
Frame
    -> YOLOv11
    -> TransReID / ViT
    -> ReID FAISS Index
```

### 4. Fusion & Tracking Logic

This stage combines outputs from the face pipeline and body pipeline to produce stable identities.

- `Face-Body Matching (IoU Check)`
  - Associates detected faces with detected bodies based on spatial overlap.
- `ReID Matching (Adaptive Voting)`
  - Uses body embeddings and gallery search to select the most likely identity.
- `ID Assignment & Update`
  - Assigns a new or existing ID.
  - Updates tracking state and feature memory.

This is the core decision-making layer of the system.

## Outputs

### Logging System

- `Logging System (JSON)`
  - Receives identity assignment results.
  - Stores tracking and recognition events for later analysis or auditing.

### Visualizer

- `Visualizer (Annotated Frame)`
  - Renders bounding boxes, labels, and identity information on frames.

## End-to-End Data Flow

```text
RTSP Streams
    -> ThreadedStream
    -> Face Pipeline
       -> SCRFD
       -> ArcFace
       -> Face FAISS Index
    -> Body/ReID Pipeline
       -> YOLOv11
       -> TransReID/ViT
       -> ReID FAISS Index
    -> Fusion & Tracking Logic
       -> Face-Body Matching
       -> ReID Matching
       -> ID Assignment & Update
    -> Logging System
    -> Visualizer
```

## Design Notes

- The face pipeline and body pipeline operate in parallel on the same input frames.
- Face recognition is backed by a static known-face gallery.
- ReID uses a dynamic gallery that evolves as the system tracks people over time.
- Fusion logic is necessary because face recognition alone may fail when faces are occluded, while ReID alone may be ambiguous without face confirmation.
- The architecture is designed for multi-camera tracking, not just single-camera detection.

## Diagram Source

This document was derived from [system_architecture.drawio](/home/thainv/source/TransReID/system_architecture.drawio).
