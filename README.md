# EMG-Based Gesture Recognition and Real-Time Robotic Control

This project implements a subject-robust electromyography (EMG) gesture recognition pipeline with real-time robotic control using a KUKA iiwa arm simulated in PyBullet. The system combines feature-based EMG preprocessing, a convolutional encoder with domain adaptation, few-shot calibration, and real-time inference constraints.

The goal is to evaluate how well subject-invariant latent representations learned offline transfer to causal, streaming real-world conditions.

## Project Overview

**Key components:**

* Feature-based EMG preprocessing using Ninapro DB1
* CNN encoder trained with CORAL-based domain adaptation
* Leave-One-Subject-Out (LOSO) training
* Few-shot calibration using latent-space prototypes
* Real-time inference with causal windowing
* PyBullet simulation of KUKA iiwa for closed-loop evaluation

## Data Pipeline

1. **Raw EMG (Ninapro DB1)**

   * 10 electrodes sampled over time

2. **Sliding Window Feature Extraction**

   * Window size: 50 samples
   * Overlap: 25 samples
   * Per-channel features:

     * MAV, RMS, VAR, waveform length, zero crossings
     * Mean frequency, median frequency
   * Total features: **70 per window**

3. **Temporal Windowing**

   * Feature windows are stacked into temporal windows of length 20
   * Final encoder input shape: (C=70, T=20)


## Model Architecture

### CNN Encoder

* Input: (70, 20) feature windows
* Three 1D convolutional blocks:

Conv1D → BatchNorm → ReLU

* Kernel sizes: 3–5
* Output: **128-dimensional latent embedding**

### Domain Adaptation

* CORAL loss aligns source and target latent covariances
* Reduces subject-specific feature bias
* Trained under LOSO protocol

### Classification

* Linear classifier head for gesture prediction
* Alternative inference via:

  * Latent-space prototypes
  * k-Nearest Neighbors (kNN)

## Real-Time Inference

* Fixed-length rolling buffers
* No future context
* Feature windows generated sequentially
* Majority-vote smoothing over recent predictions

Despite reduced frame-level accuracy, end-effector motion remains stable and interpretable.

## File Structure

* notebooks contain initial iterations of the project's visualizations
* results contain initial iterations of the trained, frozen DANN encoder and classifier
* saved_models is the mroe recent iteration containing frozen, trained DANN encoders and classifiers
* src contains all the main code creating the simulation
* DANN.py has code for the DANN pipeline
* data_loader.py serves the function of intial data loading and feature extraction
* gesture_detector.py implements the DANN model to actually classify gestures
* runtime.py defines the entire "realtime" simulation mode and puts all the pieces together

## Running the Project

### Training (LOSO + Domain Adaptation)

python runtime.py

This will respond according to the arguments in "main":

If "train" is selected then:
* The model will be trained using the DANN pipeline
* the trained encoder and classifier will be saved in /results/

If "realtime" is selected then:
* Load a trained encoder and classifier
* Perform few-shot calibration on a new subject
* Run real-time inference
* Control a KUKA iiwa arm in PyBullet

## Key Results

* **Offline accuracy:** ~87%
* **Real-time causal accuracy:** ~35%
* **Qualitative performance:** Stable, interpretable end-effector motion

The results highlight the tradeoff between offline performance and deployable, causal inference.

## References

* Ganin & Lempitsky, *Domain-Adversarial Training of Neural Networks*, JMLR 2016
* Jafarzadeh et al., *Deep Learning for EMG Prosthetic Control*, IEEE ISMCR 2019
* Zbinden et al., *Real-Time Motor Intent Decoding*, IEEE TNSRE 2024



