# 3D Sound Source Localization using CNN Regression

## Problem
Classical DOA estimators (MUSIC, ESPRIT) degrade in reverberant,
multipath indoor environments. This project explores a CNN-based
regression approach as an alternative.

## Status
🚧 In progress — currently building the acoustic simulation pipeline (Pyroomacoustics)


##Acoustic Physics Simulation

RIR(Room Impulse Response) - A fingerprint to a room , how audio behaves 
RT60  - how long it takes for the audio to decay to 60db
SNR(Signal to Noise Ratio) - mixing actual audio with noise for robustness in training 

## Plan
- [ ] Room/RIR simulation with controllable RT60 and SNR
- [ ] STFT + IPD feature extraction
- [ ] CNN regression model
- [ ] Baseline comparison vs MUSIC
- [ ] Sim2real validation on MIRD dataset

## Setup
pip install -r requirements.txt
