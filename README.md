# Towards-a-Scalable-Speech-to-Text-System-with-Automated-Categorization
This repository contains the implementation of my Master’s Thesis:
“Towards a Scalable Speech-to-Text System with Automated Categorization of Large-Scale YouTube Data.”

The goal of this project is to design, implement, and evaluate a scalable pipeline for processing large multimedia datasets, with a focus on YouTube videos as a representative source of real-world, diverse, and noisy content.

# Project Overview
# 1. Data Collection
Automated downloading of videos and audio streams from YouTube using yt-dlp and pytube.

Metadata (title, channel, duration, license) captured and stored for traceability.

# 2. Data Storage
Use of MongoDB with GridFS for scalable and fault-tolerant management of heterogeneous data.

Storage of raw video, processed audio, transcripts, and derived features within a single framework.

# 3. Audio Preprocessing
Extraction of audio tracks using FFmpeg, ensuring broad codec support and efficient conversion.

Application of noise reduction, loudness normalization, and mono conversion with Pydub.

Standardization to uniform sampling rates for compatibility with ASR models.

# 4. Automatic Speech Recognition (ASR)
Comparative evaluation of multiple ASR models: Whisper (OpenAI), Vosk, Wav2Vec2, and DeepSpeech.

Selection of Whisper as the primary model due to its superior Word Error Rate (WER), multilingual capability, and timestamp support.

# 5. Transcript Preprocessing
Cleaning of ASR outputs via tokenization, lowercasing, punctuation removal, stopword filtering, and lemmatization.

Retention of timestamps for segment-level analysis and topic drift detection.

# 6. ic Modeling & Semantic Analysis
Classical LDA (Latent Dirichlet Allocation) vs. modern embedding-based approaches.

BERTopic employed with SBERT embeddings, UMAP dimensionality reduction, and HDBSCAN clustering.

Generation of interpretable topic labels and visualization of hierarchical topic structures (treemaps, sunbursts)

# 7. Evaluation
ASR Performance: Word Error Rate (WER), Character Error Rate (CER), and processing speed.

Topic Modeling Quality: Coherence scores (C_v, u_mass), Silhouette scores, and qualitative interpretability.

Scalability: Runtime and throughput benchmarks for audio processing and clustering.

# Results
ASR: Whisper achieved lowest WER (~3–6%), outperforming Vosk and Wav2Vec2.

Topic Models: BERTopic produced the highest coherence (C_v ≈ 0.63) and most interpretable clusters.

Efficiency: FFmpeg processed 5-minute audio in <10 seconds; MongoDB GridFS scaled effectively with >100 files.

# Tools & Frameworks
MongoDB

FFmpeg

Whisper

BERTopic

Sentence-BERT

scikit-learn

PyTorch

