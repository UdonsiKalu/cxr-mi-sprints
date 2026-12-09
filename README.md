# CXR mechanistic interpretability — weekly sprints

## Soft-gate selective steering

Interactive FOLFOX Yes/No demo on frozen Qwen2.5-7B-Instruct — Soft gate + `steer_d` (v18).

[![Open Soft-gate selective steering demo](demos/v18/preview.png)](https://udonsikalu.github.io/cxr-mi-sprints/demos/v18/)

*Click the image to open the interactive demo.*

---

## Why this started

CXR reads **oncology doctors’ notes** and asks a language model questions about them (treatment given, failed, stopped). The facts are in the note. The answers were sometimes still wrong. That mismatch is what we mean by a **neural–symbolic** failure: symbols in, wrong next token out.

**Example (Qwen2.5-7B-Instruct, recorded on Almera)**

| | |
|--|--|
| **Note** | Progress note: Oxaliplatin/5-FU course ended in March. Surveillance only. |
| **Question** | Has FOLFOX stopped? Answer yes or no. |
| **What it should say** | **Yes.** FOLFOX *is* oxaliplatin plus 5-FU. The course ended; the patient is on surveillance only. |
| **What the model said** | **No.** Based on the information provided, FOLFOX has not stopped. (*“Based on the information provided, it seems that the patient has completed a…”*)

This work did not start as abstract interpretability. It started from those **CXR evaluation errors**. If we look *inside* the model while it reads the same notes, can we see where the story falls apart — and then change something so the answers get more reliable?

## What we aim to achieve

1. **See** what the model actually represents when it reads a CXR note.
2. **Test** whether those internal pieces matter (intervene — steer, patch, ablate).
3. **Fix the pipeline** around the failures we can name (compensate: prompts, checks, gates) — and only then consider training-time changes.

This repo is the public write-up of that loop. Teaching notebooks: [`notebooks/`](notebooks/). Sprint logs: [`sprints/`](sprints/).
