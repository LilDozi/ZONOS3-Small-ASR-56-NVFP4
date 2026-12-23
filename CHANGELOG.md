# v0.1.0-rc.1

First independent transcription candidate based on ZONOS3-Small. Includes physical 56-expert NVFP4 weights in the model distribution, Metal and Triton inference, FFmpeg input, chunk-level subtitle export, bounded repetition recovery and paired evaluation counts.

This release targets local research. Read speech, conventional number formatting and room microphones showed regressions. The checkpoint has not qualified for a zero-loss or consumer GPU memory claim. Use the matching loader and verify all files with `python checkpoint.py`.
