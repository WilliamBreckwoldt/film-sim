# film-sim
The purpose of this repo is to perform a detailed simulation of film grain to
emulate digital images as film photos.

Just the jupyter notebook "_film-sim.ipynb" to run the program.

By manipulating the presets and constants files (as well as input arguments to
main) you can significantly tune the code to the performance of your hardware.
The grains are simulated in multiple batches, so even low-spec machines should
be able to simulate billions of grains (given enough time).

## env
This repo was built in python 3.13 and needs the dependencies in
"requirements.txt".

## Use of AI
AI models in the Gemini LLM family were used to write the initial draft and
structure of this codebase, and to answer some simple questions. At this point
the codebase has been reworked so much that the AI code has either been
thoroughly reviewed or rewritten.

AI is NOT used to manipulate the images in this repo.