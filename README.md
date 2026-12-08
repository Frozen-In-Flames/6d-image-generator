# 6D Image Generator

6D Image Generator is a local text-to-image pipeline that turns a text prompt into a six-channel image: three color channels (R, G, B), one depth channel, and two motion-flow channels (flow-x and flow-y), all at the same resolution. That is the exact meaning of "6D" in this build: six per-pixel channels. It is not a six-dimensional spatial volume, not volumetric capture, and not a NeRF. The local viewer renders the RGB channels with depth parallax on mouse move and motion playback from the flow channels.

This is Aries Hilton's personal project, built from his June 23, 2023 article "The Secret Behind My 6D Image Generator: How I Use VAE, GAN, and Transformer Models to Create Stunning Images from Text Prompts" (Astral Gateway edition 184). The article's design is a three-stage pipeline: a VAE encodes data into a compact latent vector, a GAN decodes the latent vector into an image, and a Transformer stage conditions the result on the words of the text prompt. This build is a clean reimplementation of that design in PyTorch, with the printed code's shape bugs, undefined names, duplicated block, and loss mismatches fixed and recorded as corrected copy defects in `docs/BUILD_REPORT.md`.

## What it does

- Takes a text prompt in English and generates a six-channel image at 256x256 in the full config, or 64x64 in the recorded demo config.
- Trains on a seeded synthetic procedural dataset with exact depth and flow ground truth. No ImageNet download exists anywhere in the v1 code path. A user-supplied local folder of images plus a captions file is supported as an option.
- Runs on CPU first, GPU if available. The recorded demo run trains at 64x64 for 20 epochs so it finishes in minutes on CPU; the full 256x256 100-epoch run is a documented longer run.
- Ships a local static viewer (`viewer/index.html`) with the same layout as the article's front end: container, heading, form, prompt field, Create button, 800x800 canvas, blue submit button. The viewer loads local output files, renders RGB with depth parallax on mouse move, and plays motion from the flow channels. It makes no network call and never contacts SunSiteVR.com or any other endpoint.

## Quick start

```sh
python -m venv .venv
.venv/bin/pip install -r requirements.txt
export PYTHONPATH=src
```

CPU-only install (smaller, no CUDA libraries). The PyTorch CPU index
hosts only torch, so install the other packages from PyPI first:

```sh
.venv/bin/pip install numpy pillow matplotlib
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
```

```sh
# Recorded demo run: train at the reduced demo config, then generate the
# article's example prompt at a fixed seed.
.venv/bin/python -m sixd.cli --demo --seed 42 demo --out runs/demo

# Train only (full config: 256x256, 100 epochs, batch 64).
.venv/bin/python -m sixd.cli train --out runs/full

# Generate from a prompt with a trained checkpoint.
.venv/bin/python -m sixd.cli generate --checkpoints runs/demo/checkpoints \
  --prompt "a pharaoh in the style of Egyptian hieroglyphics" --out runs/demo/output

# Write viewer PNGs from a six-channel .npz file.
.venv/bin/python -m sixd.cli view-prep --input runs/demo/output/sixd.npz --out viewer/output

# Negative controls: shuffled captions, varied seeds, varied prompts.
.venv/bin/python -m sixd.cli controls --checkpoints runs/demo/checkpoints --out runs/demo
```

Then open `viewer/index.html` in a browser, press "Load demo outputs" (serve the `viewer/` folder over local HTTP), or pick the RGB, depth, and flow PNGs with the file pickers.

## How the pipeline works

1. **Text conditioning (Transformer stage).** A small text encoder (embedding plus a Transformer encoder at d_model 128, matching the latent size) turns the prompt into a conditioning vector and token embeddings. The generator's features attend to the token embeddings through cross-attention, so the words of the prompt steer the generated image. The text-image matching term is a cosine-similarity loss between the prompt embedding and a pooled embedding of the generated RGB image.
2. **VAE.** A convolutional encoder with ReLU activations maps an image to a 128-dimensional mean vector and a 128-dimensional log-variance vector; a transposed-convolution decoder with a sigmoid output reconstructs it. Reconstruction loss is mean squared error against images scaled to 0 to 1, plus KL divergence. The VAE encodes images during training only.
3. **GAN.** The generator takes a sampled latent vector concatenated with the prompt conditioning vector and outputs six channels: RGB with tanh, depth with sigmoid, flow with tanh. The discriminator judges the RGB channels only, with convolutions, batch normalization, and LeakyReLU 0.2, and a sigmoid output. Adversarial losses are binary cross entropy with targets sized from the actual batch.
4. **Depth and flow supervision.** The depth and flow heads train against the exact ground truth of the synthetic procedural data, with mean squared error losses. The flow head outputs tanh in [-1, 1], representing flow divided by 2 (procedural ground truth spans about -2 to 2 pixels per frame); saved flow is in pixels per frame.

Training uses one combined backward pass per step over the summed losses, with one Adam optimizer per model group (learning rate 0.0002, beta1 0.5), matching the article's hyperparameters.

## Measured demo results

The recorded demo run (`runs/demo/demo_log.json`) trains at 64x64 for 20 epochs on 256 synthetic samples and generates the article's example prompt, "a pharaoh in the style of Egyptian hieroglyphics", at seed 42. See `docs/BUILD_REPORT.md` for the measured losses, depth mean absolute error, flow endpoint error, text-image match score, and generation time, plus the negative controls. Generation time is measured on CPU and reported; no real-time claim is made.

## Claims and proofs

The build is judged in the patent-office form: Claims, Implications, Methods, Proofs. The full sheet is in `docs/BUILD_REPORT.md`. In short:

- C1 (text prompt drives a three-stage pipeline that produces a matching image): PROVEN, with the recorded demo run and negative controls.
- C2 (the output is a six-channel image with depth and motion, viewable from different angles): PROVEN, with the six-channel output, depth and flow errors against ground truth, and viewer screenshots at two tilt positions and two motion frames.
- C3 (the pipeline trains end to end with the stated losses and hyperparameters, at the recorded demo config of 64x64, batch 8, 20 epochs): PROVEN, with the training run log and unit tests. The full 256x256, batch 64, 100-epoch config is a documented longer run that has not been run and is not claimed.
- C4 (a local front end lets a user type a prompt and view the image on canvas): PROVEN, with the viewer smoke test.
- C5 (better than other named image generators): UNPROVEN. No comparison appears in this repo.
- C6 (real-time generation): UNPROVEN. Generation time is measured and reported, and no real-time claim is made.
- C7 (prompts in any language): UNPROVEN. English prompts only in v1.

A claim without a proof is labeled unproven, never quietly dropped or quietly asserted.

## SunSiteVR statements from the article

The article states that the front end code is the code "that SunSiteVR is currently using", and states: "How to use this service? through SunSIteVR.com (Give us a call)". The article's licensing line reads: "Those that seek to leverage my software can request licensing or a demo through my website at SunSiteVR.com". The article's footer signature reads: "Chief Technology Officer, SunSiteVR LLC, Email: Contact@sunsitevr.com".

SunSiteVR.com is the contact channel named in the article for licensing and demos of his software. This build is Aries Hilton's personal project built from his June 23, 2023 article. SunSiteVR LLC is not the owner, publisher, or operator of this build. The build makes no network call to SunSiteVR.com and is not a company service. The article's copyright line names Aries Hilton, not SunSiteVR LLC.

## License

Apache License 2.0. See `LICENSE`.
