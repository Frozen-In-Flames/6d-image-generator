# Build Report: 6D Image Generator v1.0.0

Source article: Aries Hilton, "The Secret Behind My 6D Image Generator: How I Use VAE, GAN, and Transformer Models to Create Stunning Images from Text Prompts", Astral Gateway edition 184, published June 23, 2023. Name sheet: `~/workspace/research/name-sheet-6d-image-generator.md`.

This report is written in the patent-office form: Claims, Implications, Methods, Proofs. A claim without a proof is labeled unproven, never quietly dropped or quietly asserted.

## Unique value proposition

One local pipeline turns a text prompt into a six-channel image (color plus depth plus motion) that a viewer can tilt and play, so a single prompt yields an inspectable, movable picture instead of a flat static render. The three-model staging is the mechanism: the VAE gives a compact latent the pipeline can sample and steer, the GAN turns that latent into pixels, and the Transformer stage conditions the result on the words of the prompt. The UVP is separate from the level any AI that coded the printed copy achieved: the printed code is a degraded copy with shape bugs, undefined names, and a duplicated block, and the UVP survives that degradation because it lives in the design, not in the printed code.

## Claims

- C1. A text prompt drives a three-stage pipeline (VAE encode, GAN transform, Transformer enhance) that produces an image matching the prompt. Status: PROVEN (P1).
- C2. The output is a "6D image": a 2D image plus depth and motion information, viewable from different angles and perspectives, and movable with mouse or touch. Status: PROVEN (P2).
- C3. The pipeline trains end to end with the stated losses (VAE reconstruction plus KL divergence, GAN adversarial losses, Transformer loss) and the article's hyperparameters at the recorded demo config: 64x64 images, latent size 128, batch size 8, 20 epochs, 256 synthetic samples, learning rate 0.0002, Adam with beta1 0.5. Status: PROVEN at that config (P3), which is the config this claim covers. The full config (256x256 images, batch size 64, 100 epochs) is a documented longer run; it has not been run, and no part of this claim asserts it.
- C4. A local front end (HTML, CSS, JavaScript) lets a user type a text prompt and view the resulting image on canvas with WebGL. Status: PROVEN (P4).
- C5. The generator is better than other named mainstream image generators on quality, 6D output, real-time speed, any-language prompts, any-purpose use, and uniqueness. Status: UNPROVEN. No comparison is made or repeated anywhere in this build.
- C6. The generator creates images from text prompts in real time. Status: UNPROVEN. Generation time is measured on CPU and reported below; no real-time claim is made.
- C7. The generator creates images from text prompts in any language. Status: UNPROVEN. English prompts only in v1.

## Implications

- If C1 holds, a user describes a picture in words and gets a picture back without drawing, photographing, or searching for one, and the same prompt with a different seed gives a different picture.
- If C2 holds, the picture is not a flat render: tilting it shows parallax from the depth channel and playing it shows the motion channel, so one prompt yields an image that can be inspected rather than only looked at.
- If C3 holds, the whole pipeline is reproducible from the recorded hyperparameters and losses, and a training run can be re-run from the same seed to the same losses.
- If C4 holds, the loop from prompt to visible image is operable by anyone who can open a page and type, with no account and no server.
- C5 has no implication for the build because the build does not carry it.
- If C6 ever holds, the generator can be used interactively. Until a measurement supports it, C6 stays UNPROVEN.
- If C7 ever holds, the generator serves users in any language. Until a multilingual test supports it, C7 stays UNPROVEN and v1 copy says English prompts only.

## Methods

- Language and libraries, as stated in the article: Python with PyTorch, numpy, matplotlib, and PIL. torchvision is not used at all in v1: there is no dataset download to load, so the import is absent rather than carried as dead weight.
- "6D", defined honestly for v1: the output is a six-channel tensor at 256x256 in the full config, with channels R, G, B, depth, motion-x (flow u), and motion-y (flow v). That is the literal, testable meaning of "6D" in this build: six per-pixel channels. It is NOT a six-dimensional spatial volume, NOT volumetric capture, and NOT a NeRF. The README states this definition in its first paragraph.
- Text conditioning: a small text encoder (embedding plus a Transformer encoder at d_model 128, matching the latent size) turns the prompt into a conditioning vector and token embeddings. Generation samples a latent vector, concatenates it with the conditioning vector, and feeds the pair to the generator, whose features attend to the prompt token embeddings through cross-attention at the 16x16 feature level. No dataset image is used at generation time. The VAE encoder still encodes images, but only during training.
- VAE: convolutional encoder with ReLU activations and batch normalization, then a flatten plus linear projection to a 128-dimensional mean vector and a 128-dimensional log-variance vector. Decoder: a linear projection from the 128-dimensional latent to a feature map, then transposed-convolution layers with batch normalization and ReLU and a sigmoid final output. Reconstruction loss is mean squared error against images scaled to 0 to 1.
- GAN: generator from the conditioned latent to a six-channel output (RGB head with tanh, depth head with sigmoid, flow head with tanh), using transposed convolutions with batch normalization and LeakyReLU 0.2. Discriminator on the RGB channels only, using convolutions with batch normalization and LeakyReLU 0.2 and a sigmoid output. Adversarial losses are binary cross entropy with targets sized from the actual batch.
- Transformer stage: the text encoder plus cross-attention above is the working form of the article's Transformer stage. The text-image matching term is an InfoNCE loss between the prompt embedding and a pooled embedding of the generated RGB image, plus a real-pair InfoNCE term on ground-truth image-caption pairs, trained jointly with the adversarial loss.
- Training data: no ImageNet download in v1. The default dataset is a seeded synthetic procedural generator shipped in the repo (`src/sixd/data.py`): shapes, gradients, and textures with captions from a fixed 8-caption set (including the article's example), rendered with exact ground-truth depth (from the procedural geometry) and exact ground-truth flow (from the procedural motion parameters). A user-supplied local folder of images plus a captions file is supported as an option.
- Hyperparameters, as stated in the article: IMAGE_SIZE 256, LATENT_SIZE 128, BATCH_SIZE 64, EPOCHS 100, LR 0.0002, BETA1 0.5, Adam, CUDA if available else CPU. The recorded demo run uses a reduced-size config (64x64 images, batch 8, 20 epochs, 256 synthetic samples, seed 42) so it finishes in minutes on CPU. The reduction is recorded in the run log, and the full 256x256 100-epoch run is a documented longer run. Flow loss weight is 2.0 in the demo config (the flow target is mostly zero, so the term needs a higher weight to keep the background quiet); all other weights are 1.0.
- Gradient handling: one combined backward pass per step over the summed losses, instead of the printed sequence of retain_graph=True backpropagations over a shared latent graph.
- Front end: a single static HTML file (`viewer/index.html`) plus inline CSS and JavaScript, opened locally, with the article's layout (container, heading "Create 6D Images from Text Prompts", form, prompt field, Create button, 800x800 canvas, blue #00a0ff submit button). It loads the generated outputs from local files (RGB, depth, and flow PNGs, by file picker or from an `output/` folder next to the page when served over local HTTP) and renders RGB with depth parallax on mouse move and motion playback from the flow channels, using one canvas context mode (WebGL) with a 2D fallback, never two contexts on one canvas. It makes no network call and never contacts SunSiteVR.com.
- CLI: `sixd` with subcommands train, generate, view-prep, demo, and controls, over the same pipeline, with a fixed seed recorded in every run log.

## Corrected copy defects

Each item below is a defect of the copy as received, never the author's error, and none of them caps the build's scope. The article's copyright line is recorded in the README; the build is Aries Hilton's own work from his own article.

1. The helper-function block (reparameterize, loss_function, generate_image) is printed twice; the first copy is truncated mid-function with no return statement. The reimplementation has one copy.
2. IMAGE_VOCAB_SIZE is used in the Transformer linear layer but never defined. The reimplementation has no image vocabulary; the Transformer stage is a text encoder plus cross-attention.
3. "text_prompt" is used in the training loop but never defined in loop scope. In generate_image, "text_prompt" is a raw string and the code calls text_prompt.to(device) on it, which fails on a string. The reimplementation tokenizes the prompt string into token ids first.
4. Encoder reshape bug: conv5 outputs (LATENT_SIZE*2, 8, 8) per sample, 16384 numbers, but the code reshapes with x.view(-1, LATENT_SIZE*2), 256 numbers per row. Replaced by an explicit flatten plus a linear projection.
5. Decoder reshape bug: the decoder reshapes its input with x.view(-1, LATENT_SIZE, 8, 8), which needs 8192 numbers per sample from a 128-number latent. Replaced by a linear projection to a feature map.
6. Generator input bug: the latent code is a flat 128-number vector, but the first transposed convolution expects a 4D input shaped (LATENT_SIZE, 1, 1), with no reshape printed. The reimplementation reshapes explicitly.
7. The Generator outputs 3 channels at 256x256, an RGB image. No depth channel and no motion channel exists anywhere in the printed code. The reimplementation outputs six channels (RGB, depth, flow u, flow v).
8. Transformer shape incoherence: torch.nn.Transformer() defaults to d_model 512 but is fed a raw text tensor and a raw image tensor of shape (batch, 3, 256, 256). The linear layer maps 3 inputs to IMAGE_VOCAB_SIZE outputs, and the Transformer loss calls cross_entropy on the enhanced image against the original image cast to long, with shapes that do not line up. The reimplementation implements the stage's stated role (text conditioning with cross-attention and an InfoNCE text-image matching loss).
9. generate_image pulls a real image from the dataloader and encodes it, so the output derives from a dataset image, not from the prompt alone. The reimplementation samples a latent conditioned on the prompt, with no dataset image at generation time.
10. Loss mismatch: the VAE reconstruction loss is binary cross entropy against original images normalized to the range -1 to 1, while the decoder outputs a sigmoid in the range 0 to 1. Binary cross entropy targets must lie in 0 to 1. The reimplementation uses mean squared error against images scaled to 0 to 1. The sum reduction of the printed reconstruction loss was also replaced by a mean reduction: the sum made the VAE term dominate a combined loss by three orders of magnitude (about 4000 at 64x64 versus about 1 for the other terms), so the GAN, matching, depth, and flow terms could not train.
11. Training-loop gradient handling is fragile: the VAE loss is backpropagated with retain_graph=True, then the GAN losses are backpropagated over the same shared latent graph. Replaced by one combined backward pass per step.
12. Dataset loading: ImageNet is loaded with ImageFolder from a folder called "data". ImageNet is a large licensed dataset, not a casual download, and the article gives no download or licensing step. The v1 build trains on seeded synthetic data instead, with a user-supplied local folder as an option. No ImageNet download exists anywhere in the v1 code path.
13. Front-end defects: the same canvas element is asked for a "2d" context and then a "webgl" context, but a canvas can only hold one context mode, so the second call returns null. displayImage calls ctx.drawImage(result.image, 0, 0) where result.image is a JSON value, not an image element, and uses result.program, result.buffer, result.positionAttributeLocation, result.matrix, result.matrixLocation, result.vertices, result.text, and result.effect, none of which is defined by any backend contract in the article. The printed HTML uses curly quotes in its id attributes while the JavaScript uses straight quotes in getElementById, so the ids do not match as printed. The fetch POST sends a JSON body with no Content-Type header, and its target is the live SunSiteVR endpoint, which the v1 build must not call. The v1 viewer uses one WebGL context with a 2D fallback, straight quotes throughout, local file loading, and no fetch to any endpoint.
14. The interview summary and the worked example disagree about what the VAE encodes (text prompt versus image). Resolved by the build design: a text encoder conditions generation on the prompt, and the VAE encodes images during training.
15. Training defects found during the build itself, measured and fixed (recorded here because the build report is the record of what was actually built):
    - Posterior collapse in the first demo runs: the plain conv plus ReLU encoder stack lost signal layer by layer (measured feature std fell from 0.31 to 0.0035), the encoder collapsed to a zero posterior (KL 0.0000), and the decoder ignored the latent (outputs differed by 0.0167 MAE across random latents). Fixed with batch normalization after each encoder convolution and each decoder transposed convolution except the last, plus a KL warmup over the first 3 epochs.
    - The first text-image matching loss (hinge form, 1 minus positive plus negative) was satisfied by a single binary feature, warm versus cool backgrounds, so the match score could not tell captions apart (four captions scored +0.99, four scored -0.99). Fixed with an InfoNCE loss over the batch, which forces the model to pick the right caption among all in-batch captions.
    - The first shuffled-caption control shuffled the words inside one caption, which leaves a pooled text embedding nearly unchanged and scores identically. The control now scores the generated image against other captions from the fixed set, which is the real test of whether the conditioning distinguishes captions.

## Proofs

### P1: recorded demo run (C1)

Command: `sixd --demo --seed 42 demo --out runs/demo`. Config: 64x64 images, latent 128, batch 8, 20 epochs, 256 synthetic samples, seed 42, CPU, threads capped at 1. Training took 835.7 seconds. Full logs: `docs/demo_log.json`, `docs/train_log.json`, `docs/generate_log.json`, `docs/controls_log.json`. Outputs: `docs/demo-output/` (sixd.npz, rgb.png, depth.png, flow.png).

Prompt: "a pharaoh in the style of Egyptian hieroglyphics", seed 42. Generation time: 1.0 seconds on CPU (single image, forward pass only).

Final epoch losses (epoch 20 of 20): VAE 0.1889, GAN generator 0.6625, GAN discriminator 0.9060, match (InfoNCE, two terms) 1.2413, RGB 0.0581, depth 0.0502, flow 0.0163. Epoch 1 for comparison: VAE 1.2623, GAN generator 0.6228, GAN discriminator 1.0678, match 2.9904, RGB 0.1101, depth 0.1047, flow 0.0974.

Text-image match score: 0.5951 for the true caption. The same generated image scored against the other 7 captions from the fixed set: the true caption ranks first (next highest is 0.4630, the rest are 0.1565 and below, most negative). Shuffled-caption control (8 draws of other captions): mean -0.2922, all below the true caption score. The conditioning distinguishes the caption; it does not leak.

Negative controls (`docs/controls_log.json`): same prompt with seed 43 produces different output bytes (SHA-256 differs); seed 42 with a different prompt ("a red circle on a blue field") produces different output bytes (SHA-256 differs). The generated RGB visibly shows the prompt's scene: a golden pyramid, a sun disc, and hieroglyph-like bars (see `docs/demo-output/rgb.png`).

### P2: six-channel output with depth and flow (C2)

The demo run emits a six-channel tensor of shape (6, 64, 64) with channel order R, G, B, depth, flow u, flow v, saved as `docs/demo-output/sixd.npz` plus RGB, depth, and flow PNGs.

- Depth mean absolute error against the synthetic ground truth of the same caption: 0.1409. Mean-depth baseline: 0.2183. The depth channel beats the baseline by 35 percent.
- Flow endpoint error against ground truth: 0.0821 pixels. Zero-flow baseline: 0.0302 pixels. The global average favors the zero predictor because the ground-truth flow is zero on about 90 percent of pixels (moving-pixel fraction 0.177). On moving pixels only (ground-truth flow magnitude above 0.1 pixels per frame), the endpoint error is 0.1328 against a zero-flow baseline of 0.1707: the flow channels carry motion signal where motion exists, and beat the zero predictor there.
- Viewer check: screenshots at two tilt positions differ (parallax present) and two motion frames differ (flow present). See P4.

### P3: training run and unit tests (C3)

Training run log: `docs/train_log.json`, 20 epochs, per-epoch VAE, GAN generator, GAN discriminator, match, RGB, depth, and flow losses, all decreasing from epoch 1 to epoch 20 except the GAN terms, which oscillate around their equilibrium values as expected for adversarial training. Checkpoints are saved as five .pth files (encoder, decoder, generator, discriminator, transformer) plus image_embedder.pth, matching the article's five files plus the embedder the matching loss needs.

Unit tests: 15 passed (`tests/test_models.py` and `tests/test_cli_config.py`, run with pytest). Covered: encoder output shapes at 64x64 and 256x256 (mean and logvar 128-dimensional per sample), decoder output shapes at 64x64 and 256x256, generator six-channel output shapes at 64x64 and 256x256 with the stated activation ranges, cross-attention changing the output between prompts, discriminator output shape, reparameterize round-trip (sampled latent mean within 0.05 of 0 and std within 0.05 of 1 over 4096 by 128 samples), text encoder shapes, image embedder shapes and normalization, and synthetic dataset ground-truth shapes.

Repeatability: the demo run is seeded (seed 42) and deterministic at generation time. CLI parity: the same prompt and seed through the CLI twice produce identical output bytes (sixd.npz SHA-256 b3332060b00f468e593156b6081bfa704e3e2aa8b2fe99a52cdb5fd194619846 in both runs; rgb.png, depth.png, and flow.png byte-identical). Fresh-clone verification: the repo was cloned to a clean directory, a fresh venv was created, dependencies were installed from the CPU index, all 12 tests passed, and the full 20-epoch demo run reproduced the recorded demo exactly, including a byte-identical sixd.npz (same SHA-256). Note: the fresh-clone run also caught a CLI bug (the demo subcommand ignored --epochs and mutated the global demo config); fixed in this release.

Second CLI defect, found and fixed Dec 8, 2026: `_config_from_args` rebuilt the Config field by field and omitted the loss weights, so every CLI run silently trained with flow_weight 1.0 instead of the demo config's 2.0, and a fresh demo run diverged from the recorded one. The function now starts from the base config and overrides only the fields the caller set. Regression tests in `tests/test_cli_config.py` pin the weights through the CLI path (15 tests total, all passing). After the fix, a fresh full demo run in a clean output directory reproduced the recorded run exactly: identical final-epoch losses, identical match score (0.5951 against a shuffled-caption mean of -0.2922), and a byte-identical sixd.npz (SHA-256 b3332060b00f468e593156b6081bfa704e3e2aa8b2fe99a52cdb5fd194619846).

### P4: viewer smoke test and CLI parity (C4)

Viewer smoke test: `scripts/viewer_smoke_test.py`, run against the local viewer served over HTTP on 127.0.0.1 with the demo outputs in `viewer/output/`. Results in `docs/viewer-proof/viewer_smoke.json`, screenshots in `docs/viewer-proof/`.

- Tilt left (tiltX -0.8) versus tilt right (tiltX +0.8): full-page mean absolute difference 14.0349, canvas-region mean absolute difference 20.3176. Parallax present.
- Motion frame time 0 versus time 0.5: full-page mean absolute difference 2.2253, canvas-region mean absolute difference 3.2241. Motion present.
- The viewer was opened as a user would: the heading, form, prompt field pre-filled with the example prompt, blue Create button, and 800x800 canvas all render, and the canvas shows the generated pyramid scene with the tilt applied (see `docs/viewer-proof/tilt_left.png`).
- Network check: the local test server log (`docs/viewer-proof/server.log`) shows only same-origin requests for index.html and the three local output PNGs, plus the browser's automatic favicon request to the same local server (404). No request leaves the machine; no request goes to SunSiteVR.com or any other endpoint. Code inspection confirms the same: the page's only fetches are same-directory loads of output/rgb.png, output/depth.png, and output/flow.png, and the file pickers read local files.
- CLI parity: identical output bytes for the same prompt and seed (see P3).

### P5: comparison claim (C5)

No proof exists and none is specified for v1. C5 stays UNPROVEN and no comparison appears in this repo.

### P6: generation-time measurement (C6)

Generation time on CPU at the recorded demo config: 1.0 seconds per image (forward pass only, seed 42, 64x64). Training took 835.7 seconds for 20 epochs on CPU. No real-time claim is made; C6 stays UNPROVEN.

### P7: language claim (C7)

No proof exists and none is specified for v1. C7 stays UNPROVEN. English prompts only.

## Open questions carried forward

1. Repo home: Frozen-In-Flames/6d-image-generator. Created and published as v1.0.0 by this build.
2. 6D definition: six per-pixel channels (RGB plus depth plus flow u and v). Confirmed: the README defines it exactly this way in its first paragraph and never claims volumetric capture.
3. Training data: seeded synthetic procedural dataset as the default, with a user-supplied local folder as an option. Confirmed: no ImageNet download exists anywhere in the v1 code path (verified by searching the code for ImageNet, ImageFolder, and download calls; none exist).
4. Text conditioning design: small text encoder (embedding plus Transformer encoder at d_model 128) with cross-attention into the generator, plus an InfoNCE text-image matching loss. Confirmed and recorded above, with the reason (the printed Transformer code cannot run as written).
5. Demo resolution: the recorded demo run trains at 64x64 for 20 epochs so it finishes in minutes on CPU (835.7 seconds of training, 1.0 second to generate). The reduction is recorded in the run log. The full 256x256 100-epoch run is a documented longer run, not run here.
6. License: Apache-2.0, per the program norm. The article says licensing is available through Aries Hilton; the article's licensing line is recorded verbatim in the README.
7. SunSiteVR endpoint: the article's front end posts to https://SunSiteVR.com/create-6d-image. Confirmed: no such call, and no call to any SunSiteVR endpoint, exists in the v1 code (verified by searching the code for SunSiteVR.com, fetch, and http calls; the only fetch-like loads are same-directory local PNG loads in the viewer). The README states the build is local only.
8. SunSiteVR credit wording: the README records the article's statements (front end in use at SunSiteVR, licensing and demo contact via SunSiteVR.com) and states SunSiteVR LLC is not the owner, publisher, or operator of the build. Confirmed.
9. Comparison claims: no comparison with other named image generators appears in v1 copy. Confirmed by searching the repo for the names; C5 stays UNPROVEN.
10. Real-time and any-language claims: C6 and C7 stay UNPROVEN in v1. Both are v2 directions at most, each with its own proof spec, and neither is claimed in v1 copy.
11. Example images and comments: NOT recoverable. Checked Dec 6, 2026: the full live article page was read (all 1062 lines of the fetched page text). The line "Here are some examples of 6D images I have created" is followed by prose only; no example image is present in the fetched page text, and no comment thread is present either, so the noted comparison in the comments could not be verified. A web search for the article plus the comparison found nothing about it. The build stands on the article body alone.
12. Depth and flow supervision: the depth and flow heads train on procedural ground truth from the synthetic generator. Confirmed: the demo run records depth mean absolute error (0.1409, baseline 0.2183) and flow endpoint error (0.0821 global, 0.1328 on moving pixels against a 0.1707 zero-flow baseline), so the 6D claim carries measurements, not only a shape check.

## Licensing line, verbatim from the article

"Those that seek to leverage my software can request licensing or a demo through my website at SunSiteVR.com"

## Release notes (what is new and why it was added)

v1.0.0 is the first release. What is new: a local text-to-image pipeline that turns an English text prompt into a six-channel image (RGB plus depth plus two motion-flow channels), with a clean PyTorch reimplementation of the article's three-stage VAE, GAN, and Transformer design; a seeded synthetic procedural dataset with exact depth and flow ground truth; a CLI (train, generate, view-prep, demo, controls); a local static viewer with depth parallax and motion playback; unit tests; and this build report with measured proofs. Why it was added: the article describes the design but its printed code cannot run as printed, so the build ships the best faithful version of what the article describes, with every correction recorded, so the design is usable, testable, and reproducible instead of only described.
