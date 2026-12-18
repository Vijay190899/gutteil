# Runbook: capturing your own parts

`gutteil capture` photographs parts for a Gutteil data set and `gutteil own-split` turns the
captures into fit, calibration and test sets. This runbook covers the set-up, the counts you
need, a capture session and the split. The design and its alternatives are in
[ADR-0020](../adr/0020-own-part-capture-and-split.md).

> [!IMPORTANT]
> The tool is tested in CI with fake camera sources (an image folder, a video file and a fake
> device that accepts or refuses camera settings). The live webcam path and the preview window
> have **not yet been run on real camera hardware**. Which camera settings can be locked
> depends on the camera, the driver and the operating system. The tool reports what it
> managed to lock; it does not claim it worked.

## 1. Set-up

The aim is that good parts look the same on every frame, apart from the part itself. Every
change of light, angle or background moves the good-part scores, and the false-reject
guarantee only holds while the calibration images look like the parts on the line
([ADR-0005](../adr/0005-split-conformal-threshold.md)).

| What | How | Why |
|---|---|---|
| **Fixed top-down mount** | Camera on a copy stand, an arm or a tripod with a horizontal bar, lens pointing straight down, 25–40 cm above the table. Tape the mount down. | A moving camera changes scale and perspective between frames. |
| **Matte, contrasting background** | Matte card or felt in a colour the part does not have: dark grey or black for bright metal, light grey for dark plastic. No glossy paper, no wood grain. | Reflections and texture in the background become false "defects". |
| **Diffuse light** | Two lamps at about 45° on opposite sides, or an LED panel, each through a diffuser (baking paper works). Blinds closed; no daylight on the table. | Hard light makes glare and shadows that change with the part's position; daylight drifts during the day. |
| **Locked exposure, white balance and focus** | The tool tries to lock them after the camera has settled (see section 3). If the camera refuses, keep the light constant and watch the band warning. | Automatic exposure re-adjusts to each part, so a dark defect brightens the whole image. |
| **Placement area** | Mark the corners of the on-screen rectangle on the background with tape. | Parts land in roughly the same place, as on a fixture. |

## 2. Install and first start

```bash
uv sync                      # includes the "station" group with OpenCV (GUI build)
uv run gutteil capture --part bracket --camera 0 --size 1280x720
```

- `--part` names the part: lower-case letters, digits, `_` and `-`.
- `--camera` picks the camera: `0` is usually the built-in one; an external USB webcam is often
  `1`. An iPhone used as a Continuity Camera can also appear as a camera on macOS.
- `--size` is a request; the camera may deliver another size. The size actually used is in the
  log.
- Without a camera, `--source <folder or video file>` replays images for a dry run.

**macOS camera permission.** The first run makes macOS ask whether your terminal app (Terminal,
iTerm2 or VS Code) may use the camera. Allow it. If you denied it, or the command fails with
"camera 0 could not be opened", open *System Settings → Privacy & Security → Camera*, switch on
the terminal app, quit the app completely and start the command again. On a headless machine
the station group can be left out with `uv sync --no-group station`.

## 3. A capture session

1. **Settling (30 frames, about one second).** Put a good part in the rectangle. Automatic
   exposure, white balance and focus adjust to it.
2. **Locking.** The tool switches the automatic controls off at their settled values and prints
   a table of what the camera accepted:

   ```text
   control                        requested   set()   read back  accepted
   auto_exposure_off                   0.25      no           0  no
   ```

   `accepted` means the camera took the call and reports the requested value back. On macOS
   most built-in cameras accept none of these through OpenCV; most UVC webcams on Linux accept
   all of them. The same table is in the `session_start` line of the log.
3. **Band (10 frames).** The median brightness and sharpness inside the rectangle set the band:
   brightness ± 15 grey levels, sharpness within a factor of 1.5. Outside the band the
   rectangle turns orange and a warning names the problem: *too dark*, *too bright*, *blurred*
   or *sharpness jump*. Glare shows when 1 % or more of the pixels are clipped. Press `b` to
   measure the band again, for example after moving a lamp on purpose.
4. **Capturing.**

| Key | Action |
|---|---|
| `g` | class = good |
| `d` | class = defect; type the defect type in the window (letters, digits, `_`, `-`), Enter to confirm, Esc to cancel; Enter alone reuses the last type |
| space | save the current frame |
| `u` | undo the last save of this session (the file is deleted; the log records the undo) |
| `b` | measure the band again |
| `q` | quit |

**Move the part between saves.** Take the part out and put it back, turn it a little, or take
the next part. Frames of one placement are near-duplicates; the tool says "part not moved
since the last save" when the rectangle barely changed, and `own-split` keeps all frames of
one placement in the same split. Use as many different physical parts as you have. Saves
outside the band are kept but flagged (`in_band: false` in the log); retake them if you can.

The counter at the top shows the images on disk against the targets
(`--target-good`, `--target-defect`). A later session for the same part continues the count.

## 4. How many images

`gutteil own-split` puts every defective image in the test set, holds out `--test-good` good
images (50 by default) for testing, uses `max(⌈0.2 n⌉, required)` of the remaining good
images for calibration and fits the model on the rest.

| | α = 1 % | α = 5 % |
|---|---|---|
| Calibration images, **required** | **100** | **20** |
| Calibration images with the recommended counts (20 % rule) | 100 | 50 |
| Fit images, minimum / recommended | 10 / 200 | 10 / 200 |
| Good test images, recommended | 50 | 50 |
| Defective test images, recommended | 50 | 50 |
| **Good images to capture, recommended** | **350** | 300 |
| Good images, absolute minimum (with 50 test images) | 160 | 80 |

The calibration numbers are not a choice: split-conformal calibration certifies a
false-reject budget α only with n ≥ ⌈1/α⌉ − 1 held-out good images (99 for 1 %, 19 for 5 %),
and the policy adds one image of margin, as the VisA split does. With fewer, the threshold
cannot be certified and `own-split` stops with an error that says how many images are
missing. The calibration-conditional guarantee (the deployed threshold keeps FRR ≤ α with
probability 90 %) needs 230 calibration images at α = 1 % ([`gutteil.calibration`](../../src/gutteil/calibration.py)).

Test counts decide how precisely the rates can be measured: with 50 good test images, a 1 %
false-reject rate shows up as zero or one rejection; with 50 defective images a 95 % interval
for an escape rate near 50 % is about ± 14 points wide. Capture several defect types, each in
several places on the part.

## 5. Output

```text
data/own/<part>/
├── raw/
│   ├── good/<timestamp>.png
│   └── defect/<defect_type>/<timestamp>.png
├── capture_log.jsonl          # append-only: session_start, band_set, save, undo, session_end
└── splits/seed<seed>.json     # written by gutteil own-split
```

Frames are lossless PNG at the camera's resolution; nothing is cropped or resized at capture
time. Timestamps are UTC with microseconds. Each `save` line in the log holds the path, the
SHA-256 of the file, the class and defect type, the frame statistics (brightness, contrast,
sharpness, clipped share), the band warnings, the placement id, the camera settings read back
at that moment and the running count per class. `data/` is git-ignored: captures never go to
the repository.

## 6. Split

```bash
uv run gutteil own-split --part bracket             # α = 1 %, seed 0, 50 good test images
uv run gutteil own-split --part bracket --alpha 0.05 --test-good 20
```

The data contract checks, and stops on the first violation:

- only `raw/good/*.png` and `raw/defect/<type>/*.png` (hidden files such as `.DS_Store` are
  ignored);
- every file is a readable 8-bit RGB PNG, and all images of a part have one size;
- no two files have the same bytes;
- every file the log knows still has the SHA-256 the log recorded (a changed file stops the
  split); files the log does not know are accepted with a warning and treated as their own
  placement.

`splits/seed<seed>.json` lists the fit, calibration and test files with their hashes and
placements, the data fingerprint (SHA-256 over all paths and file hashes), the counts, the
budgets that can be certified, and warnings for every count below the recommendation.

## 7. If something goes wrong

| Symptom | Cause and fix |
|---|---|
| `camera 0 could not be opened` | Camera permission (section 2), another app is using the camera, or the wrong index: try `--camera 1`. |
| `the source stopped delivering frames` | The camera was unplugged or went to sleep. Start a new session; the count continues. |
| Constant *too dark* / *too bright* after a while | The light changed (a window, a lamp warming up). Fix the light, press `b`. |
| *sharpness jump* on every frame | The band was measured without a part in the rectangle. Place a good part, press `b`. |
| *part not moved since the last save* | Re-place the part before saving again, or undo with `u`. |
| `own-split`: `images of one part must share one size` | Two sessions used different `--size` values or cameras. Keep one; move the others out of `raw/`. |
