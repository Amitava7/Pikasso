# Pikasso: on-device face anonymiser for Android

Pikasso gives every face in a photo a realistic new identity, entirely on the
phone. The new face keeps the pose, expression, lighting, skin tone, age and
gender, and the person's own beard and glasses, but ArcFace no longer matches
it to the original person. Gender is never changed: a candidate face that reads
as the other gender is rejected, never used. Every face is checked after
rendering. If no candidate is unrecognisable while keeping those traits, the
face is blurred and flagged in the UI. A recognisable face is never output
silently.

The target device is the Galaxy S24 Ultra: Snapdragon 8 Gen 3 (Hexagon NPU,
Adreno 750) and 12 GB of RAM. The app runs on any arm64 or x86_64 device with
Android 14 or newer. App size and compute cost were not constraints.

```
app/    Android app (Jetpack Compose, WorkManager): screens, model manager, batch jobs, hardware selection
core/   the whole pipeline in plain Kotlin/JVM: runs and is tested on a desktop JVM with the real models
tools/  test-set builder, APK privacy check, emulator smoke test, reference comparison
```

## Privacy

* **Everything runs on the device.** There are no analytics, crash reporters,
  ads or cloud calls. The network is used only to download the models once on
  first launch. Downloads use HTTPS only, send a generic User-Agent and resume
  after interruption. Instead of downloading, you can load the models from a
  local folder. After setup the app needs no network.
* **Third-party telemetry is removed, not just turned off.** Two libraries
  phone home by default, so both are disabled at build time:
  * ONNX Runtime's Android AAR registers a `TelemetryInitializer` content
    provider. At launch it starts a 1DS telemetry client that reads
    `ANDROID_ID`. The manifest removes the provider, and the app also calls
    `OrtEnvironment.setTelemetry(false)`.
  * MediaPipe Tasks uploads usage logs to Google (Clearcut, through
    `com.google.android.datatransport`). That library is excluded from the
    build and replaced by no-op stubs (`app/src/main/java/com/google/android/datatransport`).
  * `tools/check_apk_privacy.sh` fails the build if any telemetry entry point
    comes back. CI runs it on every APK.
* **Saved images carry no metadata.** EXIF, GPS, XMP, IPTC, maker notes,
  timestamps, comments and PNG/WebP text chunks are all removed.
  `MetadataStripper` then re-checks the encoded bytes before anything is
  written. The ICC colour profile is the only block kept. Files are saved as
  `Pictures/Pikasso/Pikasso_<random>.jpg`.
* **App data stays local.** Backups and device transfer are disabled
  (`allowBackup=false` plus data-extraction rules). Photos to process are
  copied into app-private storage, and finished jobs are deleted after three
  days or at any time from Settings. Presets store only the *new* identity's
  embedding, never the original person's.
* The emulator smoke test checks that the app has no open sockets after launch.

## The pipeline

Every stage sits behind an interface (`core/src/main/kotlin/com/pikasso/core`),
and `PipelineFactory` wires in the default implementations.

| Stage | Interface | Default implementation |
|---|---|---|
| Detect | `FaceDetector` | SCRFD-10G with keypoints. Extra passes at 90°, 180° and 270° catch any roll, and tiling catches faces down to about 40 px. On Android, MediaPipe Face Landmarker (478 3D landmarks) is merged in for faces SCRFD misses. |
| Pose | `PoseEstimator` | InsightFace 1k3d68: 68 3D landmarks, then yaw/pitch/roll. The face is worked on upright: roll is corrected before rendering and turned back when pasting. Falls back to a keypoint estimate. |
| Identity | `FaceEmbedder` | ArcFace w600k_r50, 512-d, L2-normalised |
| New identity | `IdentityMixer`, `DonorBank` | Rotates the embedding by θ ("How different", 0–90°) toward a seeded direction, then re-orthogonalises and normalises. The directions are synthetic people (see "Donor bank" below) of the face's gender, skin tone and age. Each candidate is rendered, composited and measured before it is accepted (see "Choosing the new face"). Deterministic for a given seed. |
| Render | `FaceRenderer` via `RendererRouter` | InSwapper-128 for \|yaw\| ≤ 60°. The router sends profiles and steep pitch to the profile renderer (see below) when it is installed. |
| Restore | `FaceRestorer` | CodeFormer (fidelity slider), GFPGAN 1.4 or GPEN-BFR-512, run at 512 px in FFHQ alignment and blended by the strength slider |
| Composite | `FaceMasker`, `GlassesFrames`, `FacialHair`, `Compositor` | The mask comes from BiSeNet face parsing (keeps hair, ears and neck original) cut by XSeg occlusion (hands, masks, objects), then feathered. The original glasses frames and the original beard are cut out of it, so they stay on the new face (below). Then: LAB colour transfer measured on skin (not beard), defocus matching, and film grain matched to the photo's own noise. Only the face rectangle is pasted back, at full resolution, so 200 MP photos work without loading a second copy. |
| Verify | `IdentityVerifier` | Re-detects each face and measures ArcFace cosine to the original, both at the re-detected and the original landmarks; the higher value is used. Below 0.25 is "not matched", 0.25–0.40 "borderline", above 0.40 "recognisable". |

**Choosing the new face.** Candidates are rendered in up to three rounds of
six. Each round turns a few degrees further from the original (θ, θ+6°,
θ+12°, at most 96°) and moves on through the donors. Every candidate is
restored, composited and then checked, the same way the finished photo would
be:

* **gender**: genderage (averaged over twelve crops and their mirror images)
  must read the same gender as the original, with a margin. When the original
  itself reads as unsure (neither gender above 75 %, and no unmistakable
  beard), donors of both genders are tried and the new face must read about
  as unsure, so a misread face is not pushed into the other gender;
* **skin tone**: before colour transfer, the new face's skin must be close to
  the original's;
* **beard**: the moustache, chin and jaw must not gain or lose facial hair
  against the original;
* **age**, with "Keep age": within 6 years;
* **similarity**: ArcFace cosine to the original.

The first candidate that keeps every trait and scores below 0.25 wins. Failing
that, the best one that keeps every trait and scores below 0.30 is used. If the
finished photo still scores 0.25 or more after re-detection, the search goes on
to the next rounds. A face for which no candidate keeps its gender, or which
still scores 0.30 or more, is blurred and flagged. With a locked preset
identity, the locked target is pushed away from this particular face instead;
a face of the other gender than the locked fake gets a fake of its own. Blurs
are painted last, from the photo as already painted, so a blur next to a
rendered face never brings back that face's original pixels.

**Glasses.** Face parsing labels glasses as one filled blob: frames, lenses
and the eyes behind them alike. `GlassesFrames` finds the frames inside it
(thin dark or bright lines, by a morphological top-hat, plus anything far from
the skin colour near the blob's outline), and the original frames are kept over
the new face. The lenses show the new eyes. Sunglasses are kept whole.

**Beards.** Parsing labels a thick beard partly as hair, which the paste mask
never covers, and stubble or a short beard as skin, which a swap would paint
over. `FacialHair` finds the beard in the moustache, chin and jaw (texture and
colour against the cheeks) and the original beard is put back over the new
face. A bearded face is therefore rotated toward clean-shaven donors: a donor's
own beard would only draw stubble shadows of another colour around the
original one.

**Donor bank.** A random direction in ArcFace space carries no gender, age or
ethnicity. Rotating 80° toward one shrinks those parts of the original
embedding to cos 80° = 17 %, and InSwapper fills the gap with its own average
face: a bearded man could come out as a woman, a child or someone of another
ethnicity. Instead the new identity is rotated toward synthetic people of the
same gender, skin tone and age. `core/src/main/resources/.../donors.bin` holds
the ArcFace embeddings of 108 portraits of people who do not exist (men
clean-shaven and bearded, and women), rendered by `tools/make_donor_bank.py`
with Stable Diffusion 1.5 across seven ethnicities and five ages. Only the vectors ship, not
the pictures. Strangers are all about equally far apart in ArcFace space, so
donors are matched on measured skin tone and age, not on the embedding.

**Identity modes.** "Same fake person in every photo" locks the target
embedding into the preset, so a face in another photo, at another angle, gets
the same fake identity. "Each person gets their own fake" derives a new
identity per face from the same angle-and-seed recipe; two people in one photo
never share a donor.

**Change levels.** "How much to change" sets how far the search goes:

| Level | Default θ | Aims below | Blurs above | Meant for |
|---|---|---|---|---|
| Light | 54° | 0.68 | 0.80 | "Me, but a little different": same age, skin, beard and look, different eyes, brows, nose and mouth. Face-recognition software usually still matches. |
| Medium | 65° | 0.38 | 0.45 | A different person to most people; software may still match. |
| Strong | 80° | 0.25 | 0.30 | Not matched by face-recognition software (the default). |

Light always keeps the person's own beard and never draws a new one.

**The chosen face.** New presets start from one pinned look (`AnonymizeSettings.pickedLook`):
Light, "Only my face", and a fixed blend of two people from the donor bank. With
Light and "Only my face" there is no search: the pinned face is rendered once
and used, the same in every photo, and never replaced by another candidate or
blurred. Its similarity score is still measured and shown. "Try another face"
leaves the pinned look; "Back to your chosen face" returns to it.

**Fine detail.** CodeFormer settles who the new face is but leaves brows,
nostrils and lips smooth. Once a face is chosen, GPEN-BFR-1024 goes over it and
redraws brow hairs, lashes, nostril edges and lip creases at twice the size.
Only its detail is used, so the tone stays matched to the photo.

**Skin texture.** Swapping and restoring smooth skin. `SkinTexture` grows
ordinary skin over the new face at the photo's full resolution: pores and fine
relief shaded by the photo's light, uneven pigment, and lip creases, sized in
millimetres. Nothing is copied from the original skin, so marks and moles do
not carry over; only its amount of detail is measured, so the new skin is as
sharp or soft as the photo. Both have a slider under Realism.

**Only my face.** With "Only my face", the preset remembers the largest face in
the setup photo (its ArcFace embedding, stored in the preset). In a batch, only
faces that match it (similarity ≥ 0.40) are changed; everyone else is left as
they are.

### Profile renderer (optional)

InSwapper was trained mostly on frontal and three-quarter faces. Past about
70° of yaw it can draw features in the wrong place, for example a second mouth
on the cheek. Verification still catches identity leaks there, but the result
can look wrong. The profile path is diffusion inpainting of the face region
only: Stable Diffusion 1.5 inpainting with IP-Adapter-FaceID, which takes the
new ArcFace identity, and LCM-LoRA for a few-step schedule. Its ONNX files have
no public download. `tools/export_profile_models.py` builds them on a computer,
and the app loads them from a folder ("Models", then "Load from a folder").
The prompt names the gender the pipeline decided on and the beard. Glasses
frames, hair and ears are left out of the inpainted area, so they stay
original. When face parsing misses much of a face in profile, the landmark
outline of the face is inpainted instead. A beard is redrawn rather than kept:
in profile it is so much of what shows that keeping it would keep the face
recognisable. Without these files, profiles go through InSwapper plus
verification and blur.

## Hardware selection (Galaxy S24 Ultra)

The app picks an execution provider separately for each model. It tries, in
order:

1. QNN HTP (Hexagon NPU, fp16, burst mode). `qnn` flavour only.
2. NNAPI fp16, without CPU fallback.
3. WebGPU (Adreno).
4. NNAPI fp32.
5. XNNPACK.
6. CPU.

Each candidate must reproduce the CPU reference on deterministic inputs
(cosine ≥ 0.995, relative error ≤ 5%) and run at least 10% faster than the CPU,
or it is rejected. The decisions are cached per model file and app version.
Settings shows which backend each model uses, offers "CPU only", and has a
re-check button.

There are two product flavours:

* `standard`: `onnxruntime-android`, for arm64-v8a and x86_64.
* `qnn`: `onnxruntime-android-qnn`, which adds the Qualcomm HTP backend
  (arm64-v8a). Use this one on the S24 Ultra.

## Models

Downloaded on first launch, or copied from a folder you pick. "Required" means
the app will not process photos without the model. Hashes and exact sizes are
in `ModelCatalog.kt`, and every download is SHA-256 checked.

| File | Role | Size | Source | Licence |
|---|---|---|---|---|
| det_10g.onnx | detector (SCRFD-10G) | 17 MB | InsightFace `buffalo_l.zip` (GitHub release v0.7) | InsightFace models: non-commercial research only |
| w600k_r50.onnx | ArcFace identity | 174 MB | `buffalo_l.zip` | non-commercial research only |
| genderage.onnx | gender and age | 1.3 MB | `buffalo_l.zip` | non-commercial research only |
| 1k3d68.onnx | 3D landmarks, pose | 144 MB | `buffalo_l.zip` | non-commercial research only |
| inswapper_128.onnx | face swapper | 555 MB | InsightFace inswapper_128, FaceFusion mirror on Hugging Face | **non-commercial research only** |
| codeformer.onnx | restorer (default) | 377 MB | CodeFormer, FaceFusion ONNX | **S-Lab License 1.0, non-commercial** |
| gfpgan_1.4.onnx | restorer (optional) | 340 MB | GFPGAN 1.4, FaceFusion ONNX | Apache-2.0 |
| gpen_bfr_1024.onnx | fine detail | 285 MB | GPEN-BFR-1024, FaceFusion ONNX | **non-commercial** |
| gpen_bfr_512.onnx | restorer (optional) | 284 MB | GPEN-BFR-512, FaceFusion ONNX | **non-commercial** |
| bisenet_resnet_34.onnx | face parsing | 94 MB | face-parsing.PyTorch, FaceFusion ONNX | MIT code; CelebAMask-HQ data is non-commercial |
| xseg_1.onnx | occlusion mask | 70 MB | FaceFusion | weights unlicensed; XSeg from DeepFaceLab (GPL-3.0) |
| face_landmarker.task | second detector (Android) | 3.8 MB | Google MediaPipe | Apache-2.0 |
| profile_*.onnx, profile_prompts.bin | profile renderer (optional) | 2.2 GB | built by `tools/export_profile_models.py` from SD 1.5 inpainting, IP-Adapter-FaceID and LCM-LoRA | SD 1.5: CreativeML OpenRAIL-M. LCM-LoRA: OpenRAIL++. IP-Adapter-FaceID: **non-commercial research only** |
| donors.bin (inside the app) | synthetic identities new faces are rotated toward | 0.2 MB | built by `tools/make_donor_bank.py`: SD 1.5 portraits of people who do not exist, embedded with w600k_r50 | portraits: CreativeML OpenRAIL-M outputs; embeddings made with the InsightFace model (non-commercial) |

**Because of the InsightFace, InSwapper, CodeFormer, GPEN and IP-Adapter-FaceID
licences, this app as configured is for non-commercial use only.** Pikasso's
own code carries no third-party restrictions. Commercial use would need other
models; the stage interfaces are there so you can swap them in.

## Building

Requirements: JDK 21 and the Android SDK with platform 36 (put `sdk.dir` in
`local.properties` or set `ANDROID_HOME`).

```bash
./gradlew :core:test                      # unit tests (plain JVM, no models needed)
./gradlew :app:assembleQnnDebug           # S24 Ultra build (Hexagon NPU)
./gradlew :app:assembleStandardDebug      # any arm64 / x86_64 device or emulator
./gradlew :app:assembleQnnRelease \
  -PreleaseStoreFile=/path/key.jks -PreleaseStorePassword=... \
  -PreleaseKeyAlias=... -PreleaseKeyPassword=...
tools/check_apk_privacy.sh app/build/outputs/apk/qnn/debug/app-qnn-debug.apk
```

CI (`.github/workflows/android.yml`) runs the unit tests and builds both
release flavours. It signs them with the `KEYSTORE_BASE64`, `KEY_ALIAS`,
`KEY_PASSWORD` and `STORE_PASSWORD` secrets, or with a throwaway key if those
are not set. It then runs the privacy check and an emulator smoke test, and
publishes APKs on `v*` tags. A manual run can also download the models and run
the end-to-end test set (described below).

The APKs are large (about 160 MB standard and 290 MB qnn) because they
contain ONNX Runtime, the QNN libraries and MediaPipe. The models are not
included.

## Using the app

1. **First run: models.** Download everything (about 2.3 GB, of which 1.7 GB is
   required; with progress, pause and resume, Wi-Fi recommended), or load from a folder holding the
   files above (or `buffalo_l.zip`).
2. **Set up a preset.** Pick one photo, then adjust:
   * "How different" (θ), and a seed with "🎲 Try another face".
   * "Keep age", and the identity mode. Gender, beard and glasses are always
     kept.
   * "How much to change": Light, Medium or Strong (see "Change levels").
   * Which faces: only my face (the largest face in the setup photo, matched
     in every batch photo), all, or the largest only.
   * Under "Realism": restorer, restore strength, fidelity, skin-tone match,
     mask size, edge softness, skin texture, fine detail and grain.

   The before/after slider re-renders when you release a control. Each face
   shows its similarity score and what it kept (gender, beard, glasses). "Save preset" stores the settings, the locked
   identity and a thumbnail. Presets can be renamed, deleted, exported and
   imported as JSON.
   Nothing runs until you press **Start**: the progress bar shows the
   current step (for each face, which candidate and whether it is drawing,
   restoring or checking) with a running clock, and **Stop** cancels. Settings
   changes mark the preview out of date until you press **Run again**. The
   preview keeps running through rotation and other configuration changes.
3. **Anonymise.** Choose a preset and pick up to 100 photos, or share photos
   to Pikasso from any app. The batch runs as a foreground job with a progress
   notification. Results show in a grid with a score per face. Flagged faces
   are marked. Photos are saved to `Pictures/Pikasso`, and "Share all" sends
   them on.
4. **Settings.** Model manager, backend choice, output format (JPEG, PNG or
   WebP) and quality, an optional size cap, and the default preset that
   photos shared to the app use automatically.

## Diagnostics

The setup screen, the Anonymise screen and Settings show a live log: every
model load and hardware test with its timing, the faces found and what each
must keep, every candidate face with its similarity, checks and timings,
memory, and any error or crash. It holds no photos, faces or identities. Use
**Save log**, **Share** or **Copy** to send it when something goes wrong. It
is kept in the app's storage (up to 4 MB) and survives crashes.

A hardware backend is recorded as "did not finish" before it is tested, so one
that crashes or hangs while compiling a model is skipped from then on.
Settings > Processing hardware can force CPU only.

## Keeping models across installs

Models live in the app's private storage: installing a new build *over* the
old one keeps them, uninstalling removes them. CI signs with the keystore in
the repository secrets `KEYSTORE_BASE64`, `KEY_ALIAS`, `KEY_PASSWORD` and
`STORE_PASSWORD`; without them every build gets a throwaway key, Android
refuses to update one build with another, and each new build must be
installed after uninstalling the old one. With the secrets set, builds update
in place. **Back up models to a folder** (Models screen) copies them to shared
storage, and **Load from a folder** restores them after a reinstall without a
download.

## Tests

### Unit tests

Run them with `./gradlew :core:test`: 90 tests, no models needed. They cover:

* alignment and pose maths
* embedding rotation: angle, determinism, rotation toward a donor
* the donor bank: reading, gender never relaxed, skin tone and age ranking,
  seeded order, no twins in one photo, and that the bundled bank is usable
* glasses frames found and kept (and sunglasses kept whole) without the eyes,
  beard detection and its mask, skin tone measurement
* preset serialisation, which is bit-exact for embeddings, and old presets'
  "Keep gender & age" read as "Keep age"
* EXIF, XMP and text-chunk stripping on real JPEG, PNG and WebP structures
* the compositor's seams, colour transfer, grain calibration and blur layering
* resumable downloads against a local HTTP server
* tile-backed overlay images for very large photos
* reading initialisers out of ONNX files (the InSwapper embedding map)
* the profile renderer's LCM sampler against diffusers, its prompt bank and
  the landmark outline it always regenerates

### End-to-end test set

```bash
python3 tools/fetch_testset.py                         # 33 Unsplash photos + 8 derived cases -> testset/
./gradlew :core:fetchModels -Pmodels=/path/models      # add -Pall for the optional models
./gradlew :core:testSet -Pmodels=/path/models -Ptestset=testset [-Ponly=profile,group]
```

This writes the anonymised images, side-by-side comparisons and 100% face
crops, and `testset/out/report.md` with one row per face. The set covers:
frontal, three-quarter, full profile, looking up and down, roll of ±45°, 90°
and 180°, glasses and sunglasses, beards, hands, masks, low light, tiny faces,
groups and crowds, and two animals.

Every photo is under the Unsplash License, and the manifest credits each
photographer. The photos are not committed.

The pass rule is the one from the brief: every detected face scores below 0.30,
or it was blurred and flagged.

Results of the last full run on a desktop CPU (4 cores), default settings,
seed 1, with the profile renderer installed. (Skin tone was then still measured
as the median of all skin; it is now measured on the lit skin, which shadows no
longer drag darker. Spot checks afterwards on the bearded and glasses photos
gave the same outcomes, with complexions closer to the originals.)

| Category | Faces | Rendered | Blurred and flagged | Similarity of rendered faces |
|---|---|---|---|---|
| frontal, three-quarter, beard, looking up/down, hands, masks | 24 | 23 | 1 | 0.00–0.27 |
| roll ±45°, 90°, 180° | 8 | 8 | 0 | 0.13–0.25 |
| low light | 13 | 9 | 4 | 0.01–0.24 |
| full profile | 4 | 3 | 1 | 0.23–0.25 |
| groups and crowds | 33 | 14 | 19 | 0.04–0.26 |
| tiny faces | 8 | 3 | 5 | 0.18–0.29 |
| 24 MP original | 1 | 1 | 0 | 0.19 |
| animals | 1 false detection | 1 | 0 | 0.06 |

That is 92 faces, no failures, and 30 faces blurred and flagged: 24 still
resembled the original after every candidate, and 6 had no candidate that kept
their gender. 20 of the blurred faces are smaller than 150 px; most of the rest
are turned away, out of focus or covered.

What the rendered faces kept:

* **Gender.** No man came out as a woman, and every bearded man stayed a
  bearded man. Three women came out male: genderage reads all three as men
  with confidence (a black-and-white portrait, a woman with glasses looking
  down, and a face almost hidden by an arm), so the pipeline faithfully kept
  the wrong gender. Women it reads correctly, or reads as unsure, stayed women.
* **Beards.** 18 rendered faces had a beard. 14 got their own beard back over
  the new face; the 4 that went through the profile renderer had it redrawn.
* **Glasses.** All 15 rendered faces with glasses kept their original frames.
* **Age.** 55 of 62 within 6 years.

**Same fake person.** A preset locked from the bearded man in
`frontal_P7ASbD` was applied to the main face of ten other photos. On the
seven men, the result's ArcFace similarity to the locked fake was 0.69–0.91 (the
same fake person, at every angle), and 0.04–0.19 to each original. The three
women got fakes of their own, because a male fake is never put on a woman; the
woman genderage misreads as a man (see above) got the locked fake.

A portrait takes 20–100 s on 4 desktop cores (each candidate is restored and
measured before it is accepted), a profile through the diffusion renderer up
to 7 minutes, and a crowd of 11 faces about 12 minutes. On the S24 Ultra the
NPU and GPU backends should be much faster.

## Known limitations

* **Full profiles** without the profile renderer can show InSwapper artefacts
  beyond about 70° of yaw, even when verification passes.
* **Small, blurry or turned-away faces in crowds** often end up blurred.
  ArcFace is unreliable on them: two different blurry faces score as similar,
  so they cannot be shown to be anonymous. Blur is the safe answer, and it is
  flagged.
* **Ethnicity.** Donors are matched on the lit skin tone, so the new face has
  a similar complexion, but there is no ethnicity classifier: a white European
  face can be given an East Asian donor of similar skin tone. In "same fake
  person" mode you choose the fake once in setup ("🎲 Try another face") and
  it is reused everywhere.
* **Gender misreads.** Gender comes from InsightFace genderage, averaged over
  twelve crops. Unsure readings are handled by keeping the new face as unsure,
  but genderage still reads some women as men with confidence (black-and-white
  photos, glasses, profiles), and then the new face is male. Bearded men, the
  case this app is tuned for, are read reliably.
* **Smoke and haze** in front of a face are not treated as occlusion; the new
  face is drawn clear.
* **Faces almost hidden** (an arm across all but one eye) can be redrawn
  poorly, though never left recognisable.
* **Beards in profile** are redrawn by the profile renderer, not kept, and can
  come out a different colour from the original beard and sideburns. A faint
  speckled fringe can show along the new profile line.
* **Expression.** InSwapper sometimes opens a closed mouth or thins a
  moustache.
* **Device testing.** Not yet run on a physical S24 Ultra. Every accelerated
  backend proves itself against the CPU at runtime before it is used, so a bad
  NPU or GPU result falls back rather than corrupting output.
