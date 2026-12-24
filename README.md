# greenhouse-person-detection

[![tests](https://github.com/sirSchrodinger/greenhouse-person-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/sirSchrodinger/greenhouse-person-detection/actions/workflows/ci.yml)

A greenhouse that nobody watches most of the time, a few cheap cameras, a small PC on site, and a phone
notification when someone walks in. This repo has the detector's training pipeline, the evaluation tools I
ended up trusting, and the parts of the live service that don't depend on our cameras.

The detector is a D-FINE-M model fine-tuned on our own footage without labelling boxes by hand: a
bigger model labels the archive, and my yes/no answers on frames correct it. On 2,490 frames I labelled, from
days that are not in training, the first version of it flagged 92.0 % of the frames with a person in them.
The stock YOLO11s it replaced flagged 53.8 %, at the same 3.7 % false alarms ([conditions](#results)).

![Three made-up scenes and what the service does with them: a bucket and a flash of light are ignored, a person gives one notification](docs/gate.png)

## Quick start

No GPU, no model, no footage needed. I ran it on Python 3.12:

```bash
git clone https://github.com/sirSchrodinger/greenhouse-person-detection.git && cd greenhouse-person-detection
pip install -r requirements.txt
python -m examples.quickstart
```

It takes a couple of seconds. It draws the scene in the picture above, runs it through the real service loop and
alarm rule, and saves the chart. The detector's scores are made up, because the trained weights aren't public.
Then it compares two made-up models the way I compare real ones, at equal false-positive rate.

## How it works

This is the second version. The first one (August 2026, YOLO11s plus a DINOv2 verifier) was replaced in
September.

1. **Teacher.** A large COCO model (D-FINE-X) runs once over the whole frame archive
   (`ghdet.detect_batch --coco`). 125,900 frames took 36 minutes on one GPU.
2. **Pseudo-labels and hard negatives** (`ghdet.dataset`). Confident teacher boxes become labels.
   Uncertain ones drop the frame instead of teaching it as empty. Boxes that keep coming back in the
   same place on many frames and several days (a bucket, a tarp, a parked car, the house) are
   treated as background, so the student learns those spots are not people. My own frame labels
   override the teacher, with a gate: if I said "no person" and the teacher is confident, the frame
   is dropped. I looked at those frames and they really are ambiguous; teaching them as empty made
   one model worse than the one before it.
3. **Split by time, not by frame.** Train, val and test are (day, 2-hour block) groups with a 5 minute
   guard band at every block edge. My first version split frame by frame and 48 % of the validation
   frames shared a scene with training.
4. **Student.** D-FINE-M fine-tuned on that split (`ghdet.train`). The two class rows (person,
   vehicle) start as copies of COCO's person and car rows. Exported to ONNX (`ghdet.export_onnx`).
5. **Serving** (`ghdet.serve`). The detector runs on every frame. A short temporal rule decides when
   a person actually arrived, and a failover controller decides whether the site PC or a standby
   machine serves.

## Results

All numbers are from my own measurement logs, on our footage. The evaluation sets are small and I
say below how small.

- **First student vs stock models, 21 Sep 2026.** 2,490 frames I labelled by hand: 964 with a person,
  1,526 empty. They are from 18 July to 12 August; training used 13 to 21 September, same cameras. Every
  model's threshold is set so that it flags 3.7 % of the empty frames:

  | model | frames with a person that it flagged | AUC |
  |---|---|---|
  | YOLO11s as downloaded (in production until then) | 53.8 % | 0.8594 |
  | D-FINE-M as downloaded (the student's starting point) | 73.8 % | 0.9224 |
  | D-FINE-X as downloaded (the teacher) | 79.9 % | 0.9404 |
  | first student | 92.0 % | 0.9751 |

  This counts frames, not people: a frame with three people and one box is a hit. None of the stock models had
  seen these cameras, so part of the gap is just that. I also picked the training epoch on these frames, which
  helps the student a little: epochs 1 to 5 all land between 91.0 and 92.4 %. The frames were queued by
  alarms, detections and labelling rounds, so they aren't a random sample of a day. This model was live for a
  week, until the second student replaced it on 28 September.

  Corrected on 24 December 2026: this table used to say 2,918 frames, 94.1 % for the student and 49.8 % for
  YOLO11s. Those were label cards. A frame with several detector boxes had been queued once per box, so some
  frames counted up to five times. Now every frame counts once.
- **Off-the-shelf models, 21 Sep 2026.** 600 frames on which the DVR's own person alarm fired. Share
  of frames where the model reported a person: D-FINE-X 61.5 %, D-FINE-M 61.2 %, RT-DETRv2-R18 49.0 %,
  YOLO11s (the model in production then) 33.3 %. These aren't recall numbers, but I checked 24 of the
  frames YOLO11s had "rejected" by eye, and all 24 had a real person in them.
- **Student vs student, 27 Sep 2026.** 518 hand-labelled frames (99 with a person, 419 without), scored
  by every model on the same backend:

  | model | AUC | recall at FP <= 2 % | recall at FP <= 5 % |
  |---|---|---|---|
  | first student (21 Sep) | 0.9762 | 83.8 % | 89.9 % |
  | second student, mean of 3 seeds | 0.9842 | 89.6 % | 93.3 % |

  The gain beat the spread between the three seeds on all four metrics (AUC +0.0079 against a seed
  spread of 0.0013), so the second student went into production on 28 Sep. The catch: those 99
  positives came from only 3 (day, block) groups. That set can't separate models that are close.
- **Things that did not help, 27-28 Sep.** Video pseudo-labels, track-level labels from my labelling
  app, and choosing "borderline" frames for labelling all landed at the same place (AUC around
  0.985-0.99, recall at 2 % FP around 90). Track labels gained +0.0042 AUC with a seed spread of
  0.0104, so: no gain. A bigger model (D-FINE-L) was worse than M on two of three seeds and fired on
  16-17 % of empty night (infrared) frames, against 2.5-10 % for M. I stopped changing models after
  that. The ceiling is the data, not the architecture.
- **Temporal gate, 26-28 Oct 2026.** I ran the detector on every frame of 10 recorded cases: real
  people stayed above 0.5 for 13-177 frames in a row; the false alarms of the old single-frame check
  (a glint, a bird, an animal) never got there. In four hours of live use the gate reported the first
  event of a visit a median 10 s earlier than the old path, ahead in 16 of 18 visits.
- **And the honest one.** An audit of 27-30 Oct: of the 19 phone notifications that came from this
  gate, 14 were correct. Almost all wrong ones were on one camera with a rope knot hanging in front
  of the lens, standing still and scoring 0.75-0.83. Those frames were labelled by vision model
  agents and I didn't check every one myself.

## Evaluation tools

These are in `ghdet/metrics.py` and `ghdet/evaluate.py`, and they are the part I'd reuse anywhere.

- **Recall at equal false-positive rate.** Every model gets its own threshold, the one that lets
  through 2 %, 5 % or 10 % of the empty frames. Comparing at a fixed 0.5 mostly compares
  calibration: two of my models looked -12 / +10 / +12 frames apart at 0.5 and +-2 at equal FP.
- **Seed-spread rule.** Three seeds per recipe. A recipe is better only if its mean gain is bigger
  than the spread between its own seeds. Once, with two seeds, a recipe looked promising and the
  third seed reversed it.
- **Paired flips.** Frames the new model fixes minus frames it breaks, at each model's own equal-FP
  threshold, pairing runs with the same seed.
- **Near-duplicate clusters.** A frame weighs 1/n of its cluster (camera, box position, box height).
  In one batch of 1000 labels, one crate in one corner was 242 frames.
- **Positive groups first.** Every report starts with the number of (day, block) groups that contain
  a positive. With three, don't rank models.
- **Equal-FP score map** (`ghdet/calibrate.py`). Maps a new model's score onto the old model's scale
  so that every threshold in the service keeps its false-positive rate; checked out of sample.

## Running it with your own data

You need frames, and a JSON-lines manifest with one line per frame:

```json
{"path": "cam1/2026-09-14/123456.jpg", "cam": "cam1", "day": "2026-09-14", "time": "2026-09-14T09:12:30", "trigger": "periodic"}
```

`trigger` is whatever your recorder calls it. Frames from a camera person alarm get a lower teacher
threshold if you pass their trigger value with `--alarm-trigger`.

```bash
pip install -r requirements-train.txt      # adds torch, transformers, pillow, onnx for steps 1-4

# 1. teacher over everything (GPU; with --device cpu it takes seconds per frame, fine for a small test)
python -m ghdet.detect_batch --coco --manifest frames.jsonl --root /data/frames --out teacher.jsonl

# 2. split, pseudo-labels, hard negatives (CPU, a few minutes)
python -m ghdet.dataset --teacher teacher.jsonl --labels my_labels.jsonl --out split/

# 3. train three seeds (GPU)
python -m ghdet.prepare_cache --data split/ --root /data/frames --cache /tmp/c640
for s in 0 1 2; do python -m ghdet.train --data split/ --root /data/frames --cache /tmp/c640 --out runs/s$s --seed $s; done

# 4. export and score your labelled evaluation frames
python -m ghdet.export_onnx --ckpt runs/s0/ep5 --out student_s0.onnx
python -m ghdet.detect_batch --two-class --model runs/s0/ep5 --manifest eval.jsonl --root /data/frames --out scores/s0.jsonl

# 5. compare
python -m ghdet.evaluate --labels eval_labels.jsonl --scores old=scores/old.jsonl s0=scores/s0.jsonl s1=scores/s1.jsonl s2=scores/s2.jsonl --compare old:s0,s1,s2

# 6. dry run of the service on a folder of frames (<dir>/<cam>/<unix_ms>.jpg)
python -m ghdet.serve.service --onnx student_s0.onnx --frames /data/replay --events /tmp/events --mode shadow
```

Labels (`--labels`, optional) are one line per frame: `{"path": ..., "label": "yes" | "many" | "no",
"cls": 0 (person) or 1 (vehicle), "box": [x1, y1, x2, y2] (optional)}`. `ghdet.dataset` prints how many
of your labels actually made it into training. Check that number; once a whole batch of 1000 labels
was silently being dropped.

Tests run on CPU and need no model or data:

```bash
python -m unittest discover -s tests -t .
```

## Limits

- Tuned for fixed, low cameras on one site. The clutter mining assumes the cameras don't move.
- Night (infrared) positives were close to zero in the 518-frame set that chose the second student, so I
  can't say how well that one finds people at night.
- That set is also small and comes from few days. See the 3-group remark above.
- `ghdet.serve` is a skeleton. The live versions talk to a specific DVR, a phone relay and an app;
  those adapters are not here. The failover controller here is the decision logic of the one I run,
  rewritten without our machines; it has unit tests, but this exact file has not run in production.
- `ghdet.dataset` and the metrics were checked against my original scripts on a synthetic archive
  (identical train/val/test output, identical AUC and equal-FP numbers). `train.py` and
  `detect_batch.py` were cleaned up from the scripts that trained the production models, but I
  haven't re-run a full training with this exact copy.

## Built with AI coding agents

I built this together with AI coding agents (Claude, by Anthropic), and I'm glad I did. Who did what:

- **Me:** the problem, the cameras and the site, the decisions (which model goes live, when to stop
  changing models, what counts as a false alarm), the frame and track labels, and checking results
  against what I saw on the cameras.
- **The agents:** most of the code, the measurement scripts and the long overnight runs. They also
  wrote the tests and ran review and mutation-test rounds on the failover controller and the
  recorder.
- At first I approved every live change myself. From the end of October I let the agents put
  changes live on their own when measurements could settle the question, always behind a kill switch
  and a rollback script; the rest stayed with me.
- Some early numbers were wrong and only got caught by a later check. The worst one said the old model had 82 % false positives; it was the model grading itself
  against its own threshold. The measurement habits above came out of mistakes like that.
- This repository was cut out of the working code and cleaned up by an agent in December 2026; I
  reviewed it before publishing. The working repo is private because it holds camera data, so the history here
  starts in December 2026.

## Not included, on purpose

- **No frames, video, labels or datasets.** The cameras film real people at a private place, and
  they never agreed to be in a dataset.
- **No model weights.** They were trained on that footage.
- **No service configuration.** No addresses, hosts, tunnels, tokens or notification setup.

The first version (August 2026, YOLO11s and a DINOv2 verifier) is not part of this history.

## License

MIT. The COCO checkpoints used as starting points (`ustc-community/dfine-*-coco`) are Apache-2.0;
the code uses Hugging Face `transformers` (Apache-2.0), PyTorch (BSD), ONNX Runtime (MIT) and
OpenCV (Apache-2.0). No Ultralytics code is used.
