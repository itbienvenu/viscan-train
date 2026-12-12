# VIScan training platform

A guide for trainers.

## What this is

We have a GPU server. You train models on it from your own PC.

You only write code. You do not log in to the server. You do not install CUDA.

```text
your PC  →  ai.viscan.site  →  GPU server runs your code  →  you download the results
```

Our goal: train a model that reads VIA photos (cervix after acetic acid) and says **VIA_POSITIVE**,
**VIA_NEGATIVE** or **INADEQUATE**. Later this model replaces OpenAI in the VIScan app.

## What you need

- Python 3.10 or newer on your PC
- Internet
- A token. Ask the team lead. Do not share it outside the team.

Website: **https://ai.viscan.site**

## Step 1: Install and log in

Do this one time.

```bash
pip install https://ai.viscan.site/sdk/viscan_train-0.1.0-py3-none-any.whl

viscan-train login --url https://ai.viscan.site --token vt_YOUR_TOKEN

viscan-train whoami      # shows your name: the token works
viscan-train datasets    # shows viscan-via:v1
```

The login is saved on your PC. You do not log in again.

## Step 2: Make your training folder

One folder = one experiment. Example:

```text
my-experiment/
  train.py           # your code (required)
  requirements.txt   # extra pip packages (optional)
```

A small `train.py` that works:

```python
import torch
from viscan_train import data_dir, output_dir, log

print("GPU:", torch.cuda.get_device_name(0))

# the dataset is here (read only)
data = data_dir()
print("files:", len(list(data.rglob("*.jpg"))))

model = torch.nn.Linear(16, 1).cuda()
opt = torch.optim.SGD(model.parameters(), lr=0.05)
x = torch.randn(1024, 16).cuda()
y = torch.randn(1024, 1).cuda()

for step in range(1, 201):
    loss = torch.nn.functional.mse_loss(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 10 == 0:
        log(step=step, loss=loss)   # shows as a chart on the website

# save everything you want to keep here
torch.save(model.state_dict(), output_dir() / "model.pt")
```

Three things to remember:

| In your code | What it is |
| --- | --- |
| `data_dir()` | the dataset folder (read only) |
| `output_dir()` | save your files here. Only this folder comes back to you. |
| `log(step=..., name=value)` | numbers to see as charts |

Already installed on the server: torch 2.7 (CUDA), transformers, peft, accelerate, datasets, bitsandbytes,
scikit-learn, pandas, matplotlib. Need more? Put it in `requirements.txt`:

```text
timm
albumentations
```

These are not uploaded: `.git`, virtual envs, `data`, `outputs`, `runs`, and weight files (`*.pt`, `*.bin`,
`*.safetensors`, `*.ckpt`). To skip more, add a `.viscanignore` file (same style as `.gitignore`). The folder
must be under 200 MB.

A ready example is in [`examples/hello-gpu`](examples/hello-gpu).

## Step 3: Run it

Go inside your folder and run:

```bash
cd my-experiment
viscan-train run train.py --dataset viscan-via --name "first try"
```

Your code is uploaded and starts on the GPU. The log shows in your terminal. Ctrl+C stops only the log, not
the job.

Send options to your script after `--`:

```bash
viscan-train run train.py --dataset viscan-via --name "lr test" -- --epochs 3 --lr 0.0001
```

Before `--` = options for the platform. After `--` = options for your `train.py`.

| Platform option | Meaning |
| --- | --- |
| `--dataset viscan-via` | attach the dataset |
| `--name "text"` | a label so you find your run |
| `--max-hours 10` | stop after 10 hours (default 6, max 48) |
| `--base-model NAME` | a Hugging Face model id, given to your code |
| `--env KEY=VALUE` | an environment variable for your code |
| `-d` | start and return, do not show the log |

Only one job runs at a time. If someone is training, your job waits in the queue and starts by itself.

## Step 4: Watch it

On the website: open https://ai.viscan.site, paste your token, click your job. You see the log, the charts
and the files.

Or in the terminal:

```bash
viscan-train jobs --mine        # your jobs and their ids
viscan-train status             # is the GPU busy? how many wait?
viscan-train logs JOB_ID -f     # follow the log
viscan-train metrics JOB_ID     # numbers from log()
viscan-train show JOB_ID        # details of one job
viscan-train cancel JOB_ID      # stop a job
```

## Step 5: Get your results

```bash
viscan-train download JOB_ID --to results/first-try
```

You get everything your code saved in `output_dir()`, plus `metrics.jsonl` (your `log()` numbers).
Without `--to`, files go to `runs/JOB_ID/`.

## The dataset: viscan-via

Use `--dataset viscan-via`. Inside your code it is at `data_dir()`.

```text
manifest.csv     # one row per image
malhari/...      # the images
```

`manifest.csv` columns: `path, modality, label, patient, sha256, notes`

| Label in file | Our class | Images |
| --- | --- | --- |
| ACETO_POSITIVE, CIN1, CIN2, CIN3 | VIA_POSITIVE | 329 |
| ACETO_NEGATIVE, TZ1, TZ2, TZ3 | VIA_NEGATIVE | 132 |
| IODINE, GREEN | INADEQUATE | 235 |

Read it like this:

```python
import csv
from PIL import Image
from viscan_train import data_dir

TO_CLASS = {
    "ACETO_POSITIVE": "VIA_POSITIVE", "CIN1": "VIA_POSITIVE", "CIN2": "VIA_POSITIVE", "CIN3": "VIA_POSITIVE",
    "ACETO_NEGATIVE": "VIA_NEGATIVE", "TZ1": "VIA_NEGATIVE", "TZ2": "VIA_NEGATIVE", "TZ3": "VIA_NEGATIVE",
    "IODINE": "INADEQUATE", "GREEN": "INADEQUATE",
}

root = data_dir()
rows = list(csv.DictReader(open(root / "manifest.csv")))
for row in rows[:3]:
    image = Image.open(root / row["path"]).convert("RGB")
    print(row["patient"], TO_CLASS[row["label"]], image.size)
```

**Split by patient, not by image.** One patient has many photos. If photos of the same patient are in train
and test, the score looks better than it is.

```python
import random
patients = sorted({r["patient"] for r in rows})
random.Random(7).shuffle(patients)
test_patients = set(patients[: len(patients) // 5])   # 20% for test
train = [r for r in rows if r["patient"] not in test_patients]
test = [r for r in rows if r["patient"] in test_patients]
```

Do not copy the images out of the server or into git.

## The starter script (SmolVLM)

We have a ready script that fine-tunes a small vision model (SmolVLM-256M) with LoRA. Start from it.

It is in [`examples/smolvlm-via`](examples/smolvlm-via). Copy that folder, then:

```bash
cd smolvlm-via

# quick test (few images, a few minutes)
viscan-train run train.py --dataset viscan-via --name "smoke" -- --max-train 40 --max-test 20 --epochs 1

# real run
viscan-train run train.py --dataset viscan-via --name "smolvlm e3" -- --epochs 3 --eval-before
```

Its options (after `--`):

| Option | Default | Meaning |
| --- | --- | --- |
| `--epochs` | 3 | passes over the training images |
| `--lr` | 0.0002 | learning rate |
| `--accum` | 8 | images per update step |
| `--lora-r` | 16 | LoRA size |
| `--image-size` | 512 | longest image side in pixels |
| `--test-share` | 0.2 | part of patients kept for test |
| `--seed` | 7 | change it to get another split |
| `--max-train` / `--max-test` | 0 (all) | use fewer images for quick tests |
| `--eval-before` | off | also score the model before training |
| `--merge` | off | also save a full merged model |
| `--base-model` | SmolVLM-256M | another Hugging Face model |

What you get back:

- `adapter/`: the trained LoRA weights
- `eval.json`: accuracy, and sensitivity per class
- `test_split.json`: which patients were in the test
- `merged/`: only with `--merge`

## Use another model

Yes, you can train any model you want.

**Any Hugging Face model** (Qwen, InternVL, and others):

```bash
viscan-train run train.py --dataset viscan-via --base-model Qwen/Qwen2-VL-2B-Instruct --name "qwen2b"
```

In your code:

```python
import os
from transformers import AutoModelForVision2Seq, AutoProcessor

name = os.environ["VISCAN_BASE_MODEL"]
processor = AutoProcessor.from_pretrained(name)
model = AutoModelForVision2Seq.from_pretrained(name, torch_dtype="auto").cuda()
```

The model downloads one time, then it is cached on the server.

**Any kind of model** (ResNet, YOLO, your own). Put the package in `requirements.txt`:

```python
# requirements.txt: timm
import timm
model = timm.create_model("resnet50", pretrained=True, num_classes=3).cuda()
```

**Continue from your last run.** Put your old weights in a folder in your code (rename it so it is not
skipped, or keep it small), or download it from Hugging Face in your code.

**The GPU has 4 GB only.** What fits:

| Model size | Works? |
| --- | --- |
| under 500M (SmolVLM-256M, ResNet) | yes |
| 1B to 2B | yes, with LoRA + 4-bit (bitsandbytes), batch size 1 |
| 7B and more | no |

Only public models for now. Do not put private tokens (like HF_TOKEN) in `--env`: other people can see job
settings. Ask the team lead if you need a private model.

## Use it from Python or a notebook

Same thing, from Python:

```python
from viscan_train import Client

client = Client()   # uses your saved login

job = client.run("train.py", "my-experiment",
                 dataset="viscan-via",
                 args=["--epochs", "3"],
                 name="from notebook")

job.stream_logs()          # print the log until it ends
print(job.status)          # succeeded / failed / cancelled
print(job.metrics()[-1])   # last logged numbers
job.download("results/notebook-run")
```

## What a good result is

Compare the `eval.json` files of your runs.

- Most important: **sensitivity for VIA_POSITIVE** (how many positives we catch). Missing a positive is the
  worst error. Aim for 0.90 or more.
- Then: overall accuracy.
- INADEQUATE photos must not be called positive or negative.
- Always compare on the same test patients (same `--seed`).

Write in the team chat: run name, job id, model, options, and the `eval.json` numbers.

## Rules

- Never put patient images in git or send them outside the server.
- Never commit tokens or weights to git.
- Use `--name` so others know what your run is.
- Test small first (`--max-train 40`), then run big.
- Cancel jobs you do not need. Others wait behind you.

## Limits

| Thing | Limit |
| --- | --- |
| GPU | 1 GPU, 4 GB (RTX 3050 Ti) |
| RAM for a job | 11 GB |
| Jobs at the same time | 1 (others wait) |
| Time per job | 6 hours default, 48 max |
| Code folder | 200 MB |

## Problems and fixes

| You see | Do this |
| --- | --- |
| 401 or "invalid token" | log in again with the right token |
| The folder is over 200 MB | add big files to `.viscanignore` |
| Job stays "queued" | another job is running. Check with `viscan-train status` |
| "CUDA out of memory" or OOM | smaller `--image-size`, batch size 1, a smaller model, or 4-bit |
| `ModuleNotFoundError` | add the package to `requirements.txt` |
| "timed_out" | use `--max-hours` with more hours |
| Your options go to the platform, not your script | put them after `--` |
| No files in download | save to `output_dir()`, not somewhere else |
| No charts | call `log(step=..., loss=...)` |

Still stuck? Send the job id to the team lead.

## Cheat sheet

```bash
# one time
pip install https://ai.viscan.site/sdk/viscan_train-0.1.0-py3-none-any.whl
viscan-train login --url https://ai.viscan.site --token vt_YOUR_TOKEN

# every run
cd my-experiment
viscan-train run train.py --dataset viscan-via --name "my run" -- --epochs 3

# check
viscan-train jobs --mine
viscan-train logs JOB_ID -f
viscan-train metrics JOB_ID

# finish
viscan-train download JOB_ID --to results/my-run
viscan-train cancel JOB_ID
```

## For the admin

Server setup, tokens, datasets, deploy, the API and tests: [docs/ADMIN.md](docs/ADMIN.md).
