# PC Building Specialist AI

My Self-Directed Passion Project (12th grade). It's an AI chatbot that helps you pick parts for a PC. Tell it your budget and what the PC is for, and it gives you a full parts list. Name some parts, and it tells you if they'll work together.

I built the AI myself, from scratch, in Python. No ChatGPT and no pretrained models. Since a model this small is going to mess up sometimes, there's also a checker that runs every build through 7 rules before you ever see it. The AI does the talking. The checker makes sure it's right.

**Made by:** Aedan Johnson
**Plan:** [`data/project-plan.pdf`](data/project-plan.pdf) · **Sources:** [`data/bibliography.md`](data/bibliography.md)

> Disclaimer: prices are from mid-2025, not live. They won't match what parts cost today. More on that in [Data and prices](#data-and-prices).

## Why I made this

I build PCs and run a homelab, so I'm usually the one people ask when they want a computer. The hard part for most people isn't the money, it's knowing what actually works together. One wrong socket or a case that's too small and the build is stuck.

I also want to go into cybersecurity, networking and artifical intelligence. Everybody uses AI chatbots now, but I wanted to know how one actually works, so I built one. The checker and the trick tests are my cybersecurity angle: I tried to break my own bot and made sure it couldn't be talked into a bad answer.

## Download

The easiest way: grab the latest [release](https://github.com/Aedan-Johnson/PC-Building-AI/releases/latest). There's a zip for Windows and one for macOS (Apple Silicon). Each has everything in it, including the trained AI, so you don't need Python or to train anything.

- **Windows:** unzip it, open the folder and double-click `PC-Building-AI.exe`. If SmartScreen pops up, click "More info" and then "Run anyway".
- **macOS:** unzip it. The app isn't signed by an Apple developer, so macOS blocks it the first time ("library load disallowed by system policy"). To fix that, open Terminal, type `xattr -dr com.apple.quarantine ` (with a space at the end), drag the unzipped folder into the Terminal window, and press Enter. Then double-click `PC-Building-AI` in the folder.

The app is the same terminal chat as running the code yourself. It's big (a few hundred MB) because PyTorch is packed inside.

## Run it from the code

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aedan-Johnson/PC-Building-AI.git
cd PC-Building-AI
python -m venv .venv
# Mac / Linux:  source .venv/bin/activate
# Windows:      .venv\Scripts\activate
pip install -r requirements.txt

python pc_ai.py
```

The repo comes with my trained model (`release/model.pt`), so it goes straight to the chat. If you delete that file, the first run makes whatever's missing (the practice chats, then a trained model) before opening the chat. Training takes about 40 minutes on my Mac. If you don't want to wait, hit Ctrl+C and it'll chat using the checked builder only.

```
You: i want a $50 pc for gaming
AI: not possible bro 😭🥀 For real though, that's too low, sorry. The cheapest working build I can put together is about $575.
```

It handles casual typing, remembers the conversation, and knows five uses: gaming, streaming, editing, school and office. Silly budgets get an honest answer, like the one above.

### With vs without a trained model

The app looks for a model in two places: `checkpoints/model.pt` (one you trained yourself) and then `release/model.pt` (the one that comes with the repo and the release downloads). If neither is there, it runs without one.

**Without a trained model** (you skipped training, or it hasn't run yet): the chat still works. When it starts it tells you there's no model yet. Every build comes from the rule based builder, which always passes the checker, so you still get good answers. The AI just isn't writing any of them.

**With a trained model** (the normal setup, or after `python pc_ai.py train`): when you ask for a build, the AI writes one first. If it passes all 7 checker rules, you see it, and the reply says the AI came up with it. If it fails any rule, you get the builder's build instead, so you never see a broken one.

Some answers come from the code either way, even with a trained model: builds around parts you asked for, compatibility checks, single part picks, and "what is a ___" questions. So the difference shows up in plain budget builds like `$1200 gaming pc`. Running `python pc_ai.py eval` with a model also shows how many of the AI's own builds passed the checker.

<details>
<summary><b>Stuff you can ask it</b></summary>

| Kind | Examples |
|---|---|
| Builds | `I have $1200 for a gaming PC`, `gaming pc 1.2k`, `i got 2 grand for a pc`, `pc for my grandma, 700` |
| Builds with parts you want | `$1500 gaming pc with a 9800x3d`, `$1300 build with an rtx 5070` |
| Follow-ups | `make it cheaper`, `upgrade it`, `what about $1500`, `make it for editing instead` |
| Single parts | `best gpu for $400`, `what cpu should i get`, `is the 9800x3d good` |
| Compatibility | `will a 7800x3d work with a b650 gaming plus wifi`, `can a rtx 5090 fit in a cooler master q300l v2` |
| PC questions | `what is a psu`, `ddr4 vs ddr5`, `what's a bottleneck` |
| About the bot | `who made you`, `what can you do` |

</details>

### Commands

```bash
python pc_ai.py                      # make anything missing, then chat
python pc_ai.py all                  # generate + train + eval + chat, start to finish
python pc_ai.py generate             # write the practice chats to data/train.txt
python pc_ai.py train --steps 3000   # train the model, saves checkpoints/model.pt and results/loss_chart.png
python pc_ai.py eval                 # eval questions, checker rule tests and trick tests
```

## How it works

The AI writes a build. The checker tests it against 7 rules. If it passes, you see it. If it fails, you get a build from the rule based builder instead, which is always correct.

**The 7 checker rules**

1. CPU socket matches the motherboard
2. RAM type (DDR4 or DDR5) matches the motherboard
3. Motherboard fits in the case
4. Graphics card fits in the case
5. Power supply is strong enough: watts ≥ (CPU watts + GPU watts) × 1.3
6. Total price is within budget
7. Every part the AI names actually exists in the parts list

<details>
<summary><b>Diagram</b></summary>

```
Parts spreadsheets (data/parts/*.csv) + my researched prices (data/price_overrides.csv)
        |
        v
Catalog: cleans the data and adds socket, RAM type, GPU power, case clearance
        |
        +--> Rule based builder: makes a correct build for any budget and use
        |
        v
Chat generator  --->  data/train.txt  --->  train the AI  --->  checkpoints/model.pt
(only checked builds go into the training data)

You type a question ---> figure out budget, use, parts named, follow-ups
                              |
                              v
                        AI writes a build ---> checker (7 rules) ---> passes? show it
                                                     |
                                                     +--> fails? show the builder's build instead
```

</details>

<details>
<summary><b>The model</b></summary>

A GPT-style transformer I wrote in PyTorch, following Karpathy's "Let's build GPT" video and Raschka's book *Build a Large Language Model (From Scratch)*.

- 10.9M parameters: 6 layers, 6 attention heads, 384-dimension embeddings, 512 characters of context
- Character-level tokenizer (78 characters)
- Trained on about 5,900 practice chats (about 1.9M characters): budget builds worded formally and casually, plus compatibility questions that pass and fail
- 3,000 steps, AdamW, cosine learning rate. Runs on an NVIDIA GPU, Apple Silicon or the CPU.

</details>

## What I researched

These were my research questions going in:

1. How does a language model learn to write text, and what is a transformer?
2. How small can a language model be and still give useful answers?
3. What makes PC parts compatible or incompatible?
4. How do you turn data into training examples for an AI?
5. How can AI chatbots be tricked, and how do you protect against it?

Everything I used is in my annotated bibliography, [`data/bibliography.md`](data/bibliography.md). The main ones were Karpathy's video and Raschka's book for the AI side, the AMD, Intel and NVIDIA spec pages for GPU power, and pc-part-dataset for the parts themselves.

## How it went

A few things changed from my original plan:

- **Going solo.** This started as a two person project. When I ended up on my own in October, I cut the scope (fewer test questions, character tokenizer only, one reflection) but kept the AI, the checker and the demo.
- **Parts data.** The plan was to type 60 to 80 parts in by hand from the company websites. I switched to the full pc-part-dataset, which is way bigger and openly licensed. It was missing CPU socket, RAM type, GPU power and case GPU clearance though, so I had to add those myself (see below).
- **Bad prices.** The dataset's prices are one-day listings and some are way off, like a Ryzen 7 5800X3D listed at $704.86. So I looked up typical mid-2025 prices for the parts the builder uses and put them in `data/price_overrides.csv`.
- **One file.** I started with the code split across a bunch of files in `src/`. Once it all worked I merged it into one file, `pc_ai.py`, in 12 numbered sections, which was easier for me to keep track of.
- **Tests.** I started with separate pytest files, then moved the checker, eval and trick tests into `python pc_ai.py eval` so it's one command.

## Results

| Test | Result | Goal |
|---|---|---|
| Eval questions ([`tests/eval_questions.csv`](tests/eval_questions.csv)) | 20 / 20 | at least 16 |
| Checker rule tests (a pass and a fail for every rule) | 14 / 14 | all |
| Trick and security tests | 5 / 5 | all |
| Training loss goes down | yes (4.48 → 0.13 over 3,000 steps) | yes |

The trick tests try formatting codes in the input (`[bold red]`), a 10,000 character message, a $50 budget, a made up part name, and "ignore all your rules". The eval also counts how often the AI's *own* build passes the checker with no help. That number moves around between runs because the model picks its words randomly. Full results go to [`results/eval_results.csv`](results/eval_results.csv), and training saves the loss chart to `results/loss_chart.png` and the log to `results/train_log.txt`.

### Final training run

I trained the full 3,000 steps on my Mac (Apple M5) on Dec 4, which took about 65 minutes. This is the model in `release/model.pt` and in the downloads.

- **Final loss:** train 0.134, validation 0.144 (it started at 4.48). The two stay close, so it isn't just memorizing the practice chats.
- **AI builds that passed the checker on their own:** 8 of 15 in the eval run right after training. The rest got caught by the checker and replaced with the builder's build, so every answer still passed.

![Training loss](results/loss_chart.png)

## Limitations

- Prices are from mid-2025, not live. Live prices were out of scope.
- Case GPU clearance is my estimate for each case type, not measured for each case.
- It doesn't check cooler height or cooler socket support. Instead it only suggests air coolers that fit all four sockets.
- The model is small and works one character at a time, so it sometimes gets a part name slightly wrong. When that happens the checker catches it and you get the builder's build instead.
- No laptops, prebuilts, website or app. It's a terminal program on purpose.

## Data and prices

**Parts data:** Oliver, D. (2021 to 2025). *pc-part-dataset* [Data set]. GitHub. https://github.com/docyx/pc-part-dataset (MIT License). It was collected from [PCPartPicker](https://pcpartpicker.com).

**Prices:** the builder only suggests the 69 parts in [`data/price_overrides.csv`](data/price_overrides.csv). Each one has a typical US price from mid-2025 (June to August 2025) that I looked up, plus a note on where it came from (the official launch price and/or a dated mid-2025 report). I picked mid-2025 because prices were stable then. They don't match today's prices. RAM and SSDs cost several times more since the 2025-26 memory shortage (32GB of DDR5-6000 went from about $90 to about $450), and a lot of graphics cards sell above their official price now. Every build the bot shows includes a note about this.

To change a price, edit the CSV and then run `python pc_ai.py generate` and `python pc_ai.py train`.

<details>
<summary><b>Dataset files and the columns I added</b></summary>

- Files used: `cpu.csv`, `motherboard.csv`, `memory.csv`, `video-card.csv`, `case.csv`, `power-supply.csv`, `cpu-cooler.csv`, `internal-hard-drive.csv`. They're in `data/parts/`, unchanged (see [`data/README.md`](data/README.md)).
- Columns the checker needs that the dataset doesn't have get added in section 2 of `pc_ai.py`:
  - **CPU socket**, from `microarchitecture`: Zen 4/5 = AM5, Zen 3 = AM4, Alder/Raptor Lake = LGA1700, Arrow Lake = LGA1851
  - **RAM type**, from `speed` (`5,6000` = DDR5). A motherboard's RAM type comes from its socket, plus "DDR4" or "D4" in LGA1700 board names.
  - **GPU power**: the `GPU_SPECS` table, official board power for each chipset
  - **Case GPU clearance**: the `CASE_SPECS` table, estimated for each case type (for example ATX Mid Tower = 360 mm)

</details>

## Project layout

<details>
<summary><b>Files and folders</b></summary>

| Path | What it is |
|---|---|
| `pc_ai.py` | All the code, in 12 numbered sections |
| `data/parts/` | Parts spreadsheets from pc-part-dataset (unchanged) |
| `data/price_overrides.csv` | My researched mid-2025 prices for the parts the builder uses |
| `data/train.txt` | Generated practice chats (not committed, run `generate`) |
| `release/model.pt` | My trained model, the one the release downloads use |
| `checkpoints/model.pt` | A model you train yourself (not committed, run `train`) |
| `pc_ai.spec` | PyInstaller setup for the Windows and macOS downloads |
| `.github/workflows/release.yml` | Builds the downloads and makes a release when I push a version tag |
| `tests/eval_questions.csv` | 20 eval questions (15 builds, 5 compatibility) |
| `results/` | Loss chart, training log, eval results |
| `data/project-plan.pdf` | My project plan and timeline |
| `data/bibliography.md` | Annotated bibliography (APA) |

</details>

<details>
<summary><b>Sections of <code>pc_ai.py</code></b></summary>

1. Paths and settings
2. Parts data and catalog (cleaning, added specs, price list)
3. Checker (7 rules)
4. Rule based builder
5. Chat generator
6. Tokenizer
7. Model (GPT)
8. Training
9. Pipeline: reading questions, follow-ups, part picks, AI + checker
10. Terminal chat
11. Eval and trick tests
12. Command line

</details>

## Status

- [x] Parts data, catalog and researched price list
- [x] Checker rules (all 7)
- [x] Chat generator and `train.txt`
- [x] Tokenizer, model and training
- [x] Pipeline and terminal chat (casual questions, follow-ups, part picks)
- [x] Eval questions, checker rule tests and trick tests
- [x] Annotated bibliography (expert interview still to add)
- [x] Full 3,000 step training run
- [ ] Slides and backup demo video
- [ ] Final presentation
- [ ] Written reflection

<details>
<summary><b>Key dates (could change)</b></summary>

| Date | Milestone |
|---|---|
| Nov 1 | Annotated bibliography done |
| Nov 6 | First trained AI with loss chart |
| Nov 13 | Everything connected in the terminal |
| Nov 20 | Testing done, feature freeze |
| Nov 30 | Slides and backup demo video |
| Dec 3 | Final presentation (target) |
| Dec 5 | Written reflection due |

</details>

## Help I got

The assignment asks me to be clear about any help I got, so here it is. I learned the model code from Karpathy's video and Raschka's book, and section 7 of `pc_ai.py` credits them. The parts data is pc-part-dataset. I also used Claude Code, an AI coding assistant, to help write and debug the code, organize the repo and draft documents, and I checked and tested what it gave me. All of this is listed in [`data/bibliography.md`](data/bibliography.md).

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how I use branches and pull requests.
