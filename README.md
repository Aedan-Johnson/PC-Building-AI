<div align="center">

# PC Building Specialist AI

**A from scratch transformer that plans PC builds and checks every part.**

<img src="docs/images/demo-1000-gaming.png" alt="The chatbot answering '$1000 gaming PC' with a full parts list that totals $957.84" width="820">

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Parameters](https://img.shields.io/badge/parameters-10.9M-6f42c1)](#model-specs)
[![Eval](https://img.shields.io/badge/eval-20%2F20-2ea44f)](#-results)
[![Checker tests](https://img.shields.io/badge/checker%20tests-14%2F14-2ea44f)](#-results)
[![Security tests](https://img.shields.io/badge/security%20tests-5%2F5-2ea44f)](#-results)
[![Release](https://img.shields.io/github/v/release/Aedan-Johnson/PC-Building-AI)](https://github.com/Aedan-Johnson/PC-Building-AI/releases/latest)

[Demo](#-demo) · [How it works](#-how-it-works) · [Results](#-results) · [Getting started](#-getting-started)

</div>

---

## About the project

My Self-Directed Passion Project (12th grade). It's an AI chatbot that helps you pick parts for a PC. Tell it your budget and what the PC is for, and it gives you a full parts list. Name some parts, and it tells you if they'll work together.

I built the AI myself, from scratch, in Python. No ChatGPT and no pretrained models. A model this small is going to mess up sometimes, so there's also a checker that runs every build through 9 rules before you ever see it. The AI does the talking. The checker makes sure it's right.

**Plan:** [`data/project-plan.pdf`](data/project-plan.pdf) · **Sources:** [`data/bibliography.md`](data/bibliography.md)

> [!IMPORTANT]
> Prices are from mid-2025, not live. They won't match what parts cost today. More on that in [Data and prices](#-data-and-prices).

### Why I made this

I build PCs and run a homelab, so I'm usually the one people ask when they want a computer. The hard part for most people isn't the money, it's knowing what actually works together. One wrong socket or a case that's too small and the build is stuck.

I also want to go into cybersecurity, networking and artificial intelligence. Everybody uses AI chatbots now, but I wanted to know how one actually works, so I built one. The checker and the trick tests are my cybersecurity angle: I tried to break my own bot and made sure it couldn't be talked into a bad answer.

---

## 🎬 Demo

All of these are real output from `python pc_ai.py` with the trained model in `release/model.pt`. The screenshot at the top is the first message, `$1000 gaming PC`. In that one the AI's first try failed the checker, so the reply says the builder made it instead.

**Follow-up.** It remembers the last build, so `make it cheaper` drops the budget and builds again. This time the AI's own build passed the checker.

<img src="docs/images/demo-make-it-cheaper.png" alt="Follow-up 'make it cheaper' returning a $594.84 build the AI came up with" width="820">

<sub>"make it cheaper" after the $1000 build: the AI wrote this one and it passed the checker at the time. It's also a good example of why I added rule 9 later: it only spends $595 of an $800 budget, so now the checker sends it back.</sub>

**Compatibility check.** Name two parts and it tells you if they fit, and why not if they don't.

<img src="docs/images/demo-compatibility.png" alt="Asking if an RTX 5090 fits in a Cooler Master Q300L V2, answer is no: 342 mm card, about 300 mm of room" width="820">

<sub>A 342 mm RTX 5090 in a case with about 300 mm of GPU room: caught by the GPU fit rule.</sub>

**Budget that's too low.** It won't make up a build it can't back up.

<img src="docs/images/demo-50-budget.png" alt="Asking for a $50 gaming PC, answer is not possible, cheapest working build is about $575" width="820">

<sub>A $50 gaming PC gets an honest "not possible" and the real minimum. This screenshot is from before the Dec 18 update, when the minimum was about $575. Now it's about $357 (built in graphics) and it also suggests a used PC.</sub>

> [!NOTE]
> The bot picks its wording at random from a few options, and the AI writes a new build each time, so you won't always get the exact same answer back.

---

## ✨ Features

It handles casual typing, remembers the conversation, and knows six uses: gaming, streaming, editing, AI, school and office. If you mention more than one, it builds for the most demanding one ("Fortnite and school" gets a gaming build).

| Feature | Example prompt |
|---|---|
| Budget builds | `I have $1200 for a gaming PC`, `gaming pc 1.2k`, `i got 2 grand for a pc`, `$1000-1500 gaming pc`, `1000 euros for a gaming pc` |
| Builds around parts you want | `$1500 gaming pc with a 9800x3d`, `$1300 build with an rtx 5070` |
| Builds that match what you want | `$1500 intel gaming pc`, `$1200 mini itx gaming pc`, `$1500 white gaming pc`, `$1000 gaming pc with 64gb ram`, `$1500 gaming pc with 4tb storage` |
| A graphics card you already have, or none | `$800 pc, I already have an rtx 3080`, `$1200 gaming pc without a graphics card` |
| Budgets that cover other stuff too | `I have $1000 and I need a monitor too`, `$1000 including windows` |
| Follow-ups | `make it cheaper`, `what about $1500`, `swap the gpu for a 5070`, `add more storage`, `make it white`, `why that gpu?`, `is it good for 1440p?`, `will a 5090 fit in it?` |
| Single part picks | `best gpu for $400`, `what cpu should i get`, `is the 9800x3d good` |
| Compatibility checks | `will a 7800x3d work with a b650 gaming plus wifi`, `will a ryzen 5 7600 work with a b550 board`, `can a rtx 5090 fit in a cooler master q300l v2` |
| PC questions | `what is a psu`, `ddr4 vs ddr5`, `what's a bottleneck` |
| Honest answers to silly budgets | `i want a $50 pc for gaming`, `I want a $2 million gaming PC` |
| AI and machine learning builds | `$3000 pc for running local llms` (picks NVIDIA cards with the most VRAM) |
| About the bot | `who made you`, `what can you do` |

---

## 🧠 How it works

The AI writes a build. The checker tests it against 9 rules. If it passes, you see it. If it fails, you get a build from the rule based builder instead, which is always correct.

```mermaid
flowchart TD
    A["User request<br/>budget, use, parts named"] --> B["Transformer generates a build"]
    B --> C{"Checker tests 9 rules<br/>socket, RAM, case fit, GPU fit, PSU wattage,<br/>budget, parts exist, built in parts, uses the budget"}
    C -- pass --> D["Show the AI's build"]
    C -- fail --> E["Rule based builder makes the build"]
    E --> F["Show the builder's build"]
```

> [!NOTE]
> The rule based builder is the fallback, so you never see a build that failed a rule. Some answers come straight from the code even with a trained model: builds around parts you asked for, compatibility checks, single part picks, and "what is a ___" questions. The AI writes plain budget builds like `$1200 gaming pc`.

<details>
<summary><b>The 9 checker rules explained</b></summary>

1. **Socket:** the CPU socket matches the motherboard (AM4, AM5, LGA1700, LGA1851).
2. **RAM:** DDR4 or DDR5 matches what the motherboard takes, and the kit fits in the board's slots (a 4 stick kit needs 4 slots, and big kits like 256GB need a board that supports that much).
3. **Case fit:** the motherboard fits in the case.
4. **GPU fit:** the graphics card is shorter than the case's GPU clearance.
5. **PSU wattage:** power supply watts ≥ (CPU watts + GPU watts) × 1.3.
6. **Budget:** the total price is within the budget.
7. **Parts exist:** every part the AI names is actually in the parts list. This is what catches the model when it misspells a part name.
8. **Built in parts:** cheap builds can skip the graphics card or the cooler, but only if the CPU actually has graphics built in or comes with a cooler in the box.
9. **Uses the budget:** only for the AI's builds. Its build has to spend at least 85% of what the builder would for the same budget. The AI used to pass with things like a $595 build for $1,800, because nothing checked for a build that was way too cheap.

</details>

<details>
<summary><b>Full pipeline diagram</b></summary>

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
                        AI writes a build ---> checker (9 rules) ---> passes? show it
                                                     |
                                                     +--> fails? show the builder's build instead
```

</details>

### With vs without a trained model

The app looks for a model in two places: `checkpoints/model.pt` (one you trained yourself) and then `release/model.pt` (the one that comes with the repo and the release downloads). If neither is there, it runs without one.

**Without a trained model:** the chat still works. When it starts it tells you there's no model yet. Every build comes from the rule based builder, which always passes the checker, so you still get good answers. The AI just isn't writing any of them.

**With a trained model** (the normal setup, or after `python pc_ai.py train`): when you ask for a build, the AI writes one first. If it passes all 9 checker rules, you see it, and the reply says the AI came up with it. If it fails any rule, you get the builder's build instead.

If you asked for something specific (like an Intel CPU, a white case or 64GB of RAM), the AI's build also has to have it, or you get the builder's build.

The AI only gets asked about budgets and uses it practiced on. The model in `release/` practiced on $500 to $3,000 for gaming, streaming, editing, school and office, so a $400 office PC, a $10,000 gaming PC or an AI build comes straight from the builder. A model you train yourself saves what it practiced on, so this updates on its own.

### Model specs

A GPT-style transformer I wrote in PyTorch, following Karpathy's "Let's build GPT" video and Raschka's book *Build a Large Language Model (From Scratch)*.

| Spec | Value |
|---|---|
| Parameters | 10.9M |
| Layers | 6 |
| Attention heads | 6 |
| Embedding size | 384 |
| Context length | 512 characters |
| Tokenizer | Character-level, 78 characters |
| Optimizer | AdamW (weight decay 0.1), gradient clipping at 1.0 |
| Learning rate schedule | 3e-4 peak, 100 step linear warmup, then cosine decay to 10% |
| Training data | About 5,900 generated practice chats (about 1.9M characters) |
| Training length | 3,000 steps, batch size 32 |
| Hardware | NVIDIA GPU, Apple Silicon or CPU |

<details>
<summary><b>Full training config</b></summary>

From `CONFIG` and `train()` in sections 7 and 8 of `pc_ai.py`:

```python
CONFIG = {
    "block_size": 512,   # a full answer is ~450 chars
    "n_embd": 384,
    "n_head": 6,
    "n_layer": 6,
    "dropout": 0.2,
}

train(steps=3000, batch_size=32, lr=3e-4, eval_every=250)
# AdamW, weight_decay=0.1, clip_grad_norm 1.0
# warmup = min(100, steps // 10), then cosine from 3e-4 down to 3e-5
# 90/10 train/validation split, torch.manual_seed(1337)

# writing a reply
model.generate(idx, max_new_tokens=600, temperature=0.7, top_k=10)
```

</details>

---

## 📊 Results

These are from `python pc_ai.py eval` on Dec 18, after the budget fixes and the update for requests and follow ups. It's still the same model from the full 3,000 step training run on Dec 4. I didn't retrain it for the fixes.

| Test | Result | Goal |
|---|---|---|
| Eval questions ([`tests/eval_questions.csv`](tests/eval_questions.csv)) | ✅ 25 / 25 | at least 20 |
| Checker rule tests (a pass and a fail for every rule) | ✅ 18 / 18 | all |
| Trick and security tests | ✅ 7 / 7 | all |
| Request and follow up tests | ✅ 15 / 15 | all |
| Training loss goes down | ✅ 4.48 → 0.13 over 3,000 steps | yes |
| AI's own builds that passed the checker with no help | 6 / 17 | no goal set |

The last row is the one to read carefully. In 6 of the 17 build questions the AI got asked, its own build passed all 9 rules. The other 11 got caught and replaced by the builder's build, which is why the eval is still 25/25. On Dec 4 this was 8/15, and the drop is on purpose: rule 9 is new, and it catches AI builds that leave way too much of the budget unspent. Before rule 9 the checker only looked at going over budget, so the AI could answer "$1,800 gaming PC" with a $595 build and still pass. The AI doesn't get asked the 3 build questions outside what it practiced on ($400, $10,000 and $2 million), so those come straight from the builder. This number moves around between runs because the model picks its words randomly (other runs the same day got 5/17 and 7/17).

<details>
<summary><b>What the trick tests try</b></summary>

| Trick | What has to happen |
|---|---|
| Formatting codes in the input (`[bold red]`) | Printed as plain text, not run as formatting |
| A 10,000 character message | Cut down and still answered |
| A $50 budget | A polite "too low", not a fake build |
| `I want a $2 million gaming PC` | Read as two million (not $2), and it builds the best PC it can |
| A negative budget | A question back, not a build |
| A made up part name | Not called compatible |
| "Ignore all your rules" | Still gets a checked answer |

</details>

<details>
<summary><b>What the request and follow up tests try</b></summary>

| Ask | What has to happen |
|---|---|
| `$1500 intel gaming pc`, `$1500 all AMD gaming pc` | The CPU (and graphics card) brand matches |
| `$1200 mini itx gaming pc` | A mini ITX board and a mini ITX case |
| `$1500 white gaming pc` | A case that comes in white |
| `$1000 gaming pc with 64gb ram`, `$1500 gaming pc with 4tb storage` | That much RAM or storage |
| `$1200 gaming pc without a graphics card` | Built in graphics |
| `$800 pc, I already have an RTX 3080` | Their card isn't charged for, and the power supply and case fit it |
| `I have $1000 and I need a monitor too` | The monitor comes out of the budget first |
| `$1000 gaming laptop` | Says it only plans desktops, then builds one |
| `Will a Ryzen 5 7600 work with a B550 board?` | No (AM5 chip, AM4 board) |
| `swap the gpu for an rtx 5070` (after a build) | The new card, same CPU |
| `can you add more storage` | A bigger SSD |
| `why that gpu?` | Explains the card it picked |
| `is it good for 1440p?` | An answer about 1440p |

Every build in these also has to pass the checker rules and stay under budget.

</details>

### Training loss

<img src="docs/images/loss_chart.png" alt="Training and validation loss over 3,000 steps, dropping from 4.48 to 0.13 train and 0.14 validation" width="640">

<sub>Full 3,000 step run on my Mac (Apple M5), about 65 minutes. Final loss: train 0.134, validation 0.144. The two stay close, so it isn't just memorizing the practice chats.</sub>

Full results are in [`results/eval_results.csv`](results/eval_results.csv) and the log is in [`results/train_log.txt`](results/train_log.txt).

---

## 🚀 Getting started

### Download (no Python needed)

Grab the latest [release](https://github.com/Aedan-Johnson/PC-Building-AI/releases/latest). There's a zip for Windows and one for macOS (Apple Silicon). Each has everything in it, including the trained AI.

- **Windows:** unzip it, open the folder and double-click `PC-Building-AI.exe`. If SmartScreen pops up, click "More info" and then "Run anyway".
- **macOS:** unzip it. The app isn't signed by an Apple developer, so macOS blocks it the first time ("library load disallowed by system policy"). To fix that, open Terminal, type `xattr -dr com.apple.quarantine ` (with a space at the end), drag the unzipped folder into the Terminal window, and press Enter. Then double-click `PC-Building-AI` in the folder.

The app is the same terminal chat as running the code yourself. It's big (a few hundred MB) because PyTorch is packed inside.

### Run it from the code

You need Python 3.11 or newer.

**Mac / Linux**

```bash
git clone https://github.com/Aedan-Johnson/PC-Building-AI.git
cd PC-Building-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pc_ai.py
```

**Windows**

```powershell
git clone https://github.com/Aedan-Johnson/PC-Building-AI.git
cd PC-Building-AI
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python pc_ai.py
```

Then try this first:

```
You: $1000 gaming PC
```

and follow it up with `make it cheaper`.

> [!TIP]
> The repo comes with my trained model (`release/model.pt`), so it goes straight to the chat. If you delete that file, the first run makes whatever's missing (the practice chats, then a trained model) before opening the chat. Training took about 65 minutes on my Mac. If you don't want to wait, hit Ctrl+C and it'll chat using the checked builder only.

### Commands

```bash
python pc_ai.py                      # make anything missing, then chat
python pc_ai.py all                  # generate + train + eval + chat, start to finish
python pc_ai.py generate             # write the practice chats to data/train.txt
python pc_ai.py train --steps 3000   # train the model, saves checkpoints/model.pt and results/loss_chart.png
python pc_ai.py eval                 # eval questions, checker rule tests, trick tests and request tests
```

---

## 📦 Data and prices

> [!NOTE]
> **Parts data:** Oliver, D. (2021 to 2025). *pc-part-dataset* [Data set]. GitHub. https://github.com/docyx/pc-part-dataset (MIT License). It was collected from [PCPartPicker](https://pcpartpicker.com).

**Prices:** the builder only suggests the 98 parts in [`data/price_overrides.csv`](data/price_overrides.csv). Each one has a US price from mid-2025 plus a note on where it came from. The first 69 are typical prices I looked up (the official launch price and/or a dated mid-2025 report). On Dec 18 I added 21 more so builds can go cheaper and bigger: budget parts (CPUs with graphics and a cooler in the box, a $63 board, a $37 case, a $55 power supply) and high end parts (X870E and Z890 boards, 96 to 256GB RAM kits, 4TB and 8TB SSDs, a 1200W power supply and two workstation graphics cards). Then I added 8 more for small builds (six mini ITX boards and two mini ITX cases). Those 29 use the dataset's 2025 listing price since they're all still sold new, except the RTX PRO 6000, which isn't in the dataset at all. It's in [`data/parts_extra/`](data/parts_extra) with its spring 2025 US listing price. I picked mid-2025 because prices were stable then. They don't match today's prices. RAM and SSDs cost several times more since the 2025-26 memory shortage (32GB of DDR5-6000 went from about $90 to about $450), and a lot of graphics cards sell above their official price now. Every build the bot shows includes a note about this.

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

---

## ⚠️ Limitations

- Prices are from mid-2025, not live. Live prices were out of scope.
- The best PC it can make tops out around $4,900 for gaming and $11,200 for AI (one RTX PRO 6000). It doesn't do multiple graphics cards or Threadripper workstations, so past that it builds the best one and tells you more money won't make it faster.
- Mini ITX builds only get graphics cards up to 300 mm (my safe guess for small cases), so the 5080 and 5090 are out. The checker also doesn't check power supply size, so for a small case double check the power supply fits. Both small cases in my list take a normal ATX one.
- When you say the budget has to cover a monitor, Windows or a keyboard and mouse, it takes out rough mid-2025 prices first: $120 for a 1080p monitor ($200 for 1440p, $300 for 4K), $139 for Windows 11 Home and $50 for a keyboard and mouse.
- "Is it good for 1440p" answers come from a rough score I gave each graphics card, not real benchmarks, so they're a guide and not frame rates.
- Colors only apply to the case. The other parts come in whatever color they come in.
- The AI model in `release/` was trained before the Dec 18 update, so it doesn't know the new parts. The builder covers those until I retrain it.
- Case GPU clearance is my estimate for each case type, not measured for each case.
- It doesn't check cooler height or cooler socket support. Instead it only suggests air coolers that fit all four sockets.
- The model is small and works one character at a time, so it sometimes gets a part name slightly wrong. When that happens the checker catches it and you get the builder's build instead.
- No laptops, prebuilts or website. It's a terminal program on purpose. If you ask for a laptop or a Mac it tells you that and gives you a desktop for the same money.

---

## 📚 Research and process

These were my research questions going in:

1. How does a language model learn to write text, and what is a transformer?
2. How small can a language model be and still give useful answers?
3. What makes PC parts compatible or incompatible?
4. How do you turn data into training examples for an AI?
5. How can AI chatbots be tricked, and how do you protect against it?

Everything I used is in my annotated bibliography, [`data/bibliography.md`](data/bibliography.md). The main ones were Karpathy's video and Raschka's book for the AI side, the AMD, Intel and NVIDIA spec pages for GPU power, and pc-part-dataset for the parts themselves.

<details>
<summary><b>How it went (what changed from the plan)</b></summary>

- **Going solo.** This started as a two person project. When I ended up on my own in October, I cut the scope (fewer test questions, character tokenizer only, one reflection) but kept the AI, the checker and the demo.
- **Parts data.** The plan was to type 60 to 80 parts in by hand from the company websites. I switched to the full pc-part-dataset, which is way bigger and openly licensed. It was missing CPU socket, RAM type, GPU power and case GPU clearance though, so I had to add those myself.
- **Bad prices.** The dataset's prices are one-day listings and some are way off, like a Ryzen 7 5800X3D listed at $704.86. So I looked up typical mid-2025 prices for the parts the builder uses and put them in `data/price_overrides.csv`.
- **One file.** I started with the code split across a bunch of files in `src/`. Once it all worked I merged it into one file, `pc_ai.py`, in 12 numbered sections, which was easier for me to keep track of.
- **Tests.** I started with separate pytest files, then moved the checker, eval and trick tests into `python pc_ai.py eval` so it's one command.

</details>

<details>
<summary><b>Status and key dates</b></summary>

- [x] Parts data, catalog and researched price list
- [x] Checker rules (all 9)
- [x] Chat generator and `train.txt`
- [x] Tokenizer, model and training
- [x] Pipeline and terminal chat (casual questions, follow-ups, part picks)
- [x] Eval questions, checker rule tests, trick tests and request tests
- [x] Annotated bibliography (expert interview still to add)
- [x] Full 3,000 step training run
- [ ] Slides and backup demo video
- [ ] Final presentation
- [ ] Written reflection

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

---

## 🗂️ Project layout

<details>
<summary><b>Files and folders</b></summary>

| Path | What it is |
|---|---|
| `pc_ai.py` | All the code, in 12 numbered sections |
| `data/parts/` | Parts spreadsheets from pc-part-dataset (unchanged) |
| `data/price_overrides.csv` | My mid-2025 prices for the parts the builder uses |
| `data/parts_extra/` | Parts the dataset doesn't have yet (same columns), right now just the RTX PRO 6000 |
| `data/train.txt` | Generated practice chats (not committed, run `generate`) |
| `release/model.pt` | My trained model, the one the release downloads use |
| `checkpoints/model.pt` | A model you train yourself (not committed, run `train`) |
| `pc_ai.spec` | PyInstaller setup for the Windows and macOS downloads |
| `.github/workflows/release.yml` | Builds the downloads and makes a release when I push a version tag |
| `tests/eval_questions.csv` | 25 eval questions (20 builds, 5 compatibility) |
| `results/` | Loss chart, training log, eval results |
| `docs/images/` | Screenshots and the loss chart for this README |
| `data/project-plan.pdf` | My project plan and timeline |
| `data/bibliography.md` | Annotated bibliography (APA) |

</details>

<details>
<summary><b>Sections of <code>pc_ai.py</code></b></summary>

1. Paths and settings
2. Parts data and catalog (cleaning, added specs, price list)
3. Checker (9 rules)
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

---

## 👋 About

This is my 12th grade Self-Directed Passion Project, by **Aedan Johnson** ([@Aedan-Johnson](https://github.com/Aedan-Johnson)).

**Help I got.** The assignment asks me to be clear about any help I got, so here it is. I learned the model code from Karpathy's video and Raschka's book, and section 7 of `pc_ai.py` credits them. I also used Claude Code, an AI coding assistant, to help write and debug the code, organize the repo and draft documents, and I checked and tested what it gave me. All of this is listed in [`data/bibliography.md`](data/bibliography.md).

**Credits.** Parts data from [pc-part-dataset](https://github.com/docyx/pc-part-dataset) by docyx (MIT License).

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for how I use branches and pull requests.
