# HELGA 🐾

**H**umanities **E**nvironment for **L**anguage, **G**eneration & **A**nalysis —
a portable, offline Digital Humanities lab.

Run it on your own laptop and explore text-analysis methods — word frequency,
sentiment, topic modelling, named entities and more — through a web interface,
then drive the same lab with a small AI agent.

## Quick start (your own machine, no experience needed)

### 1. Install Python

- **Windows** — download from https://www.python.org/downloads/, run the installer,
  and **tick "Add Python to PATH"**.
- **Mac** — download from python.org, or `brew install python`.

### 2. Install HELGA

Open a terminal (Windows: press the **Windows key**, type `PowerShell`, Enter;
Mac: **Cmd+Space**, type `Terminal`, Enter) and run:

```bash
pip install git+https://github.com/binglethebot-alt/helga.git
```

### 3. Download the English language model

```bash
python -m spacy download en_core_web_sm
```

(This is used by the Topics and Named-entity methods.)

### 4. Start the lab

```bash
helga lab serve
```

Then open **http://127.0.0.1:8000** in your browser.

Four ready-made F. Scott Fitzgerald corpora (novels, short stories, essays,
letters) are bundled and load automatically on first start.

## What's inside — the five panels

In the order of a research pipeline:

1. **Corpus** — pick a corpus, browse the documents.
2. **Preprocessing** — see what tokenisation and filtering do to the raw text.
3. **Enrichment** — Sentiment, Topics (LDA), and Classify (zero-shot).
4. **Querying** — Terms (frequency), Contexts (KWIC), Trends (word over time).
5. **Annotate** — manual coding + import computed NER/sentiment/topics as tags.

## Optional: the deep-ML tier

BERTopic and zero-shot classification use large models (torch, ~2–3 GB). They're
optional — install them only if you want them:

```bash
pip install "helga[ml]"
```

## Drive it with an agent

See the student lab walk-through (the agent-mediated exercise): learn the methods
in the interface first, then watch a small AI formulate requests for them and
(sometimes fail to) read the results.

## Where the sample corpora come from

The bundled Fitzgerald corpora (novels, short stories, essays, letters) are
derived from public-domain F. Scott Fitzgerald texts in the LostGen corpus,
shipped here as ready-made JSON. The offline build scripts that produced them
from the source texts aren't included in this repo.

## For developers

`bash setup.sh` (Ubuntu) or `uv sync` provisions the full dev environment.
