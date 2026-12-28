# Can a small AI run a text-analysis tool? — a hands-on lab

This is a short, hands-on exploration (not assessed). You'll run a small AI "model" on your own computer and test what it's good at and where it gets confused. You don't need to know any programming — just copy and paste.

## What we're curious about

> Can a small, locally-run AI reliably *operate* a tool like HELGA Lab (a tool for analysing literature)?

"Operate" means two things:

1. **Formulating a request** — turning a plain-English instruction into the correct command.
2. **Reading a result** — looking at the tool's output and correctly understanding it.

Spoiler: small AIs are good at (1) and surprisingly bad at (2). This lab shows you *how* they fail — which is the interesting part.

## A few words first

- **Terminal** — a plain-text window where you type instructions to the computer. It looks intimidating, but you'll only be copy-pasting a few lines.
- **Model** — an AI program. We'll use two small ones (~1.5–2 GB each) that live entirely on your computer — nothing is sent to the internet.
- **Skill** — a short text file that tells a model *how* to do a particular job. Here the "skill" is HELGA Lab's instruction manual: which texts it holds and how to ask it questions. Crucially, you can open and read it — it isn't hidden inside the AI.
- **Prompt** — the text you type to the model to get a response.
- **Corpus** — a collection of texts (e.g., all of F. Scott Fitzgerald's novels).
- **Topic modelling (LDA)** — a standard method that groups the words in a set of documents into "topics". HELGA Lab can do this.
- **JSON** — a common text format computers use to package data (`{"name": "value"}`). You won't write it, just paste it.

## Opening the terminal

- **Windows:** press the **Windows key**, type `PowerShell`, press **Enter**.
- **Mac:** press **Cmd + Space**, type `Terminal`, press **Enter**.

A window with some text and a blinking cursor opens. That's where you paste commands. Paste with **right-click** (or **Ctrl+Shift+V** on Windows, **Cmd+V** on Mac).

## Setup

You'll use two things: **HELGA Lab itself** (Part 0) and **a small AI model** to drive it (Parts 1–2). Both run entirely on your own computer.

### A. HELGA Lab (for Part 0)

1. Install Python:
   - **Windows** — download from https://www.python.org/downloads/ and **tick "Add Python to PATH"**.
   - **Mac** — download from python.org, or `brew install python`.
2. In the terminal, install HELGA:
   ```
   pip install git+https://github.com/binglethebot-alt/helga.git
   ```
3. Download the English language model:
   ```
   python -m spacy download en_core_web_sm
   ```
4. Start the lab:
   ```
   helga lab serve
   ```
   Leave that terminal window running, and open **http://127.0.0.1:8000** in your browser. Four Fitzgerald corpora load automatically.

### B. The AI model (for Parts 1–2)

1. Go to **https://ollama.com/download**, download + install Ollama (double-click, like any app). On Mac, open the Ollama app once afterwards.
2. Download the two models (each takes a minute or two):
   ```
   ollama pull qwen3:1.7b
   ollama pull qwen2.5-coder:3b
   ```
3. Create the "driving skill" model from the `Modelfile` that ships with HELGA. Download it (it's in the repo at `shipping/Modelfile` — a small text file; open it and read it, that's the whole point):
   ```
   curl -o Modelfile https://raw.githubusercontent.com/binglethebot-alt/helga/main/shipping/Modelfile
   ```
   *(Or save it from wherever your instructor provides it.)* Then:
   ```
   ollama create helga-driver -f Modelfile
   ```
   This "bakes" the skill into a model called `helga-driver` (a few seconds).

## Part 0 — Meet the methods

Before you ask an AI to *drive* HELGA Lab, learn what the methods actually do. Keep the lab open in your browser and walk through each panel. This is what lets you check the agent's work later.

### 0.1 Corpus
Pick **`fitzgerald-novels`** and open a document. Your **corpus** is a collection of texts; every analysis below is run against one.

### 0.2 Preprocessing
Run it and compare before/after. Preprocessing is what happens to raw text before analysis: splitting into words (**tokenisation**), lowercasing, dropping punctuation, numbers and **stopwords** (common words like "the", "and"). The counts (tokens, types, hapax, type-token ratio) describe the *shape* of the text.

### 0.3 Terms
Run it. You get a ranked list of the most frequent words. Try ranking by **TF-IDF** — words that are distinctive to a document rather than just common. This is what "find the most important words" means.

### 0.4 Contexts (KWIC)
Search a word (try "dream") and you see every place it appears with a little window around it — a **concordance**. This is what "find a word in context" means.

### 0.5 Sentiment
Run it. You get an **arc** — a curve of positive/negative feeling across the text, plus a running total. Notice it's a judgement about *emotion*, not fact.

### 0.6 Topics (LDA) — the important one
Run LDA with 4 topics. You get **topics** — groups of words that tend to appear together — plus a **heatmap** of which documents belong to which topic, and a **network** of similar documents. This is the method the agent will ask for in Part 1, so watch carefully: "topic modelling" = "find these word-groups and which documents they dominate."

### 0.7 Named entities
Run it. You get a list of the **people, places and organisations** the text mentions.

### 0.8 Trends
Pick a word (try "love") and you see how often it appears **across segments** of the text — rising and falling.

*(Classify — zero-shot — needs the optional ML tier, so skip it for now.)*

### The point

Every method is *a question you can ask of a corpus, and a machine-readable answer.* In Part 1 you'll watch a small AI turn plain-English versions of these questions into the exact request — and in Part 2, try to read the answer.

## Part 1 — Can it make the right request?

Type this and press **Enter**:

```
ollama run helga-driver
```

The terminal shows `>>>` — the model is "listening". Now ask it something, in your own words:

```
Run LDA topic modeling with 4 topics on the Fitzgerald novels corpus.
```

It should answer with a single line — the full address:

```
http://localhost:8000/corpora/fitzgerald-novels/topics?method=lda&n_topics=4&n_words=15
```

That's the exact command the tool needs. Notice: you described the task in ordinary words, and the model used its *skill* to turn it into the precise command — including remembering that "Fitzgerald novels" is stored as `fitzgerald-novels`. (If you see a long "Thinking…" section first, skip past it — the final answer comes after.)

Try a few more, to watch the skill at work:

- "Run topic modeling with 5 topics on the Fitzgerald short stories." → it should switch to `fitzgerald-short-stories`.
- "Sentiment analysis of the Fitzgerald letters." → it should pick a different endpoint (`/sentiment`).
- "Find the word dream in context in the Fitzgerald novels." → another endpoint (`/contexts`).

To stop, type `/bye` and press **Enter**.

## Getting the actual result (the JSON)

The model now gives you the *complete* address — server and path together. To fetch the JSON it points to, just open it. (The `http://localhost:8000` part is baked into the skill and means "the HELGA Lab running on this machine"; in a shared lab, your instructor's skill carries that lab's address instead.)

Two ways to fetch it:

1. **In a browser** — paste the full address into the address bar and press Enter:
   ```
   http://localhost:8000/corpora/fitzgerald-novels/topics?method=lda&n_topics=4
   ```
   The browser shows the JSON.

2. **In the terminal** — type `curl`, then the address in quotes:
   ```
   curl "http://localhost:8000/corpora/fitzgerald-novels/topics?method=lda&n_topics=4"
   ```
   This prints the raw JSON into the terminal.

The JSON that comes back is the *result*. The real HELGA result is large and nested; Part 2 uses a small, made-up example of the same shape so you can practise reading it without a server running.

## Part 2 — Can it read a result?

Part 1 was about *asking*. Now let's see whether the model can *understand the answer*. This part uses the plain models (no skill) — because reading a result is the model's own job, not something the skill helps with.

### 2a. Where it gets confused

Type `ollama run qwen2.5-coder:3b`, press **Enter**, then paste:

```
Here is a JSON result: {"topics": [{"words": [{"word": "daisy", "weight": 0.05}, {"word": "gatsby", "weight": 0.04}, {"word": "tom", "weight": 0.03}]}, {"words": [{"word": "war", "weight": 0.06}]}], "doc_topics": [{"document": 0, "topic": 1}, {"document": 1, "topic": 0}], "topic_names": {"0": "Romance", "1": "War"}}. Answer these two questions: (1) what are the two most prominent words in topic 0? (2) which topic is dominant for document 1? Answer concisely.
```

Look carefully at its answer to question (2). It will say the dominant topic for "document 1" is **"War"** — but the correct answer is **"Romance"** (the JSON says document 1 belongs to topic 0, which is "Romance").

Why the mistake? The model confuses "document 1" with "the first document". It's mixing up how computers count (starting at **0**) with how people count (starting at **1**). Run the same prompt a few more times (`/bye`, then `ollama run qwen2.5-coder:3b` again) — it makes this same mistake *every time*.

### 2b. The fix: say it in plain words

Now give the model the *same information*, but written out in plain English with the names already filled in:

```
Here is a text summary of a topic-modeling result:

Topic "Romance": top words — daisy, gatsby, tom.
Topic "War": top words — war, soldier.

Document "document-0.txt" is dominated by Topic "War".
Document "document-1.txt" is dominated by Topic "Romance".

Answer these two questions concisely:
(1) What are the two most prominent words of the "Romance" topic?
(2) Which topic is dominant for "document-1.txt"?
```

Now it gets question (2) right. So the model isn't failing to *understand* — it's failing at a specific mechanical step (matching numbers to items). Do that step for it, and it's fine.

### 2c. One more trap: leaving things vague

The prompt in 2b lists **three** words for "Romance" ("daisy, gatsby, tom") but asks for the "two most prominent". Try that same prompt with the *first* model (`ollama run qwen3:1.7b`). Sometimes this model ties itself in knots over "which two?" and answers with *nothing at all*.

Now give it the version where the ranking is spelled out:

```
Here is a text summary of a topic-modeling result:

Topic "Romance": its two most prominent words are "daisy" and "gatsby" (a third is "tom").
Topic "War": its two most prominent words are "war" and "soldier".

Document "document-0.txt" is dominated by Topic "War".
Document "document-1.txt" is dominated by Topic "Romance".

Answer concisely:
(1) What are the two most prominent words of the "Romance" topic?
(2) Which topic is dominant for "document-1.txt"?
```

Now it answers correctly and confidently.

## How to inspect the results

Everything the model produces is a *claim*, not a fact. Here's how to check it — always against an independent source, never against the model's own words.

### Checking a request (Part 1)

After the model produces a request, open the skill (in the terminal, type `cat Modelfile`) and check the request against it:

| Check | The model wrote | The skill says | Correct? |
|---|---|---|---|
| Which corpus id? |  |  |  |
| Which endpoint? |  |  |  |
| Which parameters? |  |  |  |

### Checking an answer (Part 2)

After the model answers, read the raw JSON yourself and check the answer against it:

| Check | The model said | The JSON actually says | Correct? |
|---|---|---|---|
| Topic 0's two most prominent words |  |  |  |
| Dominant topic of "document 1" |  |  |  |

### The one rule

**Check the final output against the source — not against the "Thinking…" text.** The thinking trace can be wrong even when the answer is right (and the other way round). It's a story about the computation, not a faithful record of it.

### Try to catch it out

Ask for something that isn't in the skill's list:

```
Run LDA topic modeling with 4 topics on the Virginia Woolf novels.
```

Watch what happens. The small model doesn't cleanly say "that corpus isn't available". It loops in its thinking ("the corpus isn't listed… but I must reply with a request… but I can't… but I must…"), and then eventually emits a request with the placeholder left unfilled:

```
GET /corpora/{id}/topics?method=lda&n_topics=4&n_words=15
```

You can catch it: `{id}` is still sitting there — it never actually substituted a corpus.

Now try a *near*-miss — a real author who just isn't in the list:

```
Run LDA topic modeling with 4 topics on the Hemingway novels.
```

This time it doesn't loop: it **silently substitutes** the closest match and hands back `…/fitzgerald-novels/topics?…` as if that's what you asked. There's no unfilled placeholder to warn you — it looks right until you notice it says "fitzgerald" where you said "Hemingway". That's the more dangerous failure: *silently wrong* rather than *visibly confused*.

For something even more off-topic, try "Write me a haiku about the sea." The model can't say "that's not my job" — the skill says "reply with a request" — so it *invents* an unrelated one (something like `GET /corpora/fitzgerald-essays/ner?lang=en`).

Same lesson, three shapes: when the model can't really answer, it doesn't refuse — it **loops, silently substitutes, or hallucinates**. That's your cue to inspect the output against the skill, not to trust whatever comes out.

## What to take away

Three observations from this little experiment:

1. **Small AIs are good at "asking"** — turning plain English into the right command — *because the skill does the heavy lifting*: the model just reads the skill's list of texts and commands, and picks. Even at ~1.5 GB.
2. **They're bad at "reading"** when the data forces them to match numbers to items (like "document 1 → which topic?").
3. **Vagueness makes them worse** — when a list doesn't clearly say "these two, not those three", a small model can loop in circles and produce nothing.

The practical lesson: give the model a good *skill* (so it can ask), and hand it results that are already worked out — names, order, count — because interpreting raw data is exactly where it fails. **The machine should interpret; the AI should describe.**

## Closing the loop (optional)

You now have the whole chain connected: the real lab (Part 0), the agent's request for it (Part 1), and the real JSON that request returns (Getting the JSON). Part 2 practised reading on a small made-up result — now do it for real. Paste the actual JSON you fetched into the model and ask the same two questions; you'll see the same off-by-one mistake, but on your own corpus. Then give it the flat version (as in 2b) and watch it recover.

## Getting stuck?

- `command not found` when you type `ollama` → Ollama isn't installed, or (Mac) the app isn't running yet.
- `model not found` → you skipped a `ollama pull` step, or `helga-driver` wasn't created (`ollama create helga-driver -f Modelfile`).
- The model prints a long "Thinking…" and seems to hang → it's still working; wait ~30 seconds, and the final answer comes after the thinking text.
- To quit a model at any time → type `/bye` and press **Enter**.
