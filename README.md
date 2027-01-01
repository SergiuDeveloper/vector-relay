<div align="center">

<img src="web/public/favicon.svg" width="72" alt="VectorRelay" />

# VectorRelay

**Curate datasets in plain language.**

Say which rows to keep, drop or change, in a few sentences. VectorRelay compiles them into **DQL**, a small language of sentences joined by
logic, lets **Gemini** teach a tiny decision model for every rule, and hands the work over to those models as they
prove themselves. You get Gemini's judgement at a fraction of its cost.

<a href="https://www.agent-knowledge-protocol.com"><img src="web/public/akp.svg" width="18" align="center" /> Powered by Agent Knowledge Protocol</a>
· Made by [Sergiu Nistor](https://sergiu-nistor.com)

</div>

---

## What it does

You point it at a dataset on the Hugging Face Hub, with text, numbers, images, audio or video in its columns. You describe what you want:

> *Keep only pages written in Spanish or Romanian. They must be factual, at least 300 characters long, and must not be
> advertising or spam. Add a column with the page's topic, and drop the url column.*

VectorRelay compiles that into DQL and draws it as a tree you can check and edit:

```sql
-- Spanish or Romanian pages only
FILTER ("{text} is written in Spanish" OR "{text} is written in Romanian")
   AND LENGTH({text}) >= 300
   AND NOT "{text} is advertising or spam"
   AND FACTUAL({text})
-- each page's topic
DERIVE topic AS CATEGORY("the main topic of {text}", ['science', 'politics', 'culture', 'sport', 'business', 'other'])
DROP url
```

Then it runs the program over the dataset in **one pass that trains and filters at once**.

## Features

- **Constitutions, compiled.** Plain-language rules become DQL, written by Gemini and checked by a real parser. When
  the parser or the schema check rejects a program, the error goes back to Gemini until the program is valid.
- **DQL, the Data Querying Language.** Plain sentences about a row's columns are the leaves; `AND`, `OR`, `NOT`,
  comparisons (`=`, `!=`, `<`, `<=`, `>`, `>=`, `CONTAINS`, `IN`) and functions (`LENGTH`, `WORDS`, `WIDTH`, `HEIGHT`) join
  them into a tree. The website shows the tree, highlights the code, checks it as you type, and has a full reference.
- **Gemini teaches, small models decide.** Every rule gets its own decision model. Gemini 3.5 Flash-Lite answers the
  first rows, and every row a model is unsure of; its answers train that model. Once a model is confident *and* agrees
  with Gemini often enough on the rows it was sure of, it answers, and Gemini only checks a random sample of its answers.
  A model whose agreement drops is benched until it recovers.
- **Open decision models, cheapest first.** Each rule over text starts on a small head over
  [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) (118M parameters, 384 numbers per text),
  which reads a row once, in about 4 ms, and shares that reading with every rule on the same column. A rule the encoder
  can't learn well enough (its held-out agreement stays below the bar) moves to a fine-tuned copy of the decision head
  of [Kev-0.8B](https://huggingface.co/jaredpalmer/kev-0.8b), an open (Apache-2.0) Jev-style decision model: it reads the
  row and the question together and scores the answers without writing text. Kev is more capable but reads each row
  again for every rule (about 75 ms on an M4, on Metal through MLX), so it is the fallback, not the default. Fact checks
  start on Kev. Rules over images and video train small classifier ensembles on
  [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) embeddings (images, and eight frames per video, beside the
  video's speech as text).
- **No training phase.** The same pass over the data trains the models and uses them. Gemini's share of the decisions
  falls as the run goes on, and the run page charts it live.
- **One model per concept, shared by everyone.** Decision models are singletons across projects and accounts: when two
  projects both need Romanian text, the second starts with a model that already knows Romanian. The Decision models page
  lists them all, with how often each one answers and how often it agrees with Gemini.
- **Shared by meaning, not only by wording.** A rule worded differently from one already learned ("{text} is an ad or
  a listing for a product" and "{text} is an advertisement or a product listing") uses the same model. The closest
  wordings by the text encoder are shortlisted, and Gemini (or the local model) is asked whether the two keep exactly
  the same rows, so "is an ad" never matches "is not an ad". Each answer is remembered (`data/models/aliases.json`).
- **Guarded while Gemini is out.** A model that is not yet trusted, but answers unchecked while Gemini is rate-limited,
  must first answer its own training labels well (balanced accuracy 0.8). One that has collapsed, say answering
  "yes" to everything, trains again from scratch, and the local model answers until it passes.
- **Near-duplicates dropped by embeddings.** `DEDUP {text} ABOVE 0.95` keeps one row of each group that means nearly
  the same: each kept row's column is embedded (multilingual-e5 for text and speech, CLIP for images, both for
  video) and compared with every row kept before it; the first copy wins. It runs before new columns are made, so
  none are written for a duplicate, and its vectors are saved next to the run, so a resumed run remembers them.
- **Filter and transform.** `DERIVE` adds columns: `BOOLEAN`, `NUMBER`, `CATEGORY` (each with its own decision model)
  and `TEXT` (always written by Gemini). `DROP` and `KEEP` choose the output columns, and `DEDUP` removes near-duplicates.
- **Multi-column rules.** A sentence can name several columns: `"{answer} correctly answers {question}"`.
- **Text, numbers, images, audio and video.** Columns of any kind in one row. Filter photos by what they show, and
  `RESIZE` or `GRAYSCALE` them.
- **Audio is read as speech.** Raw sound is never judged: an audio column reaches every rule as the words spoken in it,
  transcribed on the server by [Whisper large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo-q4)
  (4-bit, MLX). Rules about sounds themselves, like music or a dog barking, are not supported; the form says so.
- **Video is frames with what is said over them.** Eight frames spread over the clip, each sent with the speech around
  it, so Gemini (or the local vision model) lines up what is shown with what is said.
- **Factuality, proved.** `FACTUAL({text})` keeps rows whose claims the
  [Agent Knowledge Protocol](https://www.agent-knowledge-protocol.com) finds nothing wrong with, and `SUPPORTED({text})`
  keeps rows whose main claims it proves. Gemini checks the claims through AKP's MCP server, where every answer is proved
  from facts with Prolog. Text columns only. A check takes seconds, and most text (fiction, opinion, recipes, chat) has
  nothing to check, so a rule of its own first decides whether a row states checkable facts: only those go to AKP.
  A row with none passes FACTUAL (nothing is contradicted) and fails SUPPORTED (nothing is proved).
  If AKP does not answer within 90 seconds, or fails, those rows skip the check (they pass it) rather than the run
  waiting, AKP is left alone for five minutes, and the run page says how many rows skipped it.
- **Faster every row.** Rows a model is sure of never reach Gemini. A model is not waited on until it is trusted:
  until then Gemini answers, and the model reads a sample of those rows in the background, scored on each row before it
  learns it (a held-out check). Rules are evaluated in three-valued logic, so a row already decided by one condition is
  never read for the others. Rows are packed 8 to a request with structured JSON output. More rows per request are
  cheaper but worse: on a judgment rule ("sounds like a regular customer"), packs of 20 agreed with packs of 5 on only
  42 of 100 reviews, and packs of 10 on 81.
- **Code rules first.** Anything measurable from the data is code, not a question: `{label} >= 4` (a label like
  "4 stars" compares as its number), `LENGTH`, `WORDS`, `IN`. The compiler writes those as comparisons, and they run
  before any model, on every row, for free. Only rows that pass reach the rules that need judgment, like
  `"{text} complains about something the staff could have fixed"`.
- **Never waiting on a rate limit.** When Gemini refuses a request for its per-minute or daily limit, nothing waits.
  A rule's own model answers those rows at once, sure or not (they teach it nothing, since no one checked them). What
  is left, rules whose model has learned nothing yet and new text columns, goes to a local language model:
  [Qwen3-4B-Instruct](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit), 4-bit, on Metal through MLX
  (`VECTOR_RELAY_LOCAL_LLM` picks another, `off` turns it off). Constitutions compile through the Claude Code CLI on
  the server while Gemini is out (`claude -p`, no tools; `VECTOR_RELAY_CLAUDE=off` turns it off), or through the local
  model without it, checked by the same parser. Rows with images or video go to
  [Qwen2.5-VL-3B](https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-4bit) (4-bit, MLX), one row at a time.
- **One run at a time, one GPU user at a time.** Runs wait in line (the run page shows the place and about how long),
  and every GPU call (the encoders, Kev, Whisper, the local models) takes one lock, with MLX held to 4 GB: macOS 15.0's
  GPU driver can panic the machine when one process uses Metal from several threads at once.
- **Trusted on every answer.** A model is trusted only once it agrees with Gemini on the rows it was sure of, overall
  and for each answer: a yes/no rule must also have been right on at least 5 yeses, so a rule that mostly says no
  can't earn trust from its noes alone.
- **Calibrated once when Gemini is out.** The local language model is slow (about a second a row), so it is not asked
  for every row: it labels one batch of 128 rows per rule, the rule's model learns them, and the model answers the rest. Trust
  is still earned only against Gemini, so these answers are used unchecked until Gemini is back.
- **Live data, from Python.** `vr.Live(client, "name", "what to keep, in plain language")` compiles the constitution once,
  saves the DQL next to your code as `name.dql` (edit it by hand; delete it to compile again), and creates a project
  of that name on the dashboard, with the stream's usage. `live.run(rows, on_row=train_step)` sends rows in batches and
  calls your hook with each kept, transformed row. Images, audio and video go in as bytes or PIL images; name their
  columns with `types={"call": "audio"}`.
- **Row limit.** Every project, live or not, processes at most 1,000,000 rows on this server (`VECTOR_RELAY_MAX_ROWS`).
- **Two-stage pipeline.** Filtering and making new columns are separate stages. While the new columns of one batch are
  being written (a summary, a category), the next batch is already being filtered, so filtering never waits on columns.
  Batches still finish, and are written out, in order.
- **PyTorch and Hugging Face.** Read results as a PyTorch `IterableDataset`, download Parquet or JSONL, or push the result to the Hugging Face Hub with your token.
- **Dashboards.** Rows processed per day, kept and dropped, who decided (models or Gemini), Gemini requests, tokens and
  estimated spend, per project and for the whole account, against what Gemini alone would have cost.
- **Streamed from the Hub and back.** Datasets are never copied to the server: each run streams rows from Hugging Face,
  and kept rows are uploaded to your output dataset on the Hub as Parquet shards of 1,000 while the run goes. Without an
  output dataset, up to 5,000 kept rows per run stay on the server to download. Decision models, statistics and a
  25-row sample per project are the only things stored locally. The only outside calls are to the Gemini API, the Agent
  Knowledge Protocol for factuality checks, Hugging Face, and Resend for the contact form.
- **Invitation only.** Sign-in needs an access password, and a separate guest password gives limited access (1,000,000 rows
  per project and a daily Gemini spending limit) with four starter datasets ready to filter: reviews, texts in
  twenty languages, photos and sounds.

## How the loop works

```
stage one, filtering (a batch ahead):
    code rules (comparisons, LENGTH, WORDS, IN) on every row
    for each rule that needs judgment, on the rows still undecided:
        trusted model?  encoder head (or Kev, for rules the encoder couldn't learn) answers where it is sure
        the rest, plus a few random audits  ->  Gemini, 8 rows per request
            rate-limited?  the rule's model answers at once; if it has learned nothing yet, the local Qwen3-4B
                           labels one batch (128 rows) per rule, the model learns them, and answers the rest
        Gemini's answers  ->  a background sample the rule's models read, are scored on, then learn from
stage two, new columns (for the kept rows, while stage one filters the next batch):
    BOOLEAN / NUMBER / CATEGORY: the same model-then-Gemini path;  TEXT: Gemini
    write the batch to the Hub, in order
```

A model may answer only when it has seen at least 32 labels, has been checked on at least 20 rows it was sure of,
agrees with Gemini on at least 92% of them, and is at least 90% confident in the row at hand. Trusted models still send
15% of their answers to Gemini (3% once they agree on at least 97% of 100 or more rows) so that their score stays honest.

## Run it

You need Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 20 or later, and a Gemini API key from
[Google AI Studio](https://aistudio.google.com/).

```bash
git clone https://github.com/SergiuDeveloper/vector-relay && cd vector-relay
uv sync
(cd web && npm install && npm run build)
export GEMINI_API_KEY=...            # or store it in the macOS Keychain under GEMINI_API_KEY
export VECTOR_RELAY_PASSWORD=...           # the access password
export VECTOR_RELAY_JUDGE_PASSWORD=...     # optional: a guest password with limits
export RESEND_API_KEY=...                  # optional: email contact-form messages through Resend
export VECTOR_RELAY_CONTACT_TO=...         # optional: the address they go to
./run.sh                             # http://127.0.0.1:8600
```

The first run downloads Kev-0.8B with its Qwen3.5-0.8B base (about 2 GB), CLIP, CLAP and multilingual-e5-small.

Settings, all optional, as environment variables: `VECTOR_RELAY_DATA` (where everything is stored, default `./data`),
`VECTOR_RELAY_GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `VECTOR_RELAY_AKP_MCP`, `VECTOR_RELAY_KEV` (the decision model, default `jaredpalmer/kev-0.8b`), `VECTOR_RELAY_TEXT_ENCODER`,
`VECTOR_RELAY_IMAGE_ENCODER`, `VECTOR_RELAY_AUDIO_ENCODER`, `VECTOR_RELAY_CONTACT_FROM`.

## Python library

```bash
pip install "vector-relay[torch,hf] @ git+https://github.com/SergiuDeveloper/vector-relay#subdirectory=sdk"
```

```python
import vector_relay as vr, torch

client = vr.Client(api_key="vr_...", base_url="https://your-vector-relay-server")

project = client.create_project("HuggingFaceFW/fineweb-2", config="ron_Latn", max_rows=20_000,
                                 output="you/romanian-science", hf_token="hf_...")   # kept rows stream to the Hub
client.compile(project["id"], "Keep factual pages about science, at least 500 characters long.")

job = client.run(project["id"])
job.wait(progress=lambda j: print(j["rows_done"], j["kept"]))
loader = torch.utils.data.DataLoader(job.torch(), batch_size=32)
job.push_to_hub("you/romanian-science", private=True)

```

Create API keys on the website under **API keys**. The REST API is documented at `/api/docs` on any VectorRelay server.

## Repository

```
server/            FastAPI server
  dql.py           the DQL grammar, parser, schema check and reference
  compiler.py      constitution -> DQL with Gemini, checked by the parser
  engine.py        the loop: three-valued filter evaluation, models first, Gemini where unsure
  decision.py      the shared decision models: Kev heads and encoder ensembles, trust, audits, replay buffers
  sharing.py       one model for rules worded differently that mean the same
  dedup.py         DEDUP: near-duplicates by embeddings, remembered across restarts
  kev.py           Kev-0.8B as the backbone of the text rules (MLX on Apple Silicon, PyTorch elsewhere)
  encoders.py      local text, CLIP image and video, and CLAP audio encoders, with a feature cache
  data_io.py       streaming rows from Hugging Face
  teacher.py       Gemini: packed structured requests and AKP checks over MCP
  jobs.py          background runs; kept rows uploaded to the Hub in shards as they are found
  app.py           the HTTP API, sign-in, analytics
  seed.py          the starter datasets
web/               the website (React, Vite, Tailwind)
sdk/               the Python library (vector-relay)
```

## What was built for the Gemini hackathon

Everything in this repository was written during *Build the future with the Gemini API* (31 December 2026 to
10 January 2027). It uses, without changing them: the Gemini API (`google-genai`), the public MCP server of the
[Agent Knowledge Protocol](https://github.com/SergiuDeveloper/agent-knowledge-protocol) (an existing open project by
the same author, MIT), the open models [`jaredpalmer/kev-0.8b`](https://github.com/jaredpalmer/kev) (Apache-2.0, by
Jared Palmer, on `Qwen/Qwen3.5-0.8B-Base`, Apache-2.0; `server/kev.py` loads it the way Kev's own code does),
`intfloat/multilingual-e5-small` (MIT), `openai/clip-vit-base-patch32` (MIT) and `laion/clap-htsat-unfused` (Apache-2.0),
and open-source libraries listed in `pyproject.toml` and `web/package.json`. The starter datasets, streamed from the
Hub, are Yelp Review Full, papluca/language-identification, CIFAR-10 and ESC-50.

## License

MIT, © 2027 [Sergiu Nistor](https://sergiu-nistor.com).

## Videos

`video/` films the live site in headless Chrome. The pointer really clicks and types, in time with an ElevenLabs
narration, and the voice is mixed over a generated music bed. Waits such as a dataset loading or a run going are cut out.

```bash
python3 video/music.py 95            # music bed, shared by every video
python3 video/narrate.py promo       # video/scripts/promo.json -> narration with word timings
node video/engine.mjs promo          # video/scenes/promo.mjs -> video/build/promo/promo.mp4
```

The ElevenLabs key comes from `ELEVENLABS_API_KEY` in the environment or the macOS Keychain. The scene signs in with
`VIDEO_EMAIL` / `VIDEO_PASSWORD`. Copy the result to `web/public/video/` to show it on the front page.
