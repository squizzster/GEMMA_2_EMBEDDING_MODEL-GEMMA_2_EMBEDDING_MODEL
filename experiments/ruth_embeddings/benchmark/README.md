# Ruth adversarial benchmark, version 1

The answer key is [ruth_adversarial_v1.yaml](ruth_adversarial_v1.yaml).
It contains exactly 20 questions, expected answers, required facts, forbidden
overclaims, source excerpts, and sufficient retrieval evidence sets. The only
authority is the supplied local KJV Ruth: four chapters and 85 verses.

The set has three obvious controls, 15 adversarial answerable cases, and two
fully unanswerable controls. Traps include wrong people and scenes, a near-repeat
of dialogue across a chunk boundary, hypothetical versus actual events, temporal
reversals, approximation versus exact quantities, unspecified units, and a
comparison mistaken for a count. The impossible cases ask for an unnamed man's
personal name and an unstated purchase price. Correct source-limited abstention
is the expected answer; no amount of retrieval supplies those missing facts.

The primary agent read the entire book before drafting. Two source/design agents
provided candidate facts and challenges; three agents subsequently reviewed
every final question individually. One final reviewer started with no design
history. Their reports are in [reviews/](reviews/). These are agent reviews,
not a claim of human validation or formal proof. Each reviewer checked the whole
book and the actual chunk boundaries without seeing query retrieval results.

Review caught two misleading gold requirements: RUTH-05 and RUTH-15 initially
demanded a second chunk even though one already answered the question. The
question scope, required facts and gold sets now agree. Original critiques and
resolutions remain in each report's revision history. The final 60 case verdicts
pass; positive evidence covers all eight existing chunks.

`freeze_v1.yaml` binds the benchmark and all three review reports by SHA256.
The freeze records a state before benchmark query embedding, retrieval or
answer-generation evaluation. Document embeddings already existed from the
earlier Ruth experiment. Check the frozen files and local source with:

```bash
uv run python experiments/ruth_embeddings/benchmark/validate.py
```

The validator checks the exact question count/IDs, the two impossible cases,
source/chunk hashes, all quoted excerpts, valid chunk references, absence of
redundant sufficient supersets, current per-case reviews and frozen file hashes.
It does not prove that a natural-language answer is correct; that judgment is
documented in the source reviews. Raw book files and embeddings stay in ignored
`artifacts/`; this authored benchmark, validator and review history are versioned.

For later evaluation, keep these distinctions:

- Submit only the unchanged question to each backend's query encoder. Keep gold
  answers, explanations, tags and chunk IDs out of the query input.
- Sufficient sets use OR between alternatives and AND within an alternative.
  Retrieving one useful chunk may still leave a multi-part question unsupported.
- Score positive evidence on 18 cases. Give the two impossible cases null positive
  retrieval metrics and score correct abstention separately. An empty gold set
  is not an automatic retrieval success.
- Score answer facts and evidence support separately from retrieval. Accept
  correct paraphrases and reject invented precision or wrong entities. A claim
  quoted in order to reject it is not an asserted false answer.
- If answer generation is added, report no-context and full-book answer baselines
  alongside retrieved-context results. Familiarity with Ruth can produce correct
  answers without retrieving the right evidence.
- Eight chunks make this a small exploratory corpus. Top three exposes 37.5%
  of it, and several questions share source passages. Report these limits rather
  than treating the 20 cases as independent generalization evidence.

No model-specific thresholds, query rewrites or score-based gold changes were
used to design this version. Future substantive corrections must be disclosed
and versioned; keep this frozen definition and any results against it intact.

Run one original question against both saved embedding sets:

```bash
uv run python experiments/ruth_embeddings/benchmark/run_question.py RUTH-01
```

This checks the freeze before running, embeds only the unchanged question with
each existing CLI backend, ranks all eight chunks by cosine similarity, then
applies the frozen evidence labels. Query vectors, complete ranked passages,
scores and logs are saved beneath
`artifacts/evaluations/kjv/ruth/<question ID>/<UTC run ID>/`. It does not run an
answer generator. The freeze ledger describes the historical pre-evaluation
state and remains unchanged when results are added. Only original questions
are currently used in testing; any exploratory variants are excluded.

First original Q1 run: `20261027T035052183008Z`. Qwen ranked the required
`Ruth 4:1-13` passage first (cosine 0.607883), followed closely by `Ruth 3:1-15`
(0.607010). Gemma ranked `Ruth 1:1-15` first (0.766030) and the required
`Ruth 4:1-13` second (0.763217). Thus Qwen passes full evidence at top one;
Gemma first passes at top two. Ruth 4:13 supplies the source answer, Boaz.
This run tests retrieval only, with no answer generator, query rewrite or gold
change. One control question does not establish overall model quality, and the
two models' raw similarity scores are not directly comparable.
