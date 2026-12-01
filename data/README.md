# Released data

What we built on top of [SemEval-2023 Task 3](https://propaganda.math.unipd.it/semeval2023task3/)
(English, French, German, Italian, Polish, Russian). The articles and the SemEval gold labels
are not redistributable: obtain the dataset from the task organisers
(`diagnose_sae.semeval.articles` reads it). Everything here refers to articles by id and to spans
by character offsets. `MANIFEST.json` lists every file's sha256 and the sources it was built from.

## `splits/folds.json`

Article-grouped cross-validation folds: 4 folds × 3 repeats, seed 0. For each part and
language: `uuids`, `assignments[r][i]` (the fold of `uuids[i]` in repeat `r`) and
`duplicate_clusters` (near-duplicate articles, kept in one fold).

| part | documents | used for | stratified on |
|---|---|---|---|
| `gold` | 1,592: subtask-1 train + dev | genre, framing, persuasion (documents and spans) | genre |
| `topic` | 1,926: train + dev + test | topic, language ID | topic |

Topic uses more documents because the train + dev articles lack whole topic classes (English
train + dev has no COVID-19, Russia-Ukraine War or Abortion article). Its documents include
all 1,592 of `gold`, so paired comparisons across tasks can use those. A span inherits its
article's fold. The stratification labels are not included (SemEval gold).

## `topic_labels.tsv`

SemEval releases no gold for its topic subtask, so the topic labels are ours: an LLM ensemble
over all 1,926 articles.

| column | meaning |
|---|---|
| `id`, `language`, `split` | article id, language, SemEval split |
| `muse`, `qwen`, `deepseek` | each annotator's label (empty if its answer could not be parsed): Muse-Glimmer-30B, Qwen3.8-27B, DeepSeek-V4-Flash. The model the paper analyses is not among them |
| `claude` | the adjudicator's label, only for articles where the three did not all agree |
| `agree` | size of the largest agreement among `muse`, `qwen`, `deepseek` (3 = unanimous) |
| `label` | the final label: the unanimous one, otherwise the adjudicator's |

The annotators' reasoning is not released: it paraphrases and quotes the articles.

## `label_words.yaml`

The label set of each task and the surface form the prompts use (`prompt_form`: underscores
become spaces). Persuasion has 23 techniques, each with its parent among the six SemEval
categories; the analyses work at parent level.

## `span_pools/`

Negative spans for the span-presence analysis, one JSON object per line: `id`, `lang`,
`split`, `article_uuid`, `char_start`, `char_end`, `source`, `label`.

- `random.jsonl`: unannotated spans matched to the gold spans on article, token length and
  word boundaries, at least 20 characters from every gold span.
- `deepseek_fp.jsonl`: spans DeepSeek-V4-Flash marked as persuasive that lie at least 20
  characters from every gold span; `label` is the technique DeepSeek gave. 2,945 spans, train and
  dev. They are not annotated: they are negatives by the SemEval annotation, which the analysis takes
  as given, and a strong model's guesses at persuasion, so the harder of the two pools.

Offsets follow the SemEval span files: they index the subtask-3 article file with its
carriage returns counted. Show them with `diagnose_sae.semeval.articles.Article.marked`, which
converts them to the text without `\r` (docs/apply_to_your_task.md, "Implementation notes: Data").

## `probe_orders/fold_probes.json`

The probe arm of the reason rung (`experiments/18_reason.py`): for each cell (`<task>/<scope>`: genre, topic and
framing per language, language ID pooled) the feature ids of the paper's per-fold L1 probe on the SAE latents,
ranked by max |coefficient|, top 50, one order per split of fold assignment 0. Feature ids only; `_provenance`
describes the probes and names the source files with their sha256.

## `prompts/`

The paper's prompt texts. `templates.yaml`: per task, the document templates by id (the `{article}` slot is
filled with the text). `manual.yaml`: per task, the instruction and, per label, a definition and an example,
from which `diagnose_sae.prompts.manual_block` builds the manual at the four levels (none, names, definitions,
full). `span_questions.yaml`: the 23 technique questions of the span one-vs-rest rows, asked about a marked
span after the full persuasion manual. Read by `diagnose_sae.semeval.prompts`.

## Licence

Our files: CC BY 4.0. Whether ids and character offsets of SemEval articles may be shared is
being confirmed with the task organisers.
