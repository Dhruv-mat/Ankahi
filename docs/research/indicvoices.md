# AI4Bharat IndicVoices (Hindi) for stage-1: access check, 2026-11-29

## Repo
`ai4bharat/IndicVoices` on Hugging Face (case-insensitive alias `ai4bharat/indicvoices`). `IndicVoices-R` does not exist (404; that is a TTS release elsewhere).
Gated: **`auto`** (click-through form). Parquet layout `hindi/train-000NN-of-00082.parquet` (82 shards, ~470 MB each) + `hindi/valid-00000-of-00001.parquet`; whole Hindi config 46.4 GB.
Columns: `audio_filepath`, `text`, `duration`, `lang`, `verbatim`, `normalized`, `speaker_id` (a real speaker column, unlike Vaani), `scenario` (read / extempore / conversational), `task_name`, gender, age_group, state, district, ...

## Licence (verbatim from the dataset card)
YAML front matter `license: cc-by-4.0` and the card's "License" section: "This dataset is released under the CC BY 4.0." (https://creativecommons.org/licenses/by/4.0/).
So attribution is required (cite Javed et al., "IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages", Findings of ACL 2024, arXiv 2403.01926); commercial use is allowed. No non-commercial clause.

## Access status for this project's token: NOT GRANTED
Listing the repo works, but downloading any file returns `403 GatedRepoError: Access to dataset ai4bharat/IndicVoices is restricted and you are not in the authorized list.`
Nothing was downloaded; IndicVoices is not in the VAANI_HI_XL mix. I did not submit the form myself (it records a name and intended use on the user's behalf).

### What the user must click
1. Log in to huggingface.co as the account that owns `HF_TOKEN` in `.env`.
2. Open https://huggingface.co/datasets/ai4bharat/IndicVoices and press "Agree and access repository" on the form (auto-approved).
3. Tell the orchestrator; then `py -3.11 -m uv run python scripts/asr_vaani_prep.py` can be extended to pull the Hindi `valid` shard + ~6 train shards (~3 GB; 20 GB cap respected) and the mix rebuilt.
If access is granted later, plan: use `text` (or `normalized`), keep `extempore`/`conversational` scenarios, drop clips > 25 s or with chars/s outside 2.5-25, hold out its own `valid` shard speakers as a second dev set, use `speaker_id` for disjointness.
