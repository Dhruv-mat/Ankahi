# Vaani (ARTPARK-IISc) for Hindi stage-1 LoRA

Checked 2026-11-29 with the project HF token (access already granted on this account).

## Repos
| Repo | Gated | What |
|---|---|---|
| `ARTPARK-IISc/Vaani` | auto | full corpus (audio + `isTranscriptionAvailable` flag), 19 329 files |
| `ARTPARK-IISc/Vaani-transcription-part` | auto | **transcribed speech only**, 2122.20 h, 86 languages, per-language configs `audio/<Language>` with train / validation / test parquet shards. Used here. |
| `ARTPARK-IISc/Vaani-Atypical-Speech-Corpus`, `Vaani-Benchmark-V1.0`, `Vaani-Noise-Event-Dataset` | auto | not used |

Access: "auto" gating = click-through form (name, country, company, purpose: Research / Academic / Commercial / Education).
This account already had access (a parquet shard downloaded with `HF_TOKEN`); a fresh account must open
https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part while logged in and accept the form.

## Licence (verbatim from the dataset cards, YAML front matter of both READMEs)
`license: cc-by-4.0`

CC-BY-4.0 allows commercial use with attribution. Attribution required: cite "VAANI: Capturing the language landscape for an
inclusive digital India" (Pulikodan et al., arXiv 2603.28714). The card asks users to cite it. The card has no other
terms text; the gate form only records the intended use.

## Hindi subset
- Config `audio/Hindi`: **1003.78 h** transcribed. train 424 964 utts (~88 GB parquet-embedded, 177 shards of ~475 MB ~ 4 h each),
  validation 119 001 utts (52 shards), test 117 628 utts (52 shards). Total download if everything: 114.9 GB (we do not).
- Columns: `audio` (wav bytes + original file name, 16 kHz mono), `language`, `gender`, `state`, `district`, `transcript`, `referenceImage`.
  There is **no speaker column**; the original file name carries a speaker/session token
  (`IISc_VaaniProject_<S|M|K>_<State>_<District>_<speaker token>_<image id>_..._<start>_<end>.wav`), which we parse as the speaker id.
- Content: people describe a photo (spontaneous, mostly close/phone mic, noisy), 1-25 s, mean ~5-8 s. Shards are sorted by state/district,
  so shards are picked spread out (train 0, 60, 120, 170 = Goa, Chhattisgarh, Arunachal Pradesh, Madhya Pradesh, Uttar Pradesh).

## Transcript format and our cleaning
Raw examples:
`<noise> ... [breathing] बहुत सारे लाइटो और लैम्पो {lamp} से सजाया गया है। </noise>`
- Devanagari for Hindi; English loanwords are transliterated to Devanagari, followed by the English word in `{braces}` -> braces removed.
- Event tags: `<noise> ... </noise>`, `<pause>`, `<horn>`, `<static_noise>`, `<talking>` (open/close pairs wrapping speech or alone) -> tag markers removed, inner text kept;
  `[breathing]`, `[lip_smack]` etc. -> removed.
- `[unintelligible]` (transcript is known-incomplete) and `--` (cut-off word) -> **utterance dropped**.
- After cleaning: any leftover Latin letter or ASCII digit -> dropped; fewer than 2 words -> dropped; chars/second outside 2.5-25 -> dropped.
- Then `ankahi.asr.metrics.normalize(text, "hi")` (NFC, lowercase, punctuation + danda -> space, nukta stripped). Training labels are in this normalised form, so
  training targets and evaluation use the same normalisation.
Code: `clean_transcript` in `scripts/asr_vaani_prep.py` (unit-tested in `tests/test_asr_lora.py`). About 23% of raw Hindi rows are dropped by these rules.

## Selected data (this run; local only, `data/vaani/`, gitignored)
See `data/vaani/manifest.csv` and `docs/asr-notes.md` ("Vaani stage-1") for the numbers.
Downloaded: 4 train shards + 1 validation shard (about 2.0 GB parquet), 550 MB of 16 kHz wavs written. Dev speakers are disjoint from every speaker present
in the 4 downloaded train shards (enforced in the prep script). Speaker identity is a file-name proxy, so "speaker-disjoint" is best effort.

## XL selection (2026-11-29, `VAANI_HI_XL`)
Downloaded 16 more train shards (8 14 22 30 36 48 72 84 96 100 108 112 132 144 156 164) next to 0 60 120 170, 7.9 GB total of the 20 GB cap; validation shard 0 unchanged. Built with
`asr_vaani_prep.py build-xl` into `data/vaani/manifest_xl.csv` (18.0 h train, 13 645 utts, 4 586 speaker tokens, same cleaning, same 208 dev clips). Code-mixed = raw transcript has a `{Latin gloss}`
(annotator marker; 65.7% of clean candidates) or a Devanagari English-loanword-list hit (22 utts); code-mixed utts are taken first up to 50% of hours (achieved 9.0 h = 49.9% by hours).
Details and the training result: `docs/asr-notes.md` ("Vaani stage-1 XL").
