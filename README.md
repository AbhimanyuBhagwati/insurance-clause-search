# Insurance clause search

**Find the right policy clause from everyday words.** A customer writes "my basement filled with water". The policy says "direct physical loss by or from flood". One small matrix, trained in four seconds, closes most of that gap.

[![Don't redraw the map. Move the message.](films/poster.jpg)](films/2a-same-claim-different-words.mp4)

## Results

How often the right clause is among the top five, on 381 situations the system had never seen:

| Method | Policy words | Everyday words |
|---|---|---|
| Keywords (BM25) | 89% | 49% |
| Embeddings (bge-small) | 90% | 59% |
| Embeddings, message rewritten by a language model | 88% | 60% |
| **Embeddings + this matrix** | **94%** | **75%** |

The matrix adds 16.5 points (95% interval 11.8 to 21.3). It is 576 KB, and the documents never have to be embedded again.

**The honest part:** those messages were written by a language model. On messages from a *different* writer, the gain was smaller: 43% to 49%. Train it on your own messages.

![Right clause in the top five, policy words against everyday words, for three embedding models](paper/figs/gap.png)

## How it works

```mermaid
flowchart LR
  P[64 public flood and crop policies] --> C[3,749 clauses, near copies grouped]
  C --> E[Embeddings: BERT in Rust on the Mac GPU]
  M[Claim in everyday words] --> Q[Embed]
  Q --> A["Adapter: q + Wq, one 384 x 384 matrix"]
  A --> S[Nearest clauses]
  E --> S
  L[Local language model] -. "writes training claims, two wordings each" .-> T[Train W on the CPU]
  T -.-> A
```

| File | Contents |
|---|---|
| [`corpus.rs`](crates/clause/src/corpus.rs) | Splits the policies into clauses and groups near copies |
| [`adapter.rs`](crates/clause/src/adapter.rs) | The matrix and its training: loss, gradient and Adam, written by hand |
| [`main.rs`](crates/clause/src/main.rs) | Compares all methods |
| [`embed`](crates/embed/src) | Runs BERT models in Rust |

## Quick start

You need an Apple Silicon Mac, [Rust](https://rustup.rs) 1.88 or newer, and Python 3. The policies and the claims are included. `setup.sh` downloads three embedding models (about 650 MB).

```bash
./setup.sh
```
```bash
cargo build --release
```
```bash
target/release/clause eval
```

This trains the matrix and compares the methods (all rows above except the rewritten message). No language model is needed. It also writes new files to `results/`; `git checkout results` brings the published ones back.

<details><summary><b>Write new claims, or add the rewriting baseline</b></summary>

```bash
./serve.sh
```
This starts the language model with [vLLM](https://github.com/vllm-project/vllm) on port 8100. On a Mac it needs the [vllm-metal](https://github.com/vllm-project/vllm-metal) plugin. Keep it running and use a second terminal.

```bash
target/release/clause claims
```
```bash
target/release/clause eval --rewrite
```
</details>

## Good to know

- Accuracy was still growing at 630 training situations. With 25 it already helped a little.
- For a large index, embed with Python. On the same GPU, [sentence-transformers](experiments/st_embed.py) handled 339 texts per second against 180 for this Rust program. Rust used less memory (296 against 755 MB) and started in 0.2 seconds instead of 5.6.
- It finds clauses. It does not decide claims.

## Learn more

- **Paper:** [paper/paper.pdf](paper/paper.pdf)
- **Short films** (3 minutes each): [the idea](films/2a-same-claim-different-words.mp4), [how it was built](films/2b-a-small-matrix-in-rust.mp4)
- **Lessons:** [3. Embeddings: meaning as geometry](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/03-embeddings.mp4) · [8. A matrix that translates](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/08-a-matrix-that-translates.mp4) · [9. Honest tests, small vectors](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/09-honest-tests-and-small-vectors.mp4) · [20. Inside the encoder](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/20-inside-the-encoder.mp4) · [21. One training step, by hand](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/21-one-training-step-by-hand.mp4) · [22. Numbers in silicon](https://github.com/AbhimanyuBhagwati/rag-in-rust-course/releases/download/v1.0/22-numbers-in-silicon.mp4)

## The whole series

| Repository | What it is |
|---|---|
| [table-aware-chunker](https://github.com/AbhimanyuBhagwati/table-aware-chunker) | Cut documents without separating a number from its meaning |
| [insurance-clause-search](https://github.com/AbhimanyuBhagwati/insurance-clause-search) | Find the right clause from everyday words |
| [permission-aware-vector-search](https://github.com/AbhimanyuBhagwati/permission-aware-vector-search) | Search a million documents, return only what the user may read |
| [resume-ranker-audit](https://github.com/AbhimanyuBhagwati/resume-ranker-audit) | Does a ranker judge fit, or only recognize resumes? |
| [rag-release-gate](https://github.com/AbhimanyuBhagwati/rag-release-gate) | Stop chatbot updates that make answers worse |
| [rust-next-to-python](https://github.com/AbhimanyuBhagwati/rust-next-to-python) | The same programs in both languages, measured |
| [rag-in-rust-course](https://github.com/AbhimanyuBhagwati/rag-in-rust-course) | 46 videos and a handbook that explain all of it |

## About this project

Built by Abhimanyu Bhagwati with an AI coding agent (Claude Code). The paper is not peer reviewed. All timings are from one laptop, an Apple M3 Max with 36 GB; yours will differ.

Code: [MIT](LICENSE). The policies in `data/insurance` are United States federal regulations (44 CFR part 61, 7 CFR part 457) from [ecfr.gov](https://www.ecfr.gov), which are in the public domain.
