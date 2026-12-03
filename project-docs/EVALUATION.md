# Retrieval evaluation

Compares the three retrieval modes of the MCP server (`vector`, `bm25`, `hybrid`) on two
small labelled sets over this repo's own docs (33 chunks, k=4). Hybrid fuses the FAISS
ranking and a BM25 ranking with Reciprocal Rank Fusion.

A query counts as a hit if one of the top-k chunks comes from the expected source file
and contains the expected phrase. MRR is the mean of 1 / rank of the first hit.

Reproduce with:

```bash
uv run python -m ragmesh.ingest
uv run python eval/run_eval.py --k 4
uv run python eval/run_eval.py --k 4 --questions eval/questions_keyword.json
```

## Paraphrased questions (`eval/questions.json`, 20 questions)

| Mode | Hit@4 | MRR |
|---|---|---|
| vector | 0.80 | 0.671 |
| bm25 | 0.65 | 0.463 |
| hybrid | 0.90 | 0.633 |

## Keyword-style queries (`eval/questions_keyword.json`, 14 queries)

Exact identifiers and commands, such as `jlowin`, `2025-03-26` and `RAGMESH_MCP_SERVER_URL`.

| Mode | Hit@4 | MRR |
|---|---|---|
| vector | 0.86 | 0.738 |
| bm25 | 0.93 | 0.929 |
| hybrid | 0.93 | 0.839 |

## Caveats

- Both sets are small. One question is worth 0.05 on the first set and about 0.07 on the
  second, so a gap of one or two questions is within noise.
- The corpus matters as much as the retriever. Rewriting the README changed the index
  from 27 to 36 chunks, and with the same code, vector hit@4 on the first set moved from
  0.85 to 0.80 and hybrid from 0.85 to 0.90. That is why the results live in this file
  and not in the README: the README is part of the indexed corpus.
- The keyword set was written after seeing the first results, as a stress test for the
  case hybrid search is meant to help.
- One keyword query (`Pinecone Weaviate`) was missed by all three modes in every run.
  The expected phrase may sit in a different chunk, so this may be a labelling issue.
- The eval measures retrieval only, not the quality of the final answers.

## Summary

On the paraphrased set, hybrid had the highest hit rate (18 of 20 questions, against 16
for vector and 13 for BM25), but vector had the better MRR (0.671 against 0.633). On the
keyword set, BM25 and hybrid tied on hit rate (13 of 14) and both beat vector (12 of 14),
with BM25 ahead on MRR (0.929 against 0.839). Hybrid was the only mode at or near the top
hit rate on both sets, but with differences of one or two questions on sets this small,
this is a pattern, not proof.