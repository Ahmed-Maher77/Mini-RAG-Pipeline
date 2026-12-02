# Labeled Evaluation Query Set (`eval/queries.json`)

This directory contains a small labeled evaluation set built from the repository's own knowledge base (`data/AI-Art-Joanna-Zylinska.pdf`) for measuring retrieval quality (MRR and Recall@k) and tuning chunk size / overlap. The evaluation script reports the query count from the data file.

## Who wrote the queries and labels

The git history does not record who authored `queries.json`. The queries and gold passages were drafted during this build with AI assistance and spot-checked against the PDF; they were not independently written or verified by a human annotator, so treat them as a small, informal sample.

## How the query set was labeled

1. **Passage sampling**: Narrative elements were extracted from the repository PDF using `minirag.elements.partition_pdf_file` with Unstructured's local fast strategy, then sampled across the document to cover front matter, main chapters, figure captions, and back-cover text.
2. **Gold passage selection**: For each sampled element, a verbatim, contiguous substring (`gold_passage`) was selected that uniquely states a concrete fact, claim, or reference and fits within the smallest chunk size used by the evaluation grid.
3. **Query authoring**: One natural-language question (`query`) was written per passage without copying rare formatting artifacts such as PDF line-break hyphens, paired with the page number and source filename from the element metadata.
4. **Relevance judgment**: In `scripts/evaluate.py`, a retrieved chunk is marked relevant if the whitespace- and case-normalized `gold_passage` appears as a substring of the normalized chunk `page_content`. Each query has one gold passage, so Recall@k is one when a chunk containing the gold passage appears in the top k results and zero otherwise. MRR is the mean reciprocal rank of the first matching chunk.
