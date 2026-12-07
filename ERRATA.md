# Errata

Errata, 2026-11-10, updated 2026-12-03. Applies to chapters published before the date of each correction; corrected in the republished Chapters 1 (2026-11-18), 2 (2026-12-03), 4, 5 (2026-12-03), 6 (2026-12-03), 7 (2026-12-03), 8 (again 2026-11-29, and 2026-12-02), 9 (2026-11-29), 10 (again 2026-11-18, 2026-11-28, 2026-11-29, 2026-12-02, and 2026-12-03), 11 (2026-11-29, 2026-12-02, and 2026-12-03), 12 (2026-11-23), 14, 15 (2026-11-29), and 16, and Appendix A (2026-11-18, again 2026-11-23).

## Chapter 1: Introduction to Recommender Systems

- **Figure 1.2.** The caption cites Grainger et al. (2024), AI-Powered Search. That book is now in the References: Grainger, T., Turnbull, D., and Irwin, M. (2024). AI-Powered Search. Manning.
- **Section 1.7.** The roadmap sentence for Chapter 12 now says the chapter explores generative AI for recommender systems, including large language models and models trained on behavior sequences.
- **Section 1.7.** The roadmap sentence for Chapter 15 now covers monitoring, reliability, and retraining, matching the chapter's title.

## Chapter 2: Designing the Multi-Stage Recsys Architecture

- **Section 2.7 (2026-12-03).** The summary heading was numbered 2.9. It is now 2.7. Sections 2.4.5 through 2.4.8 are unchanged.

## Chapter 4: Scalable Data Pipelines and Feature Management

- **References.** The entry for Shukla et al. (2023), "D3: An Automated System to Detect Data Drifts," now lists all five authors (Shukla, A., Nath, K., Vats, N., Tatipathri, V., and Jagannathan, D.) and links to https://www.uber.com/us/en/blog/d3-an-automated-system-to-detect-data-drifts/.

## Chapter 5: Retrieval: Finding Candidates at Scale

- **Section 5.3.1.** Typo corrected ("Searcch").
- **Section 5.2 (2026-12-03).** The chapter now has the heading 5.2 Rule-Based and Heuristic Retrieval: Popularity, Recency, and Business Rules, placed before 5.2.1. Sections 5.2.1 through 5.2.3 are unchanged.

## Chapter 6: First-Stage Ranking: From Candidates to a Shortlist

- **Section 6.2.2, XGBRanker example.** The `fit` call now monitors the validation set (`eval_set=[(X_val, y_val)], eval_group=[val_groups]`) rather than the test set, matching the pointwise example in Section 6.2.1 and the companion code. Evaluating on the test set during training lets test data influence model selection.
- **Section 6.3.1, historical aggregate features.** The text and code snippet were corrected. Aggregates such as a user's average completion rate are computed from the same column as the label. Fitting them on the training rows and then applying them to those same rows puts each row's own label into its features. Training rows now take statistics from an earlier history window, and validation and test rows take statistics from the training window. The companion code applies the same rule: no row's aggregates come from its own window or a later one (see the Chapter 6 design notes).
- **Section 6.4.3.** The note on the Yambda tutorial's split is now ordinary text rather than an author's note: the tutorial uses the Global Temporal Split (GTS) protocol from the Yambda paper, with 300 days of training data, a 30-minute gap to prevent leakage, and 1 day of test data.
- **Figure 6.1 (2026-12-03).** The caption prefix is now Figure 6.1:. The rest of the caption is unchanged.

## Chapter 7: Second-Stage Ranking and Multi-Task Learning

- **Section 7.10.2, artifact handoff.** The pre-computed predictions are now described as two files: `val_predictions.parquet` (validation set), for iterating on value function weights and calibration, and `predictions.parquet` (test set), for reporting the chosen configuration once. The companion code exports both.
- **Figures 7.1, 7.2, and 7.3 (2026-12-03).** The caption prefixes are now Figure 7.1:, Figure 7.2:, and Figure 7.3:. The rest of each caption is unchanged.

## Chapter 8: Value Functions: From Scores to Decisions

- **Section 8.2.3.** Weight configurations should be explored on the validation predictions file (`val_predictions.parquet`), with the test predictions file (`predictions.parquet`) kept for reporting the chosen weights.
- **Section 8.9.4.** The text now tells the reader to run the end-to-end evaluation on the test set predictions and report the results, with weights fixed in advance and any weight tuning done on the validation predictions. No script in the companion code reports this evaluation automatically.
- **Section 8.9.5 (2026-11-29).** The tutorial takeaways no longer report measured diversity or ranking effects. The companion code records the MMR sweep, artist pacing beside embedding-based MMR, and the comparison of the full pipeline with the raw model scores.
- **Figure 8.1 (2026-12-02).** The multi-task outputs no longer read P(like) and P(dislike). The figure and its caption now read P(like|listen) and P(dislike|listen).

## Chapter 9: Advertising and Retail Media Networks

- **Sections 9.4.9 and 9.7 (2026-11-29).** The ESMM baseline comparison and the federated-learning summary no longer report measured quality. The companion code records how the click-only baseline compares with ESMM, and how the split model compares with training on one party's features alone.

## Chapter 10: Reusable Item Embeddings

- **Section 10.4, model comparison.** RexBERT was pre-trained on about 2.3 trillion tokens in total, including about 350 billion tokens of e-commerce text, not 2.3 trillion e-commerce tokens. Source: Bajaj, R. and Garg, A. (2026). RexBERT: Context Specialized Bidirectional Encoders for E-commerce. arXiv:2602.04605, https://arxiv.org/abs/2602.04605; RexBERT-base model card, https://huggingface.co/thebajajra/RexBERT-base.
- **Sections 10.1, 10.2 and 10.6, cross-references.** Several section numbers were off by one and now match the headings: zero-shot encoders (including text serialization) are Section 10.4, Item2Vec is Section 10.5, contrastive fine-tuning is Section 10.6, and multi-modal fusion (including the Music4all-Onion dataset) is Section 10.7.
- **Sections 10.4 and 10.6, MIND co-click pairs.** Co-click pairs are built from each user's click history, not from single browsing sessions. The co-click evaluation and the contrastive training pairs both use the whole history.
- **Section 10.6.** Co-click pairs teach the model to place articles read by the same person near each other, not that such articles share a topic.
- **Section 10.3.** Dense embeddings are now contrasted with bag-of-words and learned sparse models, whose vocabulary-sized sparse vectors are served from an inverted index. That comparison is in the Appendix on Hybrid Search with Vector Databases (forthcoming).
- **Section 10.7.** The pointer to a discussion of task-aware fusion now refers to the Appendix on Hybrid Search with Vector Databases (forthcoming). Chapter 11 does not contain that discussion.
- Minor wording and punctuation corrections in Sections 10.1, 10.2, 10.3, 10.4 and 10.6.
- **Section 10.4 (2026-11-18).** RexBERT is no longer described as having deep knowledge of product terminology and catalog structure. The sentence now says it has seen far more product terminology than general-purpose encoders, and it cites Bajaj and Garg (2026), now in the References.
- **Section 10.4 (2026-11-18).** The zero-shot SBERT-versus-RexBERT comparison is now attributed to the Appendix on Domain-Specialized Encoders as Sentence-Embedding Models: on Amazon KDD sessions, a general-purpose contrastively trained SBERT model used zero-shot retrieves better than an MLM-only domain model. The appendix also fine-tunes the domain model with a contrastive objective and finds any advantage over a general sibling to be small.
- **Section 10.6 (2026-11-18).** The closing paragraph no longer says this section shows what happens when a contrastive objective is added to the domain model. That comparison is in the same appendix; Section 10.6 fine-tunes SBERT on behavioral pairs.
- **Sections 10.6 and 10.12 (2026-11-28).** Measured outcomes of the contrastive fine-tune are no longer stated in the prose. Section 10.6 now says the companion code trains the encoder on the pairs, scores it on held-out sessions and users, and records the metrics, including the comparison of the saved checkpoint with the zero-shot encoder. The summary says that comparison is in the companion code. The discussion still notes that the zero-shot baseline is strong, that the pairs encode browsing patterns, and that production systems with more interaction data typically see larger gains.
- **Sections 10.4, 10.5, 10.7, and 10.12 (2026-11-29).** Further measured outcomes are no longer stated. Co-click retrieval no longer calls its results modest. Item2Vec and zero-shot SBERT are described as answering different coverage questions, with both comparisons in the companion code. CLIP-style alignment is described as training for cross-modal matching, a different question from co-listening. The summary points the contrastive-versus-masked-language-modeling comparison to the Appendix on Domain-Specialized Encoders as Sentence-Embedding Models.
- **FIGURE 6 (2026-12-02).** The tokenization figure no longer splits the product title into wire, ##less, head, and ##phones, and it no longer shows hashed ID 8234719283746192837. The title stays Wireless Noise-Cancelling Headphones, tokenized as wireless, noise, -, cancel, ##ling, and headphones. The hashed ID is 8734290157823461029, tokenized as 87, ##34, ##29, ##01, ##578, ##23, ##46, ##10, and ##29. The caption is unchanged.
- **FIGURE 11 (2026-12-02).** The Uber Eats panel no longer calls the city models factorization machines, and it no longer says the embeddings are reused for search. The panel now says DeepFM, reused for ranking and fraud detection. The Pinterest panel and both caption paragraphs are unchanged.
- **FIGURE 12 (2026-12-02).** The serve stage and the caption no longer say sub-10ms or under 10 ms. Both now say tens of milliseconds. The rest of the caption, including the production concerns, is unchanged.
- **Figures 10.1 through 10.12 (2026-12-03).** The caption prefixes FIGURE 1: through FIGURE 12: are now Figure 10.1: through Figure 10.12:. The rest of each caption is unchanged, including the 2026-12-02 wording of Figures 10.6, 10.11, and 10.12.

## Chapter 11: User Embeddings

- **Sections 11.3 and 11.7 (2026-11-29).** Measured outcomes for learnable item IDs, LightGCN, and user aggregation are no longer stated. The exercises and the companion code record the comparisons. The summary still says to invest in item embeddings first.
- **FIGURE 6 (2026-12-02).** The caption no longer says the diagram illustrates 1-hop, 2-hop, and 3-hop neighborhoods. It now describes users on the left, articles on the right, and edges for the articles they clicked. The image is unchanged.
- **FIGURE 7 (2026-12-02).** The caption no longer describes message-passing arrows, and the stray leading bracket is gone. It now says LightGCN keeps an embedding at each layer and that the final embedding averages E0 through E3. The image is unchanged.
- **Figures 11.1 through 11.7 (2026-12-03).** The caption prefixes are now Figure 11.1: through Figure 11.7:. The Figure 11.3 caption is no longer wrapped in brackets. The 2026-12-02 wording of Figures 11.6 and 11.7 is otherwise unchanged.
- **Exercise 5 (2026-12-03).** The exercise no longer says to take the SIGIR e-commerce dataset's item vectors from Chapter 7. It now points those vectors to Chapter 5, and it also allows the Yambda item embeddings used in the Chapter 6 and Chapter 7 ranking models. The user embeddings are then added as features to a ranking model. The lift sentence is unchanged.

## Chapter 12: Generative AI for Recommender Systems

- **Exercise 6 (2026-11-23).** The position-bias probe now notes that Appendix D, Section D.6.1, measures a related position effect for typed-decision scorers.

## Chapter 14: Latency Optimization

- **Section 14.9.3.** The opening paragraph now states that Chapter 13's orchestrator already skips a stage when too little budget remains for it. This section treats that skip as the ladder's first level, adds triggers based on load, and measures what each level costs in quality.

## Chapter 15: Monitoring, Reliability, and Retraining

- **Section 15.11 (2026-11-29).** The silent-failure exercise no longer states how pooled AUC, calibration, per-user ranking, and group AUC responded. The design notes record those comparisons for user-level and item-level feature corruption.

## Chapter 16: Experimentation and Bandits

- **Section 16.10.3.** The appendix on agentic research loops is Appendix C. The appendices were re-lettered: A, RexBERT; B, Hybrid Search with Vector Databases; C, agentic research loops; D, structured-output benchmark. The previously listed Superlinked appendix was dropped.

## Appendix A: Domain-Specialized Encoders as Sentence-Embedding Models

- **Title (2026-11-18).** The appendix was retitled from "RexBERT: Turning a Domain-Specialized Encoder into a Sentence-Embedding Model". Its content is unchanged.
- **Section A.3.4 (2026-11-23).** Combining dense and sparse retrieval now points to Appendix B (Hybrid Search with Vector Databases).
- **Section A.6 (2026-11-23).** Combining the encoder with a lexical index, and exact identifier match, now point to Appendix B.
- **Exercise A.3 (2026-11-23).** Hybrid retrieval now stays in Appendix B.
