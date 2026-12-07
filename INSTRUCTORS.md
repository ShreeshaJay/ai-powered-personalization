# Teaching with AI-Powered Personalization

*AI-Powered Personalization: An Industry Guide to Building Recommender Systems at Scale*, by Shreesha Jagadeesh. First complete edition, November 2026. Chapters 1 to 16 and Appendices A to D.

The PDF is [AI-Powered-Personalization.pdf](AI-Powered-Personalization.pdf). Cite that edition with [CITATION.cff](CITATION.cff). Student cost for the PDF and the companion code is $0.

Page counts below are Version 9 content pages for each part. They are the chapter body, not the combined PDF.

## Audience and prerequisites

The book is for ML engineers and technical product leaders who already know how to build supervised models, and for engineering leaders looking for architectural patterns. It does not teach data-science or deep-learning fundamentals. Coding is not the main focus. A course that uses the labs needs Python and one prior course in which the student has trained a supervised model. Introductory Python with pandas is the floor for a community-college module. Algebra at the level of rates and weighted averages is enough for that shorter module.

DCN-V2, DLRM, MMoE, LightGCN, CUPED derivations, and bandit proofs are out of scope for a community-college module. They belong in the graduate seminar.

## The twenty parts

"CPU-only" means a path the companion README documents. "GPU" means the README states a GPU for the book's full run or for a named optional stage. A teaching profile is a smaller run. Its metrics are not the book's reported results.

Account-gated downloads, all on Tianchi: Ali-CCP (dataset 408), FedAds (dataset 148347), and IJCAI-18 (dataset 147588). Do not make those the first required lab.

| Part | Pages | Dataset the lab uses | CPU-only path | GPU | Depends on | Best fit |
|---|---:|---|---|---|---|---|
| 1. Introduction to Recommender Systems | 15 | None | Reading only | No | None | Both |
| 2. Designing the Multi-Stage Recsys Architecture | 24 | None for a lab. Prose points at Coveo and Yambda | Reading only | No | Ch 1 | Both. Community college: stop after the multi-stage design sections |
| 3. Training Data Collection, Setup and Evaluation | 22 | None for a lab | Reading only | No | Ch 2 | Both. Community college: labels, splits, offline metrics |
| 4. Scalable Data Pipelines and Feature Management | 33 | None | Reading only | No | Ch 2 and Ch 3 | Grad. A capstone can assign the opening case and the feature-store decision as reading |
| 5. Retrieval | 28 | SIGIR e-commerce (Coveo) | `similar_items_retrieval.py`, `personalized_retrieval.py`, `supervised_two_tower.py`. No GPU is stated. No sample flag is documented | No GPU stated | Standalone from the Yambda chain | Grad. The session file is large |
| 6. First-Stage Ranking | 14 | Yandex Yambda, flat 50M | `python train_xgboost.py --sample_frac 0.01` after the files are downloaded | No | Start of the Yambda chain | Grad. Community college only if the files are already on the lab machine and the 1% sample is the assignment |
| 7. Second-Stage Ranking and Multi-Task Learning | 14 | Same Yambda files as Ch 6 | `python train_dcn.py --train_days 30` (or `train_dlrm.py`, or `train_mmoe.py --train_days 30 --use_focal_loss`). Assign one | Not required by the README | Ch 6 data protocol. Writes artifacts Ch 8 loads | Grad |
| 8. Value Functions | 14 | Yambda audio embeddings, artist map, and Chapter 7 outputs | Reranking is CPU once those artifacts exist | No | Ch 7 outputs | Grad |
| 9. Advertising and Retail Media Networks | 27 | Ali-CCP and FedAds. Account-gated | Preprocess at 0.1% (`python preprocess_ali_ccp.py --pct 0.1`, about 42K samples, about 2 minutes). No GPU is stated | No GPU stated | Standalone from Yambda | Grad |
| 10. Reusable Item Embeddings | 34 | MIND, Amazon KDD / Amazon-M2, Music4all-Onion, IJCAI-18 (account-gated), Yambda as a secondary Item2Vec set | Item2Vec (`python item2vec.py --dataset amazon` or `--dataset yandex`) and `python multimodal_fusion.py --mode pca` | CLIP only, for reasonable speed | Ch 11 uses these embeddings as inputs | Grad. Item2Vec or PCA is the CPU lab |
| 11. Reusable User Embeddings | 19 | Amazon KDD and MIND. LightGCN is MIND only: Amazon KDD has no persistent user IDs | `python evaluate_aggregation.py` on a laptop CPU. Small-sample sequence and LightGCN runs can use CPU | Recommended for full sequence and LightGCN training, not for aggregation | After Ch 10 for the embedding inputs. Aggregation and the item-ID sequence variant can learn their own embeddings | Both for aggregation. Grad for sequence models and LightGCN |
| 12. Generative AI for Recommender Systems | 32 | Amazon KDD, Yambda or MovieLens-1M for HSTU, or synthetic data | `python run_pipeline.py --profile synthetic`, or `--profile tiny` | `ranker` and `full` are GPU jobs. Yambda HSTU is marked GPU | Synthetic path has no download | Grad. The weekly lab is synthetic or `tiny` only |
| 13. Online Deployment | 38 | `--profile synthetic` needs no download. `sample` is a Yambda slice. `full` is the full catalog | `python -m pipeline_build.build_artifacts --profile synthetic`, then `python scripts/run_local.py --smoke` | No for synthetic and sample | Builds on the published Ch 5 to 8 code, retrained on Yambda, not on Coveo | Both, using `--profile synthetic` |
| 14. Latency Optimization | 35 | Yambda listens, or `--data synthetic` | `python -m scripts.run_all --quick`. The README says no GPU is needed | No | Exercise 2 Part B can train Chapter 7's DCN-V2. Synthetic data removes the download | Grad. `--quick` is short enough for a community-college demo |
| 15. Monitoring, Reliability, and Retraining | 28 | Yambda 30-day window, or `--synthetic` | `python run_exercise.py --synthetic` | No | Real path retrains the Chapter 6 ranker. Synthetic path does not | Both, using `--synthetic` |
| 16. Experimentation and Bandits | 38 | A/B script: Yambda listens or `--synthetic`. Other scripts are synthetic | `python ab_test_simulation.py --mode all --synthetic`, or `--quick` | No | A/B optionally reads Yambda | Both |
| A. Domain-Specialized Encoders | 20 | Amazon KDD / Amazon-M2 | `python run_all.py --profile cpu_small --runs R0,R1,R2,R3,R4`. Teaching only: about 135 minutes on the 8-core laptop in the README | `gpu_full` is the book's run, about 9.4 L4 GPU-hours for R1 to R4 | Same files as Ch 10. Code is independent | Grad project, not one weekly lab |
| B. Hybrid Search with Vector Databases | 29 | Amazon shopping-queries (ESCI), US English | `python run_cpu_slice.py --output-dir outputs/cpu_slice --device cpu`. README: 78.710 seconds, about 2.04 GiB peak, and these scores are not the book's results | Full catalog is a planning estimate, about 3 to 5.5 L4 hours for S0, S1, S2, and S5 | Standalone. Uses the Ch 5 distinction between sparse and dense | Grad. The CPU fixture is a one-meeting lab |
| C. Agentic Autoresearch | 25 | Synthetic listens, or the Chapter 6 Yambda snapshot | The synthetic sequence in the README. Measured at 22 seconds on CPU. No language-model call and no API key | No | Yambda path imports `code/chapter6_ranking` | Both for the synthetic exercise |
| D. Benchmarking Structured-Output Scorers | 25 | Shipped replay pack. Optional D.2 uses ESCI | `python replay_scores.py verify`. Exit 0 is the pass. No GPU, no API key, no model weights | D.2 is optional, one GPU | Standalone for D.1 | Grad. D.1 is the applied-LLM drop-in |

Chapters 6, 7, 8, 13, 14, 15, and 16, plus the Yambda path in Appendix C and the HSTU path in Chapter 12, share Yambda. Chapter 5 is a different dataset (SIGIR e-commerce / Coveo). Chapter 13 retrains retrieval on Yambda. It does not serve the Coveo model.

## CPU-only compute

Graded work uses a laptop CPU or a free Colab CPU runtime. A free Colab GPU is not a course requirement. Run each command from the folder in the first column.

Teaching profiles are not the book's reported results. Several READMEs already print numeric results. Grade the workflow: the student names the profile, the hardware, and the baseline, and says whether the run is a teaching slice. Do not grade students on matching a number the repository already prints.

| Folder | Entry command |
|---|---|
| `code/chapter6_ranking` | `python train_xgboost.py --sample_frac 0.01` |
| `code/chapter7_advanced_ranking` | `python train_dcn.py --train_days 30` |
| `code/chapter12_llms_for_recs` | `python run_pipeline.py --profile synthetic` |
| `code/chapter13_deployment` | `python -m pipeline_build.build_artifacts --profile synthetic` then `python scripts/run_local.py --smoke` |
| `code/chapter14_latency` | `python -m scripts.run_all --quick` |
| `code/chapter15_recsysops` | `python run_exercise.py --synthetic` |
| `code/chapter16_experimentation` | `python ab_test_simulation.py --mode all --synthetic` |
| `code/appendix_hybrid_search` | `python run_cpu_slice.py --output-dir outputs/cpu_slice --device cpu` |
| `code/appendix_agentic_autoresearch` | `python build_harness.py --synthetic --run-dir runs/synthetic`, then `loop.py`, `promote_and_test.py`, and `report.py` as listed in that README |
| `code/appendix_system_one_benchmark` | `python replay_scores.py verify` |

Optional tracks, not required to finish a course: Appendix A `gpu_full`, Appendix B full catalog, Chapter 12 `ranker` and `full`, Chapter 11 full LightGCN, Chapter 10 CLIP, and Appendix D Exercise D.2.

The 1% flag in Chapter 6 does not remove the need to download the Yambda files. Stage large files before class. Students should not each download 50 million interactions on classroom Wi-Fi during the seminar.

## 15-week graduate seminar

Suggested title: Production Recommender Systems. Prerequisite: one course in which the student has trained a supervised model in Python. No GPU quota. About 10 hours a week, reading plus one CPU lab.

| Week | Reading | Lab |
|---|---|---|
| 1 | Ch 1 (15 pp) | None. One-page map of a product the student uses onto the book's taxonomy |
| 2 | Ch 2 (24 pp) | None. Sketch the stages and name the label the ranker trains on |
| 3 | Ch 3 (22 pp) | None. Written leakage audit: a global temporal split versus a random split |
| 4 | Ch 4 (33 pp) | None. Which failure would force a feature store for the student's product. Project proposal: domain, stage, dataset, and the CPU profile the student will run |
| 5 | Ch 5 (28 pp) | If Coveo is staged: `personalized_retrieval.py`. If not: read the three scripts and run `python test_supervised_two_tower.py` |
| 6 | Ch 6 (14 pp) | `python train_xgboost.py --sample_frac 0.01`. Compare with the popularity baseline |
| 7 | Ch 7 (14 pp) | One of DCN-V2, DLRM, or MMoE on the 30-day command. The other two are reading |
| 8 | Ch 8 (14 pp) | If Week 7 artifacts exist, run the MMR sweep the Chapter 8 README describes. If not, a design lab: choose weights, one MMR lambda, and one beyond-accuracy metric |
| 9 | Ch 9 (27 pp) | Ali-CCP only if Tianchi access is already solved: `python preprocess_ali_ccp.py --pct 0.1`. If the download is blocked, discuss the chapter and waive the lab |
| 10 | Ch 10 (34 pp) | `python item2vec.py --dataset amazon` or `--dataset yandex`. PCA is the no-GPU fusion baseline. CLIP is not graded |
| 11 | Ch 11 (19 pp) | `python evaluate_aggregation.py`. Exercise 5 is corrected: SIGIR item vectors are Chapter 5, and the Yambda item embeddings used in Chapters 6 and 7 are the other allowed source. A small-sample sequence run is optional |
| 12 | Ch 12 (32 pp) | `python run_pipeline.py --profile synthetic` or `--profile tiny`. Do not assign unpublished experimental code as a lab |
| 13 | Ch 13 (38 pp) | `--profile synthetic`, then `python scripts/run_local.py --smoke` |
| 14 | Ch 14 and Ch 15, selected sections | `python -m scripts.run_all --quick`, then `python run_exercise.py --synthetic` |
| 15 | Ch 16 (38 pp) | Project presentations. Use `--quick` or `--synthetic` if the lab was not part of the project |

Appendices are project tracks, not extra required weeks. Appendix C synthetic fits beside Week 6. Appendix B's CPU fixture fits a search-heavy project. Appendix D Exercise D.1 fits a Chapter 12 project. Appendix A `cpu_small` is about 135 minutes and is a project, not a weekly lab.

| Component | Weight | What is excellent |
|---|---:|---|
| Eight CPU labs (Weeks 5 to 7 and 10 to 14; Week 9 waived if Tianchi is blocked) | 35% | Command, profile, hardware, and output files match the README. The write-up says whether the run is a teaching profile. A baseline is present |
| Reading responses, Weeks 1 to 4 and 8 to 9 | 10% | The student uses a distinction the chapter actually draws |
| Midterm design memo | 15% | One product, the stages, one label, one leakage risk, one request-time feature, and a CPU plan |
| Project | 30% | The system can be explained to an engineering manager. The code ran. Limits of the sample or synthetic profile are stated |
| Seminar participation | 10% | The student can restate a classmate's design choice and name what evidence would change it |

A student who cannot download Yambda moves to the synthetic profiles in Chapters 13, 14, 15, and 16 without a grade penalty. Optional L4 tracks are not required for an A.

## 10-week quarter

Same prerequisite and the same CPU rule. Two chapters of reading can share a week.

| Week | Include | Lab | Optional track |
|---|---|---|---|
| 1 | Ch 1 and Ch 2 | Architecture sketch | |
| 2 | Ch 3 and Ch 4 | Leakage audit and a one-page feature-store decision | |
| 3 | Ch 5 | Coveo scripts if staged, otherwise `python test_supervised_two_tower.py` | Appendix B CPU fixture |
| 4 | Ch 6 | `python train_xgboost.py --sample_frac 0.01` | Appendix C synthetic sequence |
| 5 | Ch 8 as design. Ch 7 as "why a heavy ranker exists" | Value-function and MMR design memo. Training one Chapter 7 model is optional | One 30-day Chapter 7 model if a later project needs the artifacts |
| 6 | Ch 10 Item2Vec sections and Ch 11 aggregation (Section 11.2) | `python item2vec.py --dataset amazon` or aggregation if embeddings are already computed | Small-sample sequence model or LightGCN |
| 7 | Ch 13 | `--profile synthetic` and `python scripts/run_local.py --smoke` | Ch 12 synthetic pipeline |
| 8 | Ch 16 and Ch 15 Section 15.11 | `python ab_test_simulation.py --mode all --synthetic` or `--quick`, and `python run_exercise.py --synthetic` | Ch 14 `--quick` |
| 9 | Project build | Office hours as a lab | Ch 9 case reading if Tianchi is unavailable. Appendix D.1 if the project uses a language-model scorer |
| 10 | Presentations | | Appendix A stays out of the required quarter |

Quarter grading: labs 40%, design memo 15%, project 35%, participation 10%. There is no separate midterm week.

Out of the required quarter: all three Chapter 7 architectures, Chapter 9's full preprocess, Chapter 10 CLIP, Chapter 11 LightGCN on full MIND, Chapter 12 `ranker` and `full`, Chapter 14 beyond `--quick`, Appendix A `gpu_full`, and the Appendix B full catalog.

## Four-to-six-week community-college module

Prerequisites: introductory Python with pandas, and one prior course in which the student fit a supervised model or completed a data-analytics certificate course. Hardware: a student laptop CPU or a free Colab CPU runtime. No GPU. No Tianchi account. No 50-million-row download during class.

### Six-week capstone

| Week | Reading | In class | Portfolio piece |
|---|---|---|---|
| 1 | Ch 1 and Ch 2, Sections 2.1 to 2.3 | Name the retrieval stage and the ranking stage of a site the student uses | One-page product map |
| 2 | Ch 3, labels, splits, and offline metrics | Three ways a random split leaks the future | Leakage worksheet |
| 3 | Ch 13, Sections 13.1 to 13.6 | `python -m pipeline_build.build_artifacts --profile synthetic`, then `python scripts/run_local.py --smoke` | One saved response, plus a paragraph that names retrieval, the lightweight ranker, the heavy ranker, the re-ranker, and the orchestrator |
| 4 | Ch 16, Sections 16.1 to 16.4. Skip the CUPED derivation | `python ab_test_simulation.py --mode aa --synthetic` and `--mode srm --synthetic`, or `--quick` | What an A/A test should look like, and what the SRM bug did |
| 5 | Ch 15, Sections 15.1 and 15.11 | `python run_exercise.py --synthetic` | Which monitors the student expected to fire, and that the synthetic numbers are not Yambda results |
| 6 | No new chapter | Portfolio presentation | The artifacts above |

### Four-week compression

Use Weeks 1, 3, 4, and 6. Offer Chapter 15 as extra credit. The portfolio is the product map, the Chapter 13 response, and the Chapter 16 A/A note.

A student can show a multi-stage diagram, a locally served synthetic stack, and a small experiment simulation. These labs do not support a claim that the student trained a production ranker on Yambda or fine-tuned a language model.

## Single-week drop-in modules

Each module is one week, or two, inside a course the instructor already teaches. Budget an extra hour the first time a virtual environment is installed. Commands are from the companion READMEs.

### Intro to ML

Reading: Chapter 1, plus Chapter 3 on labels, splits, and offline metrics. Optional second week: Chapter 6.

Lab: week 1 has no code. Week 2, only if Yambda is staged, from `code/chapter6_ranking`: `python train_xgboost.py --sample_frac 0.01`.

Discussion: what the class would treat as a positive label, and what it would refuse; why a time split beats a random split here; what a model has to beat before the class would ship it, given the popularity baseline.

Verification: the memo names one dataset, one label, one split, and one metric. If the lab ran, the command and the hardware are attached. Grade the memo. Do not treat a number already printed in a README as the answer key.

### Information retrieval and search

Reading: Chapter 5 on sparse retrieval, two-tower models, and ANN, plus Appendix B through the CPU fixture.

Lab, from `code/appendix_hybrid_search`: `python run_cpu_slice.py --output-dir outputs/cpu_slice --device cpu`.

Discussion: the fixture has 8 products and its scores are not catalog results, so what question may it answer; when to keep BM25 beside a dense encoder; what the cross-encoder rerank corresponds to in Chapter 5's split between retrieval and ranking.

Verification: the submission lists the output directory, states the fixture size, and gives one reason the result must not be compared with the full-catalog table. Exercise 4 is not assignable: the label file is not included.

### Data engineering and MLOps

Reading: Chapter 4, Chapter 13, and Chapter 15 Section 15.11.

Lab, from `code/chapter13_deployment`: `python -m pipeline_build.build_artifacts --profile synthetic`, then `python scripts/run_local.py --smoke`. Optional second meeting, from `code/chapter15_recsysops`: `python run_exercise.py --synthetic`.

Discussion: which data-pipeline failure a batch notebook can hide; what a worse-but-on-time answer is for a product the student uses; which monitor should page a human when a dashboard stays green.

Verification: one synthetic Chapter 13 response is attached, and a one-page runbook says how to tell which model version served the request and what the student would roll back. Docker is optional. Python and uvicorn are enough.

### Experimentation and A/B testing

Reading: Chapter 16. For one week, assign the opening sections through the experimentation summary. Bandits and off-policy evaluation are a second week.

Lab, from `code/chapter16_experimentation`: `python ab_test_simulation.py --mode aa --synthetic` and `python ab_test_simulation.py --mode srm --synthetic`. `--quick` finishes in under a minute on a laptop CPU.

Discussion: what has to be true of an A/A test before a real A/B test is worth running; why dropping heavy users can change the metric when the treatment does nothing; one setting where one user's treatment changes another user's outcome.

Verification: the submission has the two mode outputs and one paragraph on what uniform p-values mean in the A/A run and what the SRM run was built to show. The effects are injected. Students should say that.

### NLP and applied LLMs

Reading: Chapter 12 on semantic IDs, generated features, evaluation, and risks, plus Appendix D Exercise D.1.

Lab: `python run_pipeline.py --profile synthetic` or `--profile tiny` from `code/chapter12_llms_for_recs`, then `python replay_scores.py verify` from `code/appendix_system_one_benchmark`. Done when verify exits 0. The `tiny` profile downloads `sentence-transformers/all-MiniLM-L6-v2` and `Qwen/Qwen2.5-0.5B-Instruct`. The README says those numbers only show that the code runs. Do not assign a paid API.

Discussion: what to store so a generated feature can be regenerated; how a language model can leak a public dataset that is also in its pretraining; what sentence a results table is allowed to support if it does not crown a winner.

Verification: the Appendix D verify log shows exit code 0, and a half page names one production risk from the chapter. Exercise D.2 is optional and ungraded.

### Graph ML

Reading: Chapter 11 aggregation (Section 11.2) first, then the LightGCN section, so the graph model has a baseline that needs no training.

Lab, from `code/chapter11_user_embeddings`: `python evaluate_aggregation.py` on CPU. A small-sample LightGCN run only if MIND is staged. The README recommends a CUDA GPU or Colab for full LightGCN training. Amazon KDD cannot be the LightGCN lab: the chapter states it has no persistent user IDs.

Exercise 5 is corrected. It no longer sends students to Chapter 7 for SIGIR item vectors. Those vectors are Chapter 5. The exercise also allows the Yambda item embeddings used in the Chapter 6 and Chapter 7 ranking models.

Discussion: what an edge means on MIND, and what an unordered graph throws away; why the aggregation baseline is the right comparison for a one-epoch sample; which source in the corrected Exercise 5 fits a ranking-lift lab, and what the student would hold fixed.

Verification: a table for a handful of users gives history length and an aggregation neighbor, plus a paragraph on whether any sample was large enough to prefer the graph model. If MIND is not staged, LightGCN is a written answer only.

### Community college applied data science

Reading: Chapter 1 and Chapter 16, Sections 16.1 to 16.3.

Lab, from `code/chapter16_experimentation`: `python ab_test_simulation.py --mode aa --synthetic` and `--mode srm --synthetic`. `--quick` needs no GPU, no Hugging Face download, and no account.

Discussion: in a product the student uses, what is being ranked and what is only being retrieved; why a higher offline score is not yet a reason to ship; what a bad random split does to a project that predicts a later event from a later column.

Verification: a one-page sheet has the Chapter 1 product map, the command that ran, and two sentences on the A/A result and the SRM result.

## Licensing for classroom use

Book text, the PDF, DOCX files, and figures are free for non-commercial classroom use under [CC BY-NC 4.0](LICENSE-CONTENT.md), with attribution. Companion code under `code/` is under the [MIT License](LICENSE). Student cost is $0. Commercial reproduction or sale of the book text requires permission from the copyright holder.
