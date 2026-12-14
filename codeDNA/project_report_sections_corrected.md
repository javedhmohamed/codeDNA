# Project Report Sections

Limits of Occurrence-Statistic k-mer Weighting for DNA Sequence Classification

---

## 1. Objective

- Build a sequence representation from k-mer occurrence statistics — count and depth — instead of raw k-mer frequency, and test whether it improves DNA sequence classification.

- Apply TF-IDF weighting to k-mer features, using depth across the corpus as the document-frequency term, so that ubiquitous and extremely rare k-mers are both attenuated.

- Fit a mixture model to the global k-mer count histogram and derive a per-k-mer posterior probability of sequencing error, then scale each feature by one minus that probability.

- Hold the classifier fixed. Take SVM, random forest and multinomial naive Bayes unchanged from earlier work so that any measured difference is attributable to the representation and not to model capacity.

- Separate the contribution of each component through a three-way ablation: the plain count vector, TF-IDF alone, and TF-IDF with error weighting.

- Measure accuracy as a function of simulated base error rate from 0% to 5%, across four values of k, to locate the point at which a plain count vector degrades.

- Report mean and standard deviation across stratified five-fold cross-validation with paired significance testing, which the surveyed literature does not do.

- State the condition under which count-based error modelling applies, and the condition under which it does not.

---

## 2. Literature Survey

Papers surveyed in Section II of the project paper, ordered by year.

| Reference | Year | Data | Result | Publication |
|---|---|---|---|---|
| Chakraborty and Shanthi [12] | 2026 | Multi-species DNA functional groups | Explainable AI framework combining machine and deep learning | Scientific Reports |
| Kazemi, Coombe, Warren and Birol [21] | 2026 | Raw sequencing reads | ntStat: tracks k-mer count and depth, infers heterozygosity and genome size from the count histogram | PLoS Computational Biology |
| Conchon-Kerjan, Rouzé, Robidou, Ingels and Limasset [28] | 2026 | Streaming k-mer queries | Super Bloom filter; sizing follows expected cardinality at a target false positive rate | Journal of Computational Biology |
| Uddin, Shiddike, Ahmed and Ahsan [2] | 2024 | Promoter sequences | 3-mer and 6-mer vectors with PCA for promoter prediction | ICSADL |
| Peng, Tang and Li [4] | 2024 | DNA sequences with mutation | Dy-mer: sparse-recovery representation treating frequent k-mers as basis vectors, tolerant to mutation | arXiv preprint |
| Tsebesebe, Mpofu, Ndlovu, Sivarasu and Mthunzi-Kufa [6] | 2024 | Human DNA sequences | Logistic regression for gene family prediction | Venue not stated in reference |
| Anwar, Baker, Jabid, Hasan, Shoyaib, Khan and Walshe [7] | 2024 | Pol II promoter regions | Classification using 128 characteristic k-mer motifs | Venue not stated in reference |
| Seth, Mahajan, Khanna and Chugh [1] | 2023 | Seven gene families | 90.9% accuracy | Venue not stated in reference |
| Rexie, Raimond, Brindha and Prabavathy [11] | 2023 | DNA sequences, gene families | Multinomial naive Bayes on k-mer features | AIP Conference Proceedings |
| Juneja, Dhankhar, Juneja and Bali [13] | 2022 | DNA sequences | k-mer counting with hard count thresholding for noise removal | Int. J. Reliable and Quality E-Healthcare |
| Prakasam and Manoharan [20] | 2022 | DNA sequences | Cache-efficient Bloom filter and recursive hash for k-mer counting | Int. J. Computing and Digital Systems |
| Bhandari, Khare, Walambe and Kotecha [8] | 2021 | Promoter sequences, multiple species | CNN and RNN outperform SVM and random forest on large clean datasets | PeerJ Computer Science |
| Kumar [17] | 2021 | Gene sequences | k-mer decomposition with a soft-computing classifier | Venue not stated in reference |
| Ge, Meng, Guo, Wei, Balaji and Feng [16] | 2020 | Large-scale biological sequences | Distributed counter using counting Bloom filters for memory efficiency | Interdisciplinary Sciences: Computational Life Sciences |
| Mejía-Guerra and Buckler [14] | 2019 | Maize regulatory regions | TF-IDF transformation of raw k-mer frequencies with Shannon entropy filtering | BMC Plant Biology |
| Elsousy, Kathiresan and Boughorbel [19] | 2018 | Splice site data | Shallow architectures sometimes outperform deeper ones | bioRxiv |
| Mejía-Guerra and Buckler [15] | 2017 | Maize regulatory architecture | k-mer grammar; earlier version of [14] | bioRxiv |
| Pashaei and Aydin [9] | 2017 | HS3D splice site dataset | Triplet nucleotide encoding with frequency differences | UBMK |
| Cong, Chan and Ragan [26] | 2016 | Bacterial genomes | Alignment-free detection of lateral genetic transfer using TF-IDF | Scientific Reports |
| Heo, Wu, Chen, Ma and Hwu [23] | 2014 | High-throughput sequencing reads | BLESS: Bloom filter error correction applied before assembly | Bioinformatics |
| Benoit, Lavenier, Lemaitre and Rizk [22] | 2014 | Sequencing reads | Bloocoo: memory-efficient read corrector | ECCB |
| Simpson [24] | 2014 | Raw reads, no reference | Genome characteristics and sequence quality inferred from the k-mer count histogram | Bioinformatics |
| Roy, Bhattacharya and Schliep [25] | 2014 | DNA sequences | Turtle: cache-efficient algorithms for identifying frequent k-mers | Bioinformatics |
| Kamath, Jong and Shehu [27] | 2014 | Biological sequences | Automated feature construction and selection; differential evolution for parameter fitting | PLoS ONE |
| Melsted and Pritchard [18] | 2011 | DNA sequences | Bloom filter k-mer counting; singletons discarded because errors predominantly produce rare k-mers | BMC Bioinformatics |
| Liu, Schmidt and Maskell [29] | 2011 | Sequencing reads | DecGPU: distributed error correction on GPUs | BMC Bioinformatics |
| Premalatha, Aravindan and Kannan [5] | 2011 | Eukaryotic promoters | Soft computing techniques for promoter prediction | RAICS |
| Holloway, Kon and DeLisi [10] | 2008 | Human regulatory sequence data | Background noise suppressed with random negative sets and stringent thresholds | Biology Direct |
| Damaševičius [3] | 2008 | Splice junction sequences | Position-independent k-mer frequency mapping with an SVM power series kernel | CISIS |

---

## 3. Inference from Literature Survey

Three things come out of the survey, and the third is what the project is built on.

Work on DNA sequence classification concentrates on the classifier rather than on the representation that feeds it. Deep architectures have been benchmarked against SVM and random forest and usually win on large clean datasets [8], [19], but almost every one of those systems is fed the same thing: a vector of raw k-mer frequencies in which every k-mer counts the same. Elsousy et al. found that shallow models sometimes beat deeper ones on splice sites [19], which suggests the ceiling is in the features rather than in model capacity.

Term weighting has reached genomics, but not classification. Mejía-Guerra and Buckler applied TF-IDF to raw k-mer frequencies for maize regulatory analysis [14], [15], and Cong et al. used it for alignment-free detection of lateral genetic transfer [26]. Neither line carries the weighting into a sequence classifier.

Error modelling exists, and it sits in the wrong place. BLESS and Bloocoo correct reads as an upstream pass before assembly [22], [23]. Melsted and Pritchard and others discard singletons by hard count threshold [13], [18]. ntStat goes further and computes a per-k-mer posterior probability of sequencing error from count and depth [21], and Simpson shows the count histogram carries genome-level information without a reference [24]. None of this is handed to a classifier as a per-feature confidence.

So the gap is specific: no published work reports whether combining term weighting with a per-k-mer error posterior improves classification, at what error rate it would help, or at what k. The surveyed work also reports single train/test splits without repeated runs or significance tests, so even the baseline numbers carry no variance.

---

## 4. Proposed System

The system replaces the raw k-mer count vector with a representation built from occurrence statistics, in four stages.

**Count and depth.** For a k-mer x, C(x) is its total number of occurrences across the read set and D(x) is the number of distinct reads containing it. The two differ whenever a k-mer occurs more than once inside a single read. The weight of k-mer i in sequence j is

    W(i,j) = tf(i,j) × log( N / df(i) )

where tf(i,j) is the count of k-mer i in sequence j, df(i) is its depth across the corpus, and N is the total number of reads. This attenuates k-mers that are ubiquitous and k-mers that are extremely rare.

**Extraction.** A cascade of Bloom filters and counting Bloom filters does the counting. An existence filter records whether a k-mer has been seen. A counting filter tracks total occurrences. A second counting filter tracks depth, and the k-mers of each read are deduplicated before that counter is touched, so depth increments at most once per read per k-mer. Filter sizes follow the expected cardinality at a target false positive rate.

The cascade is validated against brute-force counting and reported separately. Because its approximation error turns out to be negligible, the cross-validation experiments themselves run on exact counts, so no accuracy figure in this report depends on the filters.

**Mixture model and error posterior.** The global k-mer count histogram in raw sequencing data is modelled as a mixture of an error component at low counts, a heterozygous component near half the expected coverage, and a homozygous component at the expected coverage:

    H(c) = π_e·f_e(c) + π_het·f_het(c) + π_hom·f_hom(c)

Components are negative binomial. Parameters are fitted by differential evolution against the absolute deviation from the normalised histogram, with a local L-BFGS-B polish on the winning candidate. The posterior that a k-mer of global count c arose from error is

    P(Error | c) = π_e·f_e(c) / H(c)

evaluated in log space. The feature is then scaled by (1 − P(Error | c)).

**Identifiability guard.** When reads carry little or no error there is no error component for the model to find, the three-component fit becomes unidentifiable, and the posterior can label the bulk of the data as error. Any fit whose posterior exceeds 0.5 at the median observed count is rejected, and no error weighting is applied when a fit is rejected. How often this fires turns out to be the central result.

---

## 5. Modules

**Data loading and verification.** Reads the three datasets from disk and checks sequence counts, lengths and class distributions against the figures published for each one before anything else runs.

**Read simulation.** Samples reads from each sequence at fixed coverage and applies independent base substitutions at a target rate. Each substitution picks uniformly among the three other bases, so the realised rate matches the target.

**Occurrence extraction.** Two separate implementations. The Bloom filter cascade builds the existence and counting filters and returns them along with the memory they occupied; it exists to measure what the filters cost and how accurate they are. The exact extractor returns per-sequence k-mer count and per-sequence read-depth contribution as sparse matrices, and this is the one the experiments run on. Returning the statistics per sequence is what lets any cross-validation fold be summed without re-simulating reads.

**Mixture model fitting.** Takes the k-mer count histogram of a training fold, fits the three-component negative binomial mixture by differential evolution, and returns P(Error | c) for counts up to a fitted ceiling of 600, together with the identifiability verdict. Counts above the ceiling take the value at the ceiling, which is effectively zero because the error component has no density that far out.

**Feature construction.** Column-scales the sparse count matrix by inverse document frequency, and then by the error posterior. All three representations — baseline count vector, TF-IDF only, TF-IDF with error weighting — are built inside the cross-validation loop from the same fold statistics, so the ablation is paired rather than assembled from separate runs.

**Classification and cross-validation.** Runs stratified five-fold cross-validation repeated across two or three random seeds, giving 10 or 15 folds per cell and 3,585 measured folds in total. Within each fold the IDF, the count histogram and the mixture model are fitted on training sequences only and applied unchanged to the test fold, so no test information reaches the representation.

**Component validation.** Checks each piece in isolation: realised error rate against target, Bloom filter estimates against brute-force counting, and mixture recovery against synthetic histograms with known parameters.

**Analysis and reporting.** Aggregates the per-fold records, runs paired t-tests on shared folds, computes degradation and variance summaries, and emits the result tables.

---

## 6. Dataset Used

Three datasets, each verified against the counts reported in the literature before use.

| Dataset | Sequences | Length (bp) | Classes |
|---|---|---|---|
| Promoter | 106 | 57 | 53 / 53 |
| Splice | 3,190 | 60 | 767 / 768 / 1,655 |
| Gene family | 4,380 | 5 – 18,921 | 7 classes |

Promoter is a binary task: promoter against non-promoter. Splice has three classes covering donor sites, acceptor sites and neither. The gene family set is seven-class and its sequences are far longer and far more variable in length than the other two, so for the experiment they were truncated to the first 1,000 bp to fit the compute budget.

Reads are simulated from these sequences with base substitution rates of 0%, 0.5%, 1%, 2% and 5%, plus an extra 0.1% point on Promoter. Measured realised rates were 0.0009, 0.0049, 0.0100, 0.0200 and 0.0498 against targets of 0.001 through 0.05. The 0% condition is a control: with no errors present, a correctly behaved error model should leave the representation untouched.

Coverage is fixed within each dataset but differs between them: 30× on Promoter and Splice, 10× on gene family, again for compute reasons. Classifier coverage is also uneven. The linear SVM and multinomial naive Bayes run in every configuration; the random forest runs at k = 6 on all three datasets and at k = 4 on Promoter, and is omitted elsewhere because converting a 65,536-element or larger feature space to dense form is not feasible on the available hardware. The cell counts in the ablation table follow from this.

---

## 7. Source Code and Its Explanation

Eleven Python modules and two shell scripts, 1,975 lines in total.

### pipeline.py — the representation

Holds everything that turns sequences into features.

`encode()` maps a DNA string to int8 codes, with anything outside ACGT becoming −1 so ambiguity codes are excluded rather than silently treated as a base.

`kmer_codes_1d()` and `kmer_codes_2d()` compute the integer code of every valid k-mer using NumPy sliding windows and a dot product with powers of four. Vectorising this is what makes the sweep feasible; a Python loop over millions of reads would not finish.

`simulate_reads()` samples read start positions, extracts the windows, and applies substitutions. The substitution picks one of the three other bases uniformly, which is why the realised error rate matches the target instead of being three-quarters of it.

`BloomFilter` and `CountingBloomFilter` are the real structures, not dictionaries standing in for them. Each sizes its bit array from the expected cardinality and a target false positive rate using the standard formula, and derives the number of hash functions from that. The counting filter estimates a count as the minimum across its hash positions.

`extract_bloom()` runs the cascade described in the proposed system. Per-read deduplication before the depth increment is done by `np.unique`; the per-read Bloom filter constructed alongside it is vestigial and has no effect on the result. The function is called only from the validation script, never from the experiments.

`extract_corpus()` returns per-sequence count and depth as sparse matrices. This is the function the experiments actually call, because summing rows for a training fold is far cheaper than re-simulating reads for every fold.

`fit_mixture()` fits the three-component model. Component means are parameterised so the error component is always the left-most one, which removes the label-swapping optimum that otherwise makes the fit unstable. The posterior is computed in log space: computing it as a direct ratio underflows in the high-count tail, where every component density rounds to zero, and the resulting indeterminate value reads as certainty of error. `_coverage_hint()` estimates where the genuine component sits using the weighted median of the count distribution, which is not pulled around by the low-count error spike the way a peak search is.

`build_features()` assembles a dense feature matrix and carries a `mode` switch selecting baseline, TF-IDF or the full representation. It documents equations 1 and 3 in one place, but nothing calls it: the experiments build their features from `weight_matrix()` in the driver, which does the same arithmetic on sparse matrices.

### run_experiment.py — the evaluation driver

`get_dataset()` loads whichever of the three datasets is named, truncating sequences at a length given on the command line. `make_clf()` returns the classifier. The algorithms are those used in the surveyed literature, but the forest size is a compute-budget choice rather than a setting from any of those papers, and it is not constant across the project: the command-line default is 50 trees, the Promoter k = 6 results were produced at 100, and the separate feature-importance analysis uses 200.

`run_cell()` is the core. It extracts occurrence statistics once for a given dataset, k, error rate and seed, then runs stratified five-fold cross-validation over that. Inside each fold it sums the training rows to get that fold's global count and depth, fits the mixture on those counts alone, and applies the result to the test fold without refitting. All three representations are built and classified in the same loop, so the ablation is paired fold by fold rather than compared across separate runs.

### verify_data.py — dataset checks

Parses each dataset and reports sequence count, length distribution, class counts and alphabet against the published figures. Promoter must come out at 106 sequences of 57 bp split 53/53; Splice at 3,190 of 60 bp split 767/768/1,655.

### validate.py — component checks

Three independent checks. Error-rate fidelity compares a simulated read set against a zero-error control drawn from the same random stream, so differences are errors and nothing else. The Bloom check compares filter estimates against brute-force counting. The mixture check fits synthetic histograms built from known parameters and reports whether those parameters come back.

### analyze.py, claims_check.py, template_tables.py — reporting

`analyze.py` loads the per-fold JSON records and aggregates them, keeping measurements paired by (seed, fold) so that paired t-tests are valid. `claims_check.py` tests each prediction made before the experiment against what was measured and prints a verdict; it counts cells differently from the table generator, including the zero-error control where the generator excludes it, so its totals do not match the reported tables. `final_tables.py` is the emitter whose output the report tables come from, generated from the raw records rather than transcribed; `make_tables.py` and `template_tables.py` are earlier variants of it. `diag_hist.py` dumps a k-mer count histogram and its fitted mixture for inspection. `feature_importance.py` fits a forest on each representation, takes Gini importance, and measures how that importance relates to k-mer depth.

### run_all.sh, run_rest.sh — the sweeps

Drive the grid. It is not a complete cross-product: the configurations were trimmed to fit the compute budget, and the second script deliberately skips Promoter k = 6 because the first had already completed it.

| Dataset | k | Classifiers | Error rates | Seeds |
|---|---|---|---|---|
| Promoter | 4 | SVM, RF, MNB | 5 | 3 |
| Promoter | 6 | SVM, RF, MNB | 6 | 3 |
| Promoter | 8 | SVM, MNB | 5 | 3 |
| Promoter | 10 | SVM, MNB | 5 | 3 |
| Splice | 4 | SVM, MNB | 5 | 2 |
| Splice | 6 | SVM, RF, MNB | 5 | 2 |
| Gene family | 6 | SVM, RF, MNB | 5 | 2 |

Each configuration runs all three representations. The random forest is absent wherever the feature space is too large to densify. Promoter k = 6 is the only configuration carrying the sixth error rate of 0.1%. Splice at k = 8 and k = 10 was started but not completed, which is why the vocabulary table covers Promoter alone. Total compute is about 52 minutes on two cores.

---

## 8. Software Requirements

| Component | Requirement |
|---|---|
| Language | Python 3 — the source itself is 3.8-compatible, so the practical floor is whatever the installed NumPy requires |
| Numerical | NumPy, SciPy (differential evolution with L-BFGS-B polish, negative binomial, paired t-test) |
| Machine learning | scikit-learn (LinearSVC, RandomForestClassifier, MultinomialNB, StratifiedKFold) |
| Sparse data | scipy.sparse for the k-mer feature matrices |
| Document preparation | LaTeX with IEEEtran for the paper |
| Operating system | Linux, macOS or Windows; no platform-specific dependency |

Hardware used: a two-core machine. The sweep runs sequentially for that reason, since the random forest already parallelises internally. The pipeline fits in modest memory because counting Bloom filters make memory scale with the number of distinct k-mers rather than total occurrences, and because the feature matrices are sparse. The k = 10 configuration has a vocabulary of 1,048,576, which is only tractable sparse — and it is the same constraint that rules the random forest out at k = 8 and above, where scikit-learn needs the matrix dense.

The mixture fit dominates runtime, because it runs once per cross-validation fold rather than once per dataset.

---

## 9. Results

### Accuracy at k = 6

The weighted representation does not separate from the plain count vector. Across the nine dataset-classifier cells at 5% error, the margin runs from −0.92 to +0.75 percentage points, averaging −0.10. No cell falls in the 5 to 10 point band that would indicate a useful effect.

Direction varies by dataset. On the gene family set the weighted representation gains between +0.05 and +1.45 points, and that shows up in several cells. On Splice it loses between −0.02 and −1.80, in about half the cells and negative in every one of them. Promoter is flat.

Absolute accuracy on Splice sits at 63–76%, below the 97% reported for that dataset elsewhere. The cause is the representation rather than the weighting: splice junction recognition depends on where a motif sits within the 60 bp window, and a bag of k-mers over simulated reads discards position. All three representations discard it equally, so the internal comparison holds, but the absolute figures are not comparable to position-aware work.

### Ablation

| Dataset | k | Cells | Mean Δ (pp) | Cells with Δ ≠ 0 |
|---|---|---|---|---|
| Gene family | 6 | 12 | −0.07 | 5/12 |
| Promoter | 4 | 12 | +0.00 | 0/12 |
| Promoter | 6 | 15 | +0.78 | 12/15 |
| Promoter | 8 | 8 | +0.00 | 0/8 |
| Promoter | 10 | 8 | +0.00 | 0/8 |
| Splice | 4 | 8 | +0.00 | 0/8 |
| Splice | 6 | 12 | −0.00 | 10/12 |

Averaged over the 75 cells at non-zero error, the error-weighting term contributes +0.14 points over TF-IDF alone and leaves 48 of them numerically identical. At k = 4, k = 8 and k = 10 it changes nothing at all, because the identifiability guard rejects the fit and no weighting is applied. The term only ever engages at k = 6.

Whatever gain the full representation shows therefore comes from the TF-IDF term. The error weighting, which is the part the project set out to test, does not contribute.

### Degradation and variance

The predicted shallower degradation curve does not appear. Comparing accuracy at 0% and 5% error, the weighted representation degrades less than baseline in 2 of 9 classifier-dataset pairs. On the gene family set it degrades faster in all three classifiers. On Promoter neither representation degrades at all: the linear SVM scores 97.2% at 0% error and 98.7% at 5%.

Variance does not fall either. Mean fold standard deviation is 2.61 points for the baseline and 2.71 for the weighted representation across 48 cells, with the weighted representation lower in 21 of them, p = 0.38.

### Vocabulary occupancy and identifiability (Promoter)

| k | 4^k | Distinct at 0% | Distinct at 5% | Singletons at 5% | Fits rejected |
|---|---|---|---|---|---|
| 4 | 256 | 256 | 256 | 0.0% | 0% |
| 6 | 4,096 | 2,112 | 4,086 | 0.7% | 0% |
| 8 | 65,536 | 3,033 | 27,603 | 54.1% | 92% |
| 10 | 1,048,576 | 3,044 | 42,184 | 75.8% | 100% |

This table explains the null results. At k = 4 the corpus occupies the entire 256-element vocabulary at every error rate, and at k = 6 occupancy rises from 2,112 of 4,096 to 4,086 as error reaches 5%. Singletons sit at 0.0% and 0.7%. Errors redistribute counts across k-mers that are already present rather than creating new ones, so there is no low-count error population to suppress. The fit is accepted and has nothing to do.

At k = 8 and k = 10 the picture reverses. Distinct k-mers rise from 3,033 to 27,603 and from 3,044 to 42,184, inflation factors of 9.1 and 13.9, and singletons reach 54.1% and 75.8%. The error signature is now present. But the identifiability guard rejects 92% and 100% of fits, because k-mers of length 8 or 10 drawn from 57 bp sequences are themselves nearly unique, so genuine and erroneous k-mers occupy the same region of count space.

The mixture fit objective tracks this directly. On Promoter at k = 6 it falls from 1.087 at 0% error to 0.297 at 5%, so the model fits better as a real error component appears. At k = 8 and above the fitted genomic mean is pinned at the lower bound of its search range at every error rate.

### Predictions against measurement

| Prediction | Measured | Verdict |
|---|---|---|
| 5–10 pp gain at 5% error | −0.92 to +0.75 pp (mean −0.10); 0/9 in band | Not supported |
| Shallower degradation curve | Shallower in 2 of 9 pairs | Not supported |
| Lower variance across folds | 2.61 vs 2.71 pp over 48 cells, p = 0.38 | Not supported |
| Largest effect on multi-class set | Gene family +0.36; Promoter −0.31; Splice −0.35 pp | Supported |
| Error weight adds over TF-IDF | +0.14 pp; identical in 48 of 75 cells | Not supported |

### Component validation

The Bloom cascade was checked against brute-force counting on 750 reads covering 2,229 distinct k-mers. Count and depth estimates matched exactly for 99.96% of k-mers, with 0.0026% total relative error, at a filter footprint of 156 KiB. Because the approximation error is this small, the cross-validation experiments use exact counts and the filter error is reported separately rather than propagated.

### What the zero-error control caught

Two implementation defects surfaced in the 0% error condition and nowhere else. The posterior computed as a direct ratio underflows in the high-count tail and the resulting indeterminate value reads as certainty of error, zeroing the most frequent k-mers at a cost of roughly 20 accuracy points; computing it in log space fixes it. Separately, the unidentifiable fit at 0% error produced a collapse that motivated the guard. Either would have been reported as a property of the method rather than a bug.

The guard does not catch every case. At k = 8 and k = 10 in the 0% condition it fires inconsistently across folds, leaving accuracies of 79.6% ± 17.8 and 78.6% ± 20.8 against baselines of 90.0% and 97.2%. Those cells are a documented failure mode of the fitting procedure, not a measurement of the representation.

---

## 10. Flow Chart

```
                    ┌─────────────────────────┐
                    │   Input DNA sequences   │
                    │  Promoter / Splice /    │
                    │     Gene family         │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │  Verify against         │
                    │  published counts       │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │   Read simulation       │
                    │   coverage + error      │
                    │   rate 0% … 5%          │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │  Occurrence counting    │
                    │  ┌───────────────────┐  │
                    │  │ existence filter  │  │
                    │  │ count CBF         │  │
                    │  │ depth CBF         │  │
                    │  │ (validation only) │  │
                    │  ├───────────────────┤  │
                    │  │ exact counts      │  │
                    │  │ (experiments)     │  │
                    │  └───────────────────┘  │
                    └───────────┬─────────────┘
                                │
                    ┌───────────▼─────────────┐
                    │   C(x) count            │
                    │   D(x) depth            │
                    └───────────┬─────────────┘
                                │
              ┌─────────────────┴─────────────────┐
              │                                   │
  ┌───────────▼───────────┐          ┌────────────▼────────────┐
  │  TF-IDF weighting     │          │  Count histogram        │
  │  W = tf × log(N/df)   │          │  mixture model fit      │
  └───────────┬───────────┘          │  (differential evolution│
              │                      │   + L-BFGS-B polish)    │
              │                      └────────────┬────────────┘
              │                                   │
              │                      ┌────────────▼────────────┐
              │                      │  Identifiability guard  │
              │                      │  P(err|median) > 0.5 ?  │
              │                      └──────┬───────────┬──────┘
              │                      reject │           │ accept
              │                             │           │
              │                   ┌─────────▼──┐  ┌─────▼──────────┐
              │                   │ no error   │  │ P(Error | c)   │
              │                   │ weighting  │  │ in log space   │
              │                   └─────────┬──┘  └─────┬──────────┘
              │                             │           │
              └──────────────┬──────────────┴───────────┘
                             │
                 ┌───────────▼─────────────┐
                 │  Feature vector         │
                 │  W × (1 − P(Error|c))   │
                 └───────────┬─────────────┘
                             │
                 ┌───────────▼─────────────┐
                 │  Stratified 5-fold CV   │
                 │  IDF, histogram, model  │
                 │  fitted on TRAIN only   │
                 └───────────┬─────────────┘
                             │
                 ┌───────────▼─────────────┐
                 │  SVM / RF / MNB         │
                 │  taken unchanged from   │
                 │  prior work             │
                 └───────────┬─────────────┘
                             │
                 ┌───────────▼─────────────┐
                 │  Three representations  │
                 │  compared fold-paired:  │
                 │  count / TF-IDF / full  │
                 └───────────┬─────────────┘
                             │
                 ┌───────────▼─────────────┐
                 │  Paired t-test,         │
                 │  mean ± SD, ablation    │
                 └─────────────────────────┘
```

Mermaid source, if the report needs a drawn version:

```mermaid
flowchart TD
    A[Input DNA sequences] --> B[Verify against published counts]
    B --> C[Read simulation: coverage + error rate 0-5%]
    C --> D["Occurrence counting: exact for experiments,<br/>Bloom cascade for validation"]
    D --> E["C(x) count and D(x) depth"]
    E --> F["TF-IDF: W = tf x log(N/df)"]
    E --> G[Count histogram mixture model]
    G --> H{Identifiability guard}
    H -->|reject| I[No error weighting]
    H -->|accept| J["P(Error|c) in log space"]
    F --> K["Feature vector W x (1 - P)"]
    I --> K
    J --> K
    K --> L[Stratified 5-fold CV, train-only fitting]
    L --> M[SVM / RF / MNB]
    M --> N[Three representations, fold-paired]
    N --> O[Paired t-test, mean ± SD, ablation]
```
