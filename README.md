<div align="center">

# 🔗 Business Entity Resolution

### Matching the same real-world business across three noisy data sources using blocking, fuzzy-match features and LightGBM

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Classifier-2E8B57)
![Precision](https://img.shields.io/badge/Precision-99.56%25-brightgreen)
![Recall](https://img.shields.io/badge/Recall-95.45%25-blue)
![F1](https://img.shields.io/badge/F1-97.46%25-blueviolet)
![Hackathon](https://img.shields.io/badge/Amazon%20ML%20Hackathon-2026-FF9900?logo=amazon&logoColor=white)

**🏆 Hackathon project: Amazon ML Hackathon 2026**

</div>

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Team](#-team)
3. [Problem Statement](#-problem-statement)
4. [Dataset](#-dataset)
5. [Why We Worked on a 5% Sample](#-why-we-worked-on-a-5-sample)
6. [Solution Architecture](#-solution-architecture)
7. [Phase-by-Phase Methodology](#-phase-by-phase-methodology)
8. [Results](#-results)
9. [Repository Structure](#-repository-structure)
10. [Getting Started](#-getting-started)
11. [Tech Stack](#-tech-stack)
12. [Limitations](#-limitations)
13. [Future Work](#-future-work)
14. [Acknowledgements](#-acknowledgements)

---

## 📌 Project Overview

This project is our team's solution to a problem from the **Amazon ML Hackathon 2026**.

Large commercial platforms receive business information from several independent sources. Each source holds partial and noisy details about the same companies, and **no common identifier exists** between them. Deciding which records describe the same real-world business is called **Entity Resolution (ER)**.

This project builds an end-to-end machine learning pipeline that, for every business in a reference source (Source 1), finds all matching records in two other sources (Source 2 and Source 3). A business may have zero, one, or many matches.

**Key highlights**

- Handles noisy names (abbreviations, legal suffixes, typos, website-style names) and noisy addresses (abbreviations, missing parts, reordered components, different state formats).
- Handles **names written in native scripts** (Hindi, Bengali, Tamil, Malayalam) matched against English names.
- Two-stage design: fast **blocking** to shrink the search space, then a **LightGBM** classifier to decide the final matches.
- Built and evaluated on a **5% stratified sample**, because the complete dataset (about 2 crore records) was too large for us to handle on normal hardware. Evaluation uses only records never seen during training.
- Uses only the provided data. No external databases, APIs or geocoding services.

---

## 👥 Team

| Name | Role | GitHub |
|------|------|--------|
| **Harshit Raj** | Team Leader | [@Harshit](https://github.com/HRTvictor) |
| **Fardin** | Team Member | [@Fardin](https://github.com/Fardin1011) |
| **Vivek** | Team Member | [@Vivek](https://github.com/vivekkumar-cs) |

---

## 🎯 Problem Statement

Given business records from three sources:

- **Source 1** is the deduplicated reference source.
- **Source 2** and **Source 3** contain noisy records of the same businesses.

For every Source 1 entity, find all matching Source 2 and Source 3 records.

This is a hackathon problem from the **Amazon ML Hackathon 2026 (Business Entity Resolution Challenge)**. We evaluate our solution with standard **precision, recall and F1-score**.

> **Why precision matters:** merging two different businesses is more damaging than missing a link, so the pipeline is tuned to keep precision very high.

---

## 📂 Dataset

All files are tab-separated (`.tsv`).

| File | Description |
|------|-------------|
| `sample_source1.tsv` | Source 1 (reference) records |
| `sample_source2.tsv` | Source 2 records |
| `sample_source3.tsv` | Source 3 records |
| `sample_ground_truth.tsv` | Correct matches per Source 1 entity, plus `match_category` (number of matches) |

**Columns:** `entity_id`, `business_name`, `business_address`, `country`

**Sample used in this project (5% stratified sample, stratified by number of matches)**

| Item | Value |
|------|-------|
| Source 1 entities | 110,341 |
| Source 2 / Source 3 records | 184,682 / 197,236 |
| Total true matches | 381,918 |
| Matches per Source 1 entity | 0 to 11 (most have 2 to 5) |
| Singletons (no match) | 6,162 (about 5.6%) |
| Countries | US and India |

**Facts discovered during data exploration (they shaped the design)**

- A match **never crosses countries**, so blocking is done inside each country.
- Every Source 2/Source 3 record belongs to **exactly one** Source 1 entity, which enables a one-to-one rule in post-processing.
- Many Source 2/Source 3 names appear in **native scripts**, so name similarity alone is not enough.

> The dataset belongs to the hackathon organisers and is **not included** in this repository. Place your own copy in `dataset/train/` (see [Getting Started](#-getting-started)).

---

## 🧪 Why We Worked on a 5% Sample

The complete dataset contains roughly **2 crore (20 million) records** across the sources. Our team could not work with data of this size on normal laptops and standard notebook environments, because:

- Blocking compares text vectors of every Source 1 record against every Source 2/3 record. The memory and time needed grow very quickly with data size.
- Candidate pairs multiply fast. Even our 5% sample produced millions of pairs, so the full data would produce hundreds of millions.
- Building features for every pair and training on them would not fit in the memory and time we had.

So we worked with a **5% stratified sample** instead of the complete data.

**What "stratified" means here**

- Source 1 entities have between 0 and 11 matches each (`match_category`).
- We sampled **5% from each match-count group**, so singletons, entities with a few matches and entities with many matches all keep the same share as in the full data.
- A plain random sample could have under-represented the rare groups (for example entities with 9 to 11 matches, or singletons), which would give a model that has not seen all kinds of cases.
- For the sampled Source 1 entities, their matched Source 2 and Source 3 records were taken as well.

All numbers in this README (results, blocking recall, counts) refer to this 5% sample.

---

## 🏗 Solution Architecture

```mermaid
flowchart LR
    A[Raw TSV files] --> B[Phase 2: Cleaning]
    B --> C[Phase 3: Blocking<br/>name + address, same country]
    C --> D[Phase 4: Candidate pairs + labels]
    D --> E[Phase 5: Feature engineering]
    E --> F[Phase 6: LightGBM classifier]
    F --> G[Phase 7: Threshold + one-to-one rule]
    G --> H[Phase 8: Final matches + evaluation]
```

---

## 🧭 Phase-by-Phase Methodology

### Phase 1: Data Understanding

Before building anything, the data was explored to find rules we could rely on:

- Checked missing names and addresses (about 4 to 5% of Source 2/3 addresses are empty).
- Studied the distribution of matches per Source 1 entity.
- Verified that every matched record appears in only one Source 1 entity.
- Verified that matches never cross countries.
- Identified native-script names in Source 2/3.

### Phase 2: Text Cleaning

Names and addresses are cleaned separately.

| Step | Example |
|------|---------|
| Lowercase, remove accents and punctuation | `Café Société` → `cafe societe` |
| `&` → `and` | `Pierson & Love` → `pierson and love` |
| Expand name abbreviations | `Pvt Ltd` → `private limited` |
| Remove website endings | `ufpclearbiosciences.com` → `ufpclearbiosciences` |
| Join dotted letters in names | `l.c.s.w` → `lcsw` |
| Expand address abbreviations | `Dr`, `Rd`, `Blvd` → `drive`, `road`, `boulevard` |
| Remove junk values in addresses | `null`, `nan`, `none` removed |
| Standardise US state names | `West Virginia` → `wv` |
| Create a **core name** without legal words | `nmc private wellness limited` → `nmc wellness` |

The **core name** matters because legal words such as *private* and *limited* appear in thousands of businesses and would otherwise inflate similarity.

### Phase 3: Blocking (Candidate Generation)

Comparing every Source 1 record with every Source 2/3 record is far too slow. Blocking selects only the most plausible candidates.

- Text is converted into **TF-IDF vectors of 3-character chunks**, which survive typos (`tay1or` still resembles `taylor`).
- For each Source 1 record, the **top 15 most similar** records are found with cosine similarity.
- This is done **inside the same country**, and **separately for names and addresses**, against both Source 2 and Source 3.
- The name-based and address-based candidates are combined and duplicates removed.

**Why both name and address?** Native-script names have almost nothing in common with English names, so name-based blocking alone misses them. Addresses are mostly in English and recover those matches.

| Blocking method | Blocking recall |
|-----------------|-----------------|
| Name only | 80.6% |
| Address only | 92.3% |
| **Name + address (used)** | **98.6%** |

On average each Source 1 record keeps about 57 candidates, which is a tiny fraction of the full pool.

### Phase 4: Training Pairs and Labels

- A random sample of **20,000 Source 1 entities** is used to build the training data.
- Blocking produces **1,148,165 candidate pairs**, with a blocking recall of 98.61%.
- Each pair is labelled using the ground truth: `1` if it is a true match, `0` otherwise.
- **68,070 pairs (5.9%)** are true matches, which is an imbalanced but realistic setting.

### Phase 5: Feature Engineering

Ten features describe how similar the two records of a pair are.

| Group | Feature | Meaning |
|-------|---------|---------|
| Name | `name_ratio` | Character-level similarity |
| Name | `name_token_sort` | Similarity after sorting words (handles word-order changes) |
| Name | `name_token_set` | Similarity based on shared words |
| Name | `name_jaro_winkler` | Prefix-sensitive string similarity |
| Name | `name_no_space_ratio` | Similarity ignoring spaces (`bluetechnologies` vs `blue technologies`) |
| Address | `address_token_set` | Shared address words |
| Address | `address_jaccard` | Overlap of address word sets |
| Address | `address_common_numbers` | Shared building and house numbers |
| Flag | `address_missing` | Either address is empty |
| Flag | `candidate_name_is_latin` | Candidate name uses English letters (tells the model when name features are unreliable) |

### Phase 6: Model Training

- **Model:** `LGBMClassifier` (300 trees, learning rate 0.05).
- **Split:** 80/20 **by Source 1 entity**, not by pair. This stops the same business appearing in both train and validation, which would give a falsely high score.
- **Threshold selection:** validation results at different probability cut-offs.

| Threshold | Precision | Recall | F1 |
|-----------|-----------|--------|----|
| 0.3 | 0.948 | 0.968 | 0.958 |
| 0.4 | 0.961 | 0.962 | 0.961 |
| **0.5 (chosen)** | **0.970** | **0.956** | **0.963** |
| 0.6 | 0.973 | 0.951 | 0.962 |
| 0.7 | 0.988 | 0.921 | 0.953 |
| 0.8 | 0.993 | 0.913 | 0.951 |
| 0.9 | 0.996 | 0.899 | 0.945 |

A threshold of **0.5** gives the best F1. Raising it to 0.7 or above trades recall for even higher precision, which is useful when false merges must be avoided.

Address features turned out to be the most important, which matches the native-script finding.

### Phase 7: Running on the Complete 5% Sample

1. Blocking is run for **all 110,341** Source 1 entities.
2. Features are computed for every candidate pair.
3. The trained model gives a match probability for each pair.
4. Pairs with probability of at least 0.5 are predicted matches.
5. **One-to-one rule:** because each Source 2/3 record belongs to only one Source 1 entity, a candidate predicted for several Source 1 records is kept only for the one with the highest probability. This removed 10,692 likely false merges (371,760 → 361,068 matches).

### Phase 8: Final Output and Evaluation

- A final table lists the matched Source 2/3 ids for every Source 1 entity, saved as `er_final_results.tsv`. Entities without matches have an empty list.
- The trained model is saved as `er_model.pkl`.
- The score is measured **only on Source 1 entities that were not used to train the model**, so the result is not inflated by training data.

---

## 📊 Results

Evaluated on held-out Source 1 entities (5,415,658 candidate pairs):

| Metric | Score |
|--------|-------|
| **Precision** | **99.56%** |
| **Recall** | **95.45%** |
| **F1-score** | **97.46%** |
| Blocking recall (candidate stage) | 98.6% |

**Run summary**

| Item | Value |
|------|-------|
| Source 1 entities processed | 110,341 |
| Matches predicted (after one-to-one rule) | 361,068 |
| True matches in ground truth | 381,918 |
| Entities with no match predicted | 6,714 (true singletons: 6,162) |

Most of the extra ~550 empty predictions are businesses whose Source 2/3 name is in a native script and whose address is short or missing.

---

## 🗂 Repository Structure

```text
Business-Entity-Resolution/
├── dataset/
│   └── train/
│       ├── sample_source1.tsv          # not included, add your own copy
│       ├── sample_source2.tsv
│       ├── sample_source3.tsv
│       └── sample_ground_truth.tsv
├── Entity_Resolution_Clean.ipynb       # complete pipeline, phase by phase
├── requirements.txt
└── README.md
```

Files created when the notebook is run:

```text
dataset/train/er_final_results.tsv      # final matches per Source 1 entity
dataset/train/er_model.pkl              # trained LightGBM model
```

---

## 🚀 Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/HRTvictor/Business-Entity-Resolution.git
cd Business-Entity-Resolution
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```text
pandas
numpy
scikit-learn
lightgbm
rapidfuzz
joblib
jupyter
```

**3. Add the data**

Place the four sample files inside `dataset/train/`.

**4. Run the notebook**

```bash
jupyter notebook Entity_Resolution_Clean.ipynb
```

Run all cells from top to bottom. Settings such as `TOP_K`, `TRAINING_SAMPLE_SIZE` and `MATCH_THRESHOLD` are in the first code cell.

> ⏱ A full run takes roughly 30 to 40 minutes, mostly for blocking over all 110,341 Source 1 entities.

---

## 🛠 Tech Stack

| Area | Tools |
|------|-------|
| Language | Python |
| Data handling | pandas, NumPy |
| Text similarity | scikit-learn (TF-IDF, NearestNeighbors), RapidFuzz |
| Model | LightGBM |
| Evaluation | scikit-learn metrics |
| Environment | Jupyter Notebook |

---

## ⚠️ Limitations

- **Sample pool is clean:** in the 5% sample, Source 2/3 contain only records that belong to a sampled Source 1 entity. A real pool would also include unrelated records, so real-world precision would likely be somewhat lower than the numbers above.
- **Native-script names:** string-similarity features cannot compare a Hindi or Tamil name with its English equivalent. These pairs rely on address similarity, which causes most of the missed matches.
- **Country coverage:** state-name standardisation covers US states. The pipeline treats `country` as a plain label, but India-specific cleaning (for example PIN codes and landmarks) is not implemented.
- **Hand-chosen settings:** top-15 candidates, the 0.5 threshold and the abbreviation lists were chosen from validation results, not tuned exhaustively.

---

## 🔮 Future Work

- Add **multilingual text embeddings** (for example an open-source multilingual sentence encoder) so native-script names can be compared directly with English names.
- Extract and compare **PIN or postal codes** and handle landmark phrases such as "Near SBI ATM".
- Add **country-aware cleaning rules** for new countries and test on a country unseen during training.
- Tune LightGBM hyperparameters and compare against other classifiers.
- Run the pipeline on the **full dataset** with a scalable nearest-neighbour search.

---

## 🙏 Acknowledgements

- **Amazon ML Hackathon 2026** for the problem statement and dataset.
- The open-source communities behind pandas, scikit-learn, LightGBM and RapidFuzz.

---

<div align="center">

**Team Leader:** Harshit Raj &nbsp;•&nbsp; **Members:** Fardin, Vivek

⭐ If you found this project useful, consider giving it a star.

</div>
