# 🤖 AI-Powered Job Offer Decision Assistant

An intelligent decision-support system that helps candidates evaluate and compare multiple job offers using a combination of classical AI and machine learning techniques.

## 🎯 Problem Statement

Choosing between job offers is a multi-criteria decision problem — salary, location, growth potential, work-life balance, and personal priorities all matter differently to different people. This project builds an end-to-end AI pipeline that models this decision process computationally.

## 🧠 Approach — Multi-Phase AI Pipeline

### Phase 1: Rule-Based Filtering (CSP)
Applies Constraint Satisfaction Problem principles to eliminate offers that fail hard constraints (e.g., minimum salary, required location, must-have benefits) before any scoring begins.

### Phase 2: MCDA Scoring
Uses Multi-Criteria Decision Analysis to rank the remaining offers across weighted factors such as:
- Salary & compensation
- Growth potential
- Work-life balance
- Company reputation

### Phase 3: Genetic Algorithm Weight Optimization
Since criteria weights are subjective, a Genetic Algorithm evolves personalized weight combinations based on user preference data — optimizing the scoring model for each individual rather than using fixed weights.

### Phase 4: Decision Tree Classifier
A trained Decision Tree model predicts the likelihood of offer acceptance based on historical decision patterns, adding a predictive layer on top of the scoring system.

## 🛠️ Tech Stack

- **Language:** Python
- **Techniques:** Constraint Satisfaction (CSP), Multi-Criteria Decision Analysis (MCDA), Genetic Algorithms, Decision Trees
- **Libraries:** scikit-learn, NumPy, Pandas

## 📊 Key Learnings

- Real-world decisions rarely fit a single-algorithm solution — this project combines constraint handling, multi-objective optimization, and predictive ML in one cohesive pipeline.
- Genetic Algorithms proved effective for personalizing decision weights without manual tuning.

## 📁 Project Structure

```
├── main.py                # Full pipeline: CSP filtering, MCDA scoring, GA optimization, Decision Tree
├── job_offers.csv         # Sample dataset of job offers
└── README.md
```

## 👩‍💻 Author

Saleha — BSCS Student, University of Management and Technology (UMT), Lahore

---
*Built as part of AI coursework, focusing on applying classical AI and ML techniques to a real-world decision-making problem.*
