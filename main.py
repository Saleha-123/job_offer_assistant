#----Job Offer Decision Assistant -------

import random
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split


# =====================================================================
# Shared data loading (used by every technique below)
# =====================================================================
def load_data():
    df = pd.read_csv("data/job_offers.csv")
    job_offers = df.to_dict("records")
    return df, job_offers


# =====================================================================
# Technique 1: Rule-Based Agent + CSP (filtering)
# =====================================================================
def filter_offers(offers, min_salary=None, required_remote=None, max_commute=None, allowed_locations=None):
    filtered = []
    for o in offers:
        if min_salary is not None and o["salary"] < min_salary:
            continue
        if required_remote is True and o["remote"] is not True:
            continue
        if max_commute is not None and o["commute_time"] > max_commute:
            continue
        if allowed_locations is not None and o["location"] not in allowed_locations:
            continue
        filtered.append(o)
    return filtered


def run_rule_based_csp(job_offers):
    print("\n--- All Offers ---")
    for o in job_offers:
        print(o["candidate_name"], "-", o["company"], "-", o["location"], "- Salary:", o["salary"], "- Remote:", o["remote"])

    filtered_offers = filter_offers(job_offers, min_salary=100000, required_remote=True)

    print("\n--- Filtered Offers (Salary >= 100000, Remote = True) ---")
    if filtered_offers:
        for o in filtered_offers:
            print(o["candidate_name"], "-", o["company"], "-", o["location"], "- Salary:", o["salary"], "- Remote:", o["remote"])
    else:
        print("No offers match the constraints!")

    return filtered_offers


# =====================================================================
# Technique 2: MCDA (Utility Scoring)
# =====================================================================
DEFAULT_WEIGHTS = {
    "salary": 0.4,
    "growth_potential": 0.25,
    "work_culture": 0.15,
    "vacation_days": 0.1,
    "commute_time": 0.1
}


def normalize(values):
    min_v, max_v = min(values), max(values)
    if max_v == min_v:
        return [1.0 for _ in values]
    return [(v - min_v) / (max_v - min_v) for v in values]


def calculate_scores(offers, weights):
    if not offers:
        return []

    salaries = normalize([o["salary"] for o in offers])
    growth = normalize([o["growth_potential"] for o in offers])
    culture = normalize([o["work_culture"] for o in offers])
    vacation = normalize([o["vacation_days"] for o in offers])
    commute_raw = normalize([o["commute_time"] for o in offers])
    commute = [1 - c for c in commute_raw]

    scored_offers = []
    for i, o in enumerate(offers):
        score = (
            salaries[i] * weights.get("salary", 0) +
            growth[i] * weights.get("growth_potential", 0) +
            culture[i] * weights.get("work_culture", 0) +
            vacation[i] * weights.get("vacation_days", 0) +
            commute[i] * weights.get("commute_time", 0)
        )
        scored_offers.append({**o, "score": round(score, 4)})

    scored_offers.sort(key=lambda x: x["score"], reverse=True)
    return scored_offers


def run_mcda(job_offers):
    filtered_offers = filter_offers(job_offers, min_salary=100000, required_remote=True)
    ranked = calculate_scores(filtered_offers, DEFAULT_WEIGHTS)

    print("\n--- Ranked Offers (MCDA) ---")
    for o in ranked:
        print(f"{o['company']}: Score = {o['score']}")

    return ranked


# =====================================================================
# Technique 3: Decision Tree
# =====================================================================
FEATURE_COLS = ["salary", "commute_time", "vacation_days", "growth_potential", "work_culture", "job_security"]


def train_tree(df):
    X = df[FEATURE_COLS]
    y = df["recommended"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    tree_model = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree_model.fit(X_train, y_train)

    accuracy = tree_model.score(X_test, y_test)
    return tree_model, accuracy


def run_decision_tree(df, job_offers):
    tree_model, accuracy = train_tree(df)
    print(f"\n--- Decision Tree Accuracy: {accuracy:.2f} ---")

    filtered_offers = filter_offers(job_offers, min_salary=100000, required_remote=True)
    ranked = calculate_scores(filtered_offers, DEFAULT_WEIGHTS)

    print("\n--- Decision Tree Predictions on Ranked Offers ---")
    for o in ranked:
        features = pd.DataFrame([[o[col] for col in FEATURE_COLS]], columns=FEATURE_COLS)
        prediction = tree_model.predict(features)[0]
        label = "Recommended" if prediction == 1 else "Not Recommended"
        print(f"{o['company']}: {label} (Score: {o['score']})")

    return tree_model


# =====================================================================
# Technique 4: Genetic Algorithm (optimizing MCDA weights)
# =====================================================================
CRITERIA = ["salary", "growth_potential", "work_culture", "vacation_days", "commute_time"]


def random_weights():
    raw = [random.random() for _ in CRITERIA]
    total = sum(raw)
    return {k: v / total for k, v in zip(CRITERIA, raw)}


def fitness(weights, offers, true_labels):
    scored = calculate_scores(offers, weights)
    score_lookup = {o["candidate_name"]: o["score"] for o in scored}
    threshold = 0.5
    correct = 0
    for o in offers:
        predicted_label = 1 if score_lookup[o["candidate_name"]] >= threshold else 0
        actual_label = true_labels[o["candidate_name"]]
        if predicted_label == actual_label:
            correct += 1
    return correct / len(offers)


def crossover(parent1, parent2):
    child = {}
    for k in CRITERIA:
        child[k] = parent1[k] if random.random() < 0.5 else parent2[k]
    total = sum(child.values())
    return {k: v / total for k, v in child.items()}


def mutate(weights, mutation_rate=0.2, mutation_strength=0.1):
    mutated = dict(weights)
    for k in CRITERIA:
        if random.random() < mutation_rate:
            mutated[k] = max(0, mutated[k] + random.uniform(-mutation_strength, mutation_strength))
    total = sum(mutated.values())
    return {k: v / total for k, v in mutated.items()}


def genetic_algorithm(offers, true_labels, population_size=30, generations=50, elite_size=4):
    population = [random_weights() for _ in range(population_size)]
    best_weights = None
    best_fitness = -1

    for gen in range(generations):
        scored_population = [(w, fitness(w, offers, true_labels)) for w in population]
        scored_population.sort(key=lambda x: x[1], reverse=True)

        if scored_population[0][1] > best_fitness:
            best_fitness = scored_population[0][1]
            best_weights = scored_population[0][0]

        elites = [w for w, f in scored_population[:elite_size]]
        new_population = list(elites)

        while len(new_population) < population_size:
            parent1 = random.choice(elites)
            parent2 = random.choice(elites)
            child = crossover(parent1, parent2)
            child = mutate(child)
            new_population.append(child)

        population = new_population

        if (gen + 1) % 10 == 0:
            print(f"Generation {gen + 1}: Best Fitness = {best_fitness:.4f}")

    return best_weights, best_fitness


def run_genetic_algorithm(job_offers):
    filtered_offers = filter_offers(job_offers, min_salary=100000, required_remote=True)
    true_labels = {row["candidate_name"]: row["recommended"] for row in job_offers}

    print("\n--- Running Genetic Algorithm to Optimize MCDA Weights ---")
    random.seed(42)
    best_weights, best_fitness = genetic_algorithm(filtered_offers, true_labels)

    print("\n--- GA Optimized Weights ---")
    for k, v in best_weights.items():
        print(f"{k}: {v:.4f}")
    print(f"Fitness (accuracy vs recommended labels): {best_fitness:.4f}")

    print("\n--- Manual Weights vs GA Weights Comparison ---")
    print("Manual weights:", DEFAULT_WEIGHTS)
    print("GA weights:    ", {k: round(v, 4) for k, v in best_weights.items()})

    ranked_ga = calculate_scores(filtered_offers, best_weights)

    print("\n--- Ranked Offers using GA-Optimized Weights ---")
    for o in ranked_ga:
        print(f"{o['company']}: Score = {o['score']}")

    return best_weights, best_fitness


# =====================================================================
# Menu: pick ONE technique to run (they no longer all run together)
# =====================================================================
def main():
    df, job_offers = load_data()

    print("\n=== Job Offer Decision Assistant ===")
    print("1. Rule-Based Agent + CSP Filtering")
    print("2. MCDA (Utility Scoring)")
    print("3. Decision Tree Classifier")
    print("4. Genetic Algorithm (GA)")
    print("0. Exit")

    choice = input("\nChoose a technique to run (0-4): ").strip()

    if choice == "1":
        run_rule_based_csp(job_offers)
    elif choice == "2":
        run_mcda(job_offers)
    elif choice == "3":
        run_decision_tree(df, job_offers)
    elif choice == "4":
        run_genetic_algorithm(job_offers)
    elif choice == "0":
        print("Bye!")
    else:
        print("Invalid choice. Please enter a number from 0-4.")


if __name__ == "__main__":
    main()
