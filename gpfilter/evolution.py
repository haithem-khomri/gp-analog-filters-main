"""Main evolutionary loop and persistence of a run."""
import os
import pickle
import random
import statistics

from . import config, genetics
from .circuit import gain_curve
from .tree import to_text


def run(seed=None, n_generations=None, verbose=True, stop_on_success=True):
    """Run one evolution and return its history (a dict).

    Success means that the returned best circuit has zero mask error.

    Two "time to success" measures are recorded because the complexity penalty
    can rank a smaller, slightly imperfect circuit above a perfect larger one:
      first_success_generation       : first generation containing ANY perfect circuit
      best_ranked_success_generation : first generation whose best-RANKED circuit is perfect

    stop_on_success=True : stop at the first generation containing a perfect
        circuit; the best perfect circuit is returned.
    stop_on_success=False: always run ``n_generations`` (as in the paper's
        experiments); the best circuit of the final population is returned,
        so the complexity penalty can keep shrinking the circuit.
    """
    seed = config.SEED if seed is None else seed
    n_generations = config.N_GENERATIONS if n_generations is None else n_generations

    random.seed(seed)
    genetics.reset_evaluation_counter()
    population = genetics.create_population(config.POPULATION_SIZE)
    genetics.evaluate(population)

    rs, rl = config.termination()
    history = {"seed": seed, "mask": config.MASK_NAME,
               "source_resistance": rs, "load_resistance": rl,
               "best_fitness": [], "median_fitness": [],
               "gain_curves": [], "best_error": [], "best_nodes": [],
               "evaluations": [], "first_success_generation": None,
               "first_success_evaluations": None,
               "best_ranked_success_generation": None}

    for generation in range(n_generations + 1):
        perfect = [i for i in population if i.error <= config.SUCCESS_THRESHOLD]
        if perfect and history["first_success_generation"] is None:
            history["first_success_generation"] = generation
            history["first_success_evaluations"] = genetics.evaluation_count()
        pool = perfect if (perfect and stop_on_success) else population
        best = min(pool, key=lambda ind: ind.fitness)
        # first generation whose best-RANKED circuit (lowest fitness) is perfect
        top_ranked = min(population, key=lambda ind: ind.fitness)
        if (top_ranked.error <= config.SUCCESS_THRESHOLD
                and history["best_ranked_success_generation"] is None):
            history["best_ranked_success_generation"] = generation

        _, gain = gain_curve(best.tree_a, best.tree_b)
        history["best_fitness"].append(best.fitness)
        history["median_fitness"].append(statistics.median(i.fitness for i in population))
        history["gain_curves"].append(gain)
        history["best_error"].append(best.error)
        history["best_nodes"].append(best.n_nodes)
        history["evaluations"].append(genetics.evaluation_count())

        if verbose and (generation % 10 == 0 or (perfect and stop_on_success)):
            print(f"Generation {generation:3d} | fitness = {best.fitness:8.2f}"
                  f" | error = {best.error:8.2f} | nodes = {best.n_nodes:2d}")
        if perfect and stop_on_success:
            if verbose:
                print("Success (zero mask error): early stop.")
            break
        if generation < n_generations:
            population = genetics.next_generation(population)

    history["best"] = best
    history["success"] = best.error <= config.SUCCESS_THRESHOLD
    history["n_evaluations"] = genetics.evaluation_count()
    return history


def save(history, folder="results"):
    """Write the full history (pickle) and the best circuit (text) to ``folder``."""
    os.makedirs(folder, exist_ok=True)
    seed = history["seed"]
    with open(f"{folder}/history_seed{seed}.pkl", "wb") as file:
        pickle.dump(history, file)
    best = history["best"]
    with open(f"{folder}/best_seed{seed}.txt", "w", encoding="utf-8") as file:
        rs, rl = history.get("source_resistance", 0.0), history.get("load_resistance", float("inf"))
        rl_text = "inf" if rl == float("inf") else f"{rl:g}"
        file.write(f"mask: {history.get('mask', config.MASK_NAME)} | "
                   f"Rs: {rs:g} ohm | RL: {rl_text} ohm\n")
        file.write(f"fitness: {best.fitness:.3f} | error: {best.error:.3f} "
                   f"| nodes: {best.n_nodes}\n")
        file.write(f"A: {to_text(best.tree_a, 8)}\nB: {to_text(best.tree_b, 8)}\n")
