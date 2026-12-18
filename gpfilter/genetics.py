"""Genetic operators: individuals, selection, crossover, mutation, next generation."""
import math
import random

from . import config
from .fitness import evaluate_circuit, score
from .tree import (copy_tree, depth, draw_value, list_nodes, random_tree,
                   replace_content, to_text)

_evaluations = 0          # number of fitness evaluations since the last reset


def reset_evaluation_counter():
    global _evaluations
    _evaluations = 0


def evaluation_count():
    return _evaluations


# ============================================================ the individual
class Individual:
    """A circuit = two trees (A: input to output, B: output to ground) + its scores."""

    def __init__(self, tree_a, tree_b):
        self.tree_a = tree_a
        self.tree_b = tree_b
        self.fitness = None        # None = not evaluated yet
        self.error = None          # mask error (dB, summed)
        self.n_nodes = None        # total number of nodes

    def copy(self):
        clone = Individual(copy_tree(self.tree_a), copy_tree(self.tree_b))
        clone.fitness, clone.error, clone.n_nodes = self.fitness, self.error, self.n_nodes
        return clone

    def __str__(self):
        return f"A: {to_text(self.tree_a)}\nB: {to_text(self.tree_b)}"


# ================================================= population and evaluation
def create_population(n):
    return [Individual(random_tree(config.MAX_DEPTH), random_tree(config.MAX_DEPTH))
            for _ in range(n)]


def evaluate(population):
    """Compute the fitness of the individuals that do not have one yet."""
    global _evaluations
    for ind in population:
        if ind.fitness is None:
            ind.error, ind.n_nodes = evaluate_circuit(ind.tree_a, ind.tree_b)
            ind.fitness = score(ind.error, ind.n_nodes)
            _evaluations += 1


# ===================================================================== selection
def tournament(population):
    """Draw ``TOURNAMENT_SIZE`` individuals at random and return the best."""
    candidates = random.sample(population, config.TOURNAMENT_SIZE)
    return min(candidates, key=lambda ind: ind.fitness)


# ==================================================================== crossover
def crossover_trees(tree_1, tree_2):
    """Swap a random subtree between copies of two trees.

    If a child exceeds ``MAX_DEPTH`` the two parents are returned instead.
    """
    child_1, child_2 = copy_tree(tree_1), copy_tree(tree_2)
    node_1 = random.choice(list_nodes(child_1))
    node_2 = random.choice(list_nodes(child_2))
    saved = copy_tree(node_1)
    replace_content(node_1, node_2)
    replace_content(node_2, saved)
    if depth(child_1) > config.MAX_DEPTH or depth(child_2) > config.MAX_DEPTH:
        return copy_tree(tree_1), copy_tree(tree_2)
    return child_1, child_2


def crossover(parent_1, parent_2):
    """Cross A with A and B with B; return two children."""
    a1, a2 = crossover_trees(parent_1.tree_a, parent_2.tree_a)
    b1, b2 = crossover_trees(parent_1.tree_b, parent_2.tree_b)
    return Individual(a1, b1), Individual(a2, b2)


# ===================================================================== mutation
# Each mutation returns a new tree and never modifies its argument.
def mutate_value(tree):
    """Multiply the value of one leaf by a log-uniform factor.

    The factor lies in [0.5, 2]. Heritage masks also take, three times out of
    four, a fine step in [0.95, 1.05] so an LC notch can be tuned. That branch
    is off for the NCITIS masks and does not touch the random stream there.
    """
    tree = copy_tree(tree)
    leaf = random.choice([n for n in list_nodes(tree) if n.is_leaf()])
    if config.fine_value_mutation() and random.random() < 0.75:
        span = (0.95, 1.05)
    else:
        span = (0.5, 2.0)
    factor = 10 ** random.uniform(math.log10(span[0]), math.log10(span[1]))
    low, high = config.active_ranges()[leaf.kind]
    leaf.value = min(max(leaf.value * factor, low), high)
    return tree


def mutate_kind(tree):
    """A leaf changes component; SERIES becomes PARALLEL and vice versa."""
    tree = copy_tree(tree)
    node = random.choice(list_nodes(tree))
    if node.is_leaf():
        node.kind = random.choice([k for k in config.COMPONENTS if k != node.kind])
        node.value = draw_value(node.kind)
    else:
        node.kind = "PARALLEL" if node.kind == "SERIES" else "SERIES"
    return tree


def mutate_subtree(tree):
    """Replace one node by a small random tree (undone if the tree gets too deep)."""
    mutated = copy_tree(tree)
    target = random.choice(list_nodes(mutated))
    replace_content(target, random_tree(random.randint(1, 3)))
    if depth(mutated) > config.MAX_DEPTH:
        return copy_tree(tree)
    return mutated


def mutate_tree(tree):
    """Apply one of the three mutations, chosen uniformly."""
    return random.choice([mutate_value, mutate_kind, mutate_subtree])(tree)


def mutate_individual(ind):
    """Each tree mutates with probability ``MUTATION_RATE``; fitness must be recomputed."""
    tree_a, tree_b = copy_tree(ind.tree_a), copy_tree(ind.tree_b)
    if random.random() < config.MUTATION_RATE:
        tree_a = mutate_tree(tree_a)
    if random.random() < config.MUTATION_RATE:
        tree_b = mutate_tree(tree_b)
    return Individual(tree_a, tree_b)


# ============================================================ next generation
def next_generation(population):
    """Elitism, then tournament + crossover + mutation until the population is full.

    ``population`` must already be evaluated; the result is evaluated too.
    """
    ranked = sorted(population, key=lambda ind: ind.fitness)
    new_population = [ind.copy() for ind in ranked[:config.N_ELITES]]

    while len(new_population) < len(population):
        parent_1, parent_2 = tournament(population), tournament(population)
        if random.random() < config.CROSSOVER_RATE:
            child_1, child_2 = crossover(parent_1, parent_2)
        else:
            child_1, child_2 = parent_1.copy(), parent_2.copy()
        new_population.append(mutate_individual(child_1))
        new_population.append(mutate_individual(child_2))

    new_population = new_population[:len(population)]
    evaluate(new_population)
    return new_population
