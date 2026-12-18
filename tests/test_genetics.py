import random
import statistics

from gpfilter import config, genetics
from gpfilter.tree import is_valid, to_text


def _population(n=60, seed=0):
    random.seed(seed)
    population = genetics.create_population(n)
    genetics.evaluate(population)
    return population


def test_crossover_gives_valid_children_and_keeps_parents():
    population = _population()
    for _ in range(300):
        p1, p2 = random.sample(population, 2)
        before = (str(p1), str(p2))
        for child in genetics.crossover(p1, p2):
            assert is_valid(child.tree_a, config.MAX_DEPTH)
            assert is_valid(child.tree_b, config.MAX_DEPTH)
        assert (str(p1), str(p2)) == before


def test_mutations_are_valid_and_do_not_touch_the_parent():
    population = _population()
    for mutation in (genetics.mutate_value, genetics.mutate_kind, genetics.mutate_subtree):
        for _ in range(300):
            tree = random.choice(population).tree_a
            before = to_text(tree, 12)
            assert is_valid(mutation(tree), config.MAX_DEPTH)
            assert to_text(tree, 12) == before


def test_tournament_favours_good_individuals():
    population = _population()
    winners = [genetics.tournament(population).fitness for _ in range(1000)]
    assert statistics.median(winners) < statistics.median(i.fitness for i in population)


def test_elitism_never_loses_the_best():
    population = _population()
    best = [min(i.fitness for i in population)]
    for _ in range(10):
        population = genetics.next_generation(population)
        assert len(population) == 60
        best.append(min(i.fitness for i in population))
    assert all(b2 <= b1 + 1e-9 for b1, b2 in zip(best, best[1:]))


def test_config_override_is_restored():
    with config.override(MAX_DEPTH=2):
        assert config.MAX_DEPTH == 2
    assert config.MAX_DEPTH == 4
