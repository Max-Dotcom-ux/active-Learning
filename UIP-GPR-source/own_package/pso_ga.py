import numpy as np
import itertools
import random, operator, math
from deap import base
from deap import creator
from deap import tools

from deap.algorithms import varAnd
from deap.tools.selection import selRandom

def generate_part(dim, pmin, pmax, smin, smax, int_idx):
    int_mask = [0]*dim
    # If int_idx is a list, int_mask will indicate which dimensions are integers
    try:
        for i in int_idx:
            int_mask[i] = 1
    except TypeError:
        pass  # If int_idx is None, then int_mask will be all 0
    position = [
        random.uniform(pmin[idx], pmax[idx])
        if int_mask[idx] == 0
        else random.randint(int(math.ceil(pmin[idx])), int(math.floor(pmax[idx])))
        for idx in range(dim)
    ]
    part = creator.Particle(position)
    part.int_mask = int_mask
    part.speed = [
        random.uniform(-abs(smax[idx]), abs(smax[idx]))
        for idx in range(dim)
    ]
    part.pmin = pmin[:]
    part.pmax = pmax[:]
    try:
        for single_int_idx in int_idx:
            # To make the lb and ub have equal probability of being selected after applying round
            part.pmin[single_int_idx] = pmin[single_int_idx] - 0.499
            part.pmax[single_int_idx] = pmax[single_int_idx] + 0.499
    except TypeError:
        pass
    part.smin = smin
    part.smax = smax
    return part

def updateParticle(part, best, w, c1, c2):
    r1 = (random.uniform(0, 1) for _ in range(len(part)))
    r2 = (random.uniform(0, 1) for _ in range(len(part)))
    v_u1 = map(operator.mul, [c1 for _ in range(len(part))], map(operator.mul, r1, map(operator.sub, part.best, part)))
    v_u2 = map(operator.mul, [c2 for _ in range(len(part))], map(operator.mul, r2, map(operator.sub, best, part)))
    v_inertia = map(operator.mul, [w for _ in range(len(part))], part.speed)
    part.speed = list(map(operator.add, v_inertia, map(operator.add, v_u1, v_u2)))
    for i, speed in enumerate(part.speed):
        if abs(speed) < part.smin[i]:
            part.speed[i] = math.copysign(part.smin[i], speed)
        elif abs(speed) > part.smax[i]:
            part.speed[i] = math.copysign(part.smax[i], speed)
    pos = list(map(operator.add, part, part.speed))
    for idx, (p, lb, ub, int_idx) in enumerate(zip(pos, part.pmin, part.pmax, part.int_mask)):
        pos[idx] = min(max(p, lb), ub)
        '''
        if p<lb:
            pos[idx] = lb
        if p > ub:
            pos[idx] = ub
        '''
        if int_idx == 1:
            pos[idx] = round(pos[idx])
    part[:] = pos


def ga_hybrid_gaussianmutate(individual, sigma, low, up, indpb):
    size = len(individual)

    for i, xl, xu, s, mask in zip(range(size), low, up, sigma, individual.int_mask):
        if random.random() <= indpb:
            x = individual[i] + random.gauss(0, s)
            x = min(max(x, xl), xu)
            if mask == 1:
                x = round(x)
            individual[i] = x
    return individual,


def pso_ga(func, pmin, pmax, smin, smax, int_idx, params, ga, initial_guess=None):
    '''

    :param func:
    :param pmin:
    :param pmax:
    :param smin:
    :param smax:
    :param int_idx:
    :param params:
    :param ga:
    :param initial_guess: List of list, where each nested list is 1 initial guess vector you want to use.
    :return:
    '''
    # Setting params
    c1, c2, wmin, wmax, ga_iter_min, ga_iter_max, iter_gamma, ga_num_min, ga_num_max, num_beta,\
    tourn_size, cxpb, mutpb, indpd,\
    pso_iter, swarm_size = \
    params['c1'], params['c2'], params['wmin'], params['wmax'],\
    params['ga_iter_min'], params['ga_iter_max'], params['iter_gamma'],\
    params['ga_num_min'], params['ga_num_max'], params['num_beta'],\
    params['tourn_size'], params['cxpd'], params['mutpd'], params['indpd'],\
    params['pso_iter'], params['swarm_size']

    # int_idx must be a list. If a single number is given, convert to list.
    if isinstance(int_idx,int):
        int_idx = [int_idx]

    if not hasattr(creator, 'FitnessMin'):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, 'Particle'):
        creator.create("Particle", list, fitness=creator.FitnessMin, speed=list,
                       smin=None, smax=None, best=None, int_idx=None)

    toolbox = base.Toolbox()
    toolbox.register("particle", generate_part, dim=len(pmin), pmin=pmin, pmax=pmax, smin=smin, smax=smax, int_idx=int_idx)
    toolbox.register("population", tools.initRepeat, list, toolbox.particle)
    toolbox.register("update", updateParticle, c1=c1, c2=c2)
    toolbox.register("evaluate", func)

    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register(
        "mutate",
        ga_hybrid_gaussianmutate,
        low=pmin,
        up=pmax,
        indpb=indpd,
        sigma=[max((u - l) * params['mutation_sigma_fraction'], 1e-12) for u, l in zip(pmax, pmin)],
    )

    pop = toolbox.population(n=swarm_size)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    logbook = tools.Logbook()
    logbook.header = ["gen", "evals"] + stats.fields

    best = None
    pso_hof_num = max(1,round(ga_num_min * params['elite_fraction']))
    pso_hof = tools.HallOfFame(pso_hof_num)

    integer_indices = set(int_idx or [])

    # Custom swarm initialization. Continuous dimensions remain continuous;
    # only dimensions explicitly listed in int_idx are sampled as integers.
    def sample_interior_point(pmin, pmax):
        """
        Sample one point strictly inside the box if possible.
        If a dimension has no interior integer point, fall back to a valid random point.
        """
        point = []
        for dimension, (low, high) in enumerate(zip(pmin, pmax)):
            if dimension not in integer_indices:
                point.append(random.uniform(low, high))
                continue
            low_i = int(round(low))
            high_i = int(round(high))
            if high_i - low_i >= 2:
                point.append(random.randint(low_i + 1, high_i - 1))
            else:
                point.append(random.randint(low_i, high_i))
        return point

    def sample_middle_point(pmin, pmax):
        """
        Sample one middle-layer point near the center, while keeping some spread.
        """
        point = []
        for dimension, (low, high) in enumerate(zip(pmin, pmax)):
            if dimension not in integer_indices:
                center = (low + high) / 2.0
                half_width = (high - low) * params['middle_half_width_fraction']
                point.append(random.uniform(center - half_width, center + half_width))
                continue
            low_i = int(round(low))
            high_i = int(round(high))
            center = (low_i + high_i) / 2.0
            candidates = []
            c1 = int(np.floor(center))
            c2 = int(np.ceil(center))
            for c in [c1, c2, c1 - 1, c2 + 1]:
                if low_i <= c <= high_i:
                    candidates.append(c)
            candidates = sorted(list(set(candidates)))
            point.append(random.choice(candidates))
        return point

    boundary_points = [list(x) for x in itertools.product(*[[x, y] for x, y in zip(pmin, pmax)])]
    random.shuffle(boundary_points)

    if initial_guess is not None:
        seed_points = [list(x) for x in initial_guess]
        seed_eval_cache = {tuple(point): func(point) for point in seed_points}
        print('[INFO] swarm initialization: using external initial_guess only')
        print(f'  external seeds = {len(seed_points)}')
        print(f'  external seeds detail = {seed_points}')
    else:
        n_boundary = min(params['boundary_starts'], swarm_size)
        n_middle = min(params['middle_starts'], max(0, swarm_size - n_boundary))
        n_interior = max(0, swarm_size - n_boundary - n_middle)

        boundary_seed_points = boundary_points[:n_boundary]

        interior_points = []
        seen_points = set(tuple(x) for x in boundary_seed_points)
        while len(interior_points) < n_interior:
            p = sample_interior_point(pmin, pmax)
            if tuple(p) not in seen_points:
                interior_points.append(p)
                seen_points.add(tuple(p))

        middle_points = []
        while len(middle_points) < n_middle:
            p = sample_middle_point(pmin, pmax)
            if tuple(p) not in seen_points:
                middle_points.append(p)
                seen_points.add(tuple(p))

        seed_points = boundary_seed_points + interior_points + middle_points
        seed_eval_cache = {tuple(point): func(point) for point in seed_points}

        print('[INFO] swarm initialization: using internal default seeds')
        print(f'  boundary seeds = {len(boundary_seed_points)}')
        print(f'  interior seeds = {len(interior_points)}')
        print(f'  middle seeds   = {len(middle_points)}')
        print(f'  total seeds    = {len(seed_points)}')
        print(f'  boundary seeds detail = {boundary_seed_points}')
        print(f'  interior seeds detail = {interior_points}')
        print(f'  middle seeds detail   = {middle_points}')

    if len(seed_points) <= len(pop):
        for ig, single_p in zip(seed_points, pop):
            single_p[:] = ig
    else:
        print('Warning: More initial guesses given than the swarm population size!')
        for ig, single_p in zip(seed_points[:len(pop)], pop):
            single_p[:] = ig



    for g in range(pso_iter):
        # PSO segment first
        for part in pop:
            key = tuple(part)
            if key in seed_eval_cache:
                part.fitness.values = seed_eval_cache[key]
            else:
                part.fitness.values = toolbox.evaluate(part)


            # Note: Fitness comparisons will compare the weighted value. Since weight is negative,
            # the comparison would be opposite unless you specify .values instead.
            if not part.best or part.best.fitness.values[0] > part.fitness.values[0]:
                part.best = creator.Particle(part)
                part.best.fitness.values = part.fitness.values
            if not best or best.fitness.values[0] > part.fitness.values[0]:
                best = creator.Particle(part)
                best.fitness.values = part.fitness.values
        if ga:
            # GA segment
            # Start at min and approach max to ensure diversity towards end of PSO
            ga_pop = round(ga_num_min + (g/pso_iter)**num_beta*(ga_num_max-ga_num_min))
            ga_pop = max(2, min(int(ga_pop), swarm_size))
            ga_gen = round(ga_iter_min + (g/pso_iter)**iter_gamma*(ga_iter_max-ga_iter_min))
            if len(pso_hof) == 0:
                ga_mask = [1 for _ in range(ga_pop)] + [0 for _ in range(swarm_size-ga_pop)]
                random.shuffle(ga_mask)
                population = [x for x,mask in zip(pop, ga_mask) if mask == 1]
            else:
                retained_hof = list(pso_hof.items[:min(len(pso_hof), ga_pop - 1)])
                random_slots = ga_pop - len(retained_hof)
                ga_mask = [1 for _ in range(random_slots)] + [0 for _ in range(swarm_size - random_slots)]
                random.shuffle(ga_mask)
                population = [x for x, mask in zip(pop, ga_mask) if mask == 1] + retained_hof

            ga_pop = len(population)

            halloffame = tools.HallOfFame(ga_pop)
            halloffame.update(population)
            ga_eval = 0
            # Begin the generational process
            for gen in range(ga_gen):
                # Select the next generation individuals. Built in tournament selector does not work for multi-objective
                # offspring = toolbox.select(population, len(population))
                # Own selection using tournment. Will work for multi-objective.
                chosen = []
                for i in range(ga_pop):
                    aspirants = selRandom(population, tourn_size)
                    scores = [x.fitness.values[0] for x in aspirants]
                    f = lambda i: scores[i]
                    chosen_idx = min(range(len(scores)), key=f)
                    chosen.append(aspirants[chosen_idx])
                    pass
                offspring = chosen

                # Vary the pool of individuals
                offspring = varAnd(offspring, toolbox, cxpb, mutpb)

                # Evaluate the individuals with an invalid fitness
                invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
                ga_eval += len(invalid_ind)
                fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
                for ind, fit in zip(invalid_ind, fitnesses):
                    ind.fitness.values = fit

                # Update the hall of fame with the generated individuals
                halloffame.update(offspring)

                # Replace the current population by the offspring
                population[:] = offspring

            counter = 0
            if best.fitness.values[0] > halloffame[0].fitness.values[0]:
                best = creator.Particle(halloffame[0])
                best.fitness.values = halloffame[0].fitness.values
            for idx, mask in enumerate(ga_mask):
                if mask == 1:
                    try:
                        if pop[idx].fitness.values[0] > halloffame[counter].fitness.values[0]:
                            pop[idx] = halloffame[counter]
                            pop[idx].best = creator.Particle(pop[idx])
                            pop[idx].best.fitness.values = halloffame[counter].fitness.values
                        counter += 1
                    except IndexError:
                        break

        pso_hof.update(pop)

        # Gather all the fitnesses in one list and print the stats
        try:
            logbook.record(gen=g, evals=len(pop) + ga_eval, **stats.compile(pop))
        except UnboundLocalError:
            # Means ga=False and ga_eval is not assigned
            logbook.record(gen=g, evals=len(pop), **stats.compile(pop))
        #print(best)
        print(logbook.stream)

        # Move only after all fitness-dependent PSO/GA operations are complete.
        # The moved positions must be reevaluated in the next generation.
        if g < pso_iter - 1:
            inertia_denominator = max(1, pso_iter - 1)
            inertia = wmax - (wmax - wmin) * g / inertia_denominator
            for part in pop:
                toolbox.update(part, best=best, w=inertia)
                if part.fitness.valid:
                    del part.fitness.values

    print(best.fitness.values)
    return pop, logbook, best
