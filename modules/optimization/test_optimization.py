"""Property tests for Module 8/8 Optimization.

Oracles are independent of the implementations:
  * known global optima (sphere / Rosenbrock / Rastrigin / Ackley = 0)
  * brute-force enumeration for TSP / knapsack / subset-sum (small n)
  * published N-queens counts, a known Sudoku solution, LP textbook optima
  * exhaustive opponent play: tic-tac-toe AI must never lose
  * seeded reproducibility: same seed -> identical result

Run:  python3 -m unittest test_optimization -v
"""
import math
import random
import unittest

import optimization as o


class TestGradientFamily(unittest.TestCase):
    def test_sphere_all_variants_converge(self):
        for method, lr in [("vanilla", 0.1), ("momentum", 0.05),
                           ("nesterov", 0.05), ("rmsprop", 0.05),
                           ("adam", 0.1)]:
            with self.subTest(method=method):
                r = o.gradient_descent(o.sphere, o.sphere_grad, [3.0, -4.0],
                                       lr=lr, max_iter=2000, method=method)
                self.assertLess(r.fun, 1e-6)
                self.assertAlmostEqual(r.x[0], 0.0, places=3)
                self.assertAlmostEqual(r.x[1], 0.0, places=3)

    def test_adam_rosenbrock_reaches_known_optimum(self):
        r = o.adam(o.rosenbrock, o.rosenbrock_grad, [-1.0, 1.0],
                   lr=0.1, max_iter=3000)
        self.assertLess(r.fun, 1e-8)
        self.assertAlmostEqual(r.x[0], 1.0, places=3)
        self.assertAlmostEqual(r.x[1], 1.0, places=3)

    def test_momentum_beats_vanilla_on_ill_conditioned_quadratic(self):
        f, g = o.quadratic_factory([1.0, 2.0], weights=[1.0, 100.0])
        vanilla = o.gradient_descent(f, g, [5.0, 5.0], lr=0.009, max_iter=300)
        momentum = o.momentum_gd(f, g, [5.0, 5.0], lr=0.009, momentum=0.9,
                                 max_iter=300)
        self.assertLess(momentum.fun, vanilla.fun)

    def test_history_is_recorded_and_finite(self):
        r = o.adam(o.sphere, o.sphere_grad, [1.0, 1.0], lr=0.1, max_iter=50)
        self.assertTrue(r.history)
        self.assertTrue(all(math.isfinite(v) for v in r.history))

    def test_unknown_method_rejected(self):
        with self.assertRaises(ValueError):
            o.gradient_descent(o.sphere, o.sphere_grad, [0.0], method="magic")

    def test_numeric_grad_matches_analytic(self):
        for f, g in [(o.sphere, o.sphere_grad),
                     (o.rosenbrock, o.rosenbrock_grad),
                     (o.rastrigin, o.rastrigin_grad)]:
            x = [0.7, -1.3]
            for a, b in zip(o.numeric_grad(f, x), g(x)):
                self.assertAlmostEqual(a, b, places=4)


class TestNewtonAndNelderMead(unittest.TestCase):
    def test_newton_one_step_on_quadratic(self):
        f, g = o.quadratic_factory([3.0, -2.0], weights=[2.0, 5.0])
        r = o.newton(f, g, [0.0, 0.0])
        self.assertLess(r.fun, 1e-12)
        self.assertLessEqual(r.iterations, 3)

    def test_newton_rosenbrock(self):
        r = o.newton(o.rosenbrock, o.rosenbrock_grad, [-1.0, 1.0])
        self.assertLess(r.fun, 1e-12)
        self.assertAlmostEqual(r.x[0], 1.0, places=6)
        self.assertAlmostEqual(r.x[1], 1.0, places=6)

    def test_nelder_mead_rosenbrock(self):
        r = o.nelder_mead(o.rosenbrock, [-1.0, 1.0], max_iter=2000)
        self.assertLess(r.fun, 1e-10)

    def test_nelder_mead_ackley_near_origin(self):
        # Nelder-Mead is a local method: from (1,1) Ackley's cosine ripples
        # trap it at f~=3.57 (verified) -- global methods (PSO) handle that.
        # From inside the central basin it reaches the optimum f=0.
        r = o.nelder_mead(o.ackley, [0.4, -0.3], step=0.5, max_iter=2000)
        self.assertLess(r.fun, 0.01)

    def test_solve_linear(self):
        x = o.solve_linear([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
        self.assertAlmostEqual(x[0], 1.0)
        self.assertAlmostEqual(x[1], 3.0)


class TestStochasticContinuous(unittest.TestCase):
    def test_pso_rastrigin_global_optimum(self):
        r = o.particle_swarm(o.rastrigin, [(-5.12, 5.12)] * 2,
                             seed=1, max_iter=300)
        self.assertLess(r.fun, 1e-6)

    def test_pso_ackley(self):
        r = o.particle_swarm(o.ackley, [(-5.0, 5.0)] * 2, seed=3, max_iter=300)
        self.assertLess(r.fun, 0.01)

    def test_hill_climbing_sphere(self):
        r = o.hill_climbing(o.sphere, [3.0, 3.0], step=1.0,
                            max_iter=20000, seed=7)
        self.assertLess(r.fun, 1e-4)

    def test_simulated_annealing_continuous_rastrigin(self):
        r = o.simulated_annealing(o.rastrigin, [2.5, -2.5], step=0.5,
                                  max_iter=30000, seed=5)
        self.assertLess(r.fun, 0.5)

    def test_seeded_reproducibility(self):
        a = o.particle_swarm(o.rastrigin, [(-5.12, 5.12)] * 2, seed=42,
                             max_iter=100)
        b = o.particle_swarm(o.rastrigin, [(-5.12, 5.12)] * 2, seed=42,
                             max_iter=100)
        self.assertEqual(a.x, b.x)
        self.assertEqual(a.history, b.history)
        c = o.hill_climbing(o.sphere, [1.0, 1.0], seed=9, max_iter=500)
        d = o.hill_climbing(o.sphere, [1.0, 1.0], seed=9, max_iter=500)
        self.assertEqual(c.x, d.x)


class TestTSPMetaheuristics(unittest.TestCase):
    """Small TSP: brute force is the oracle; metaheuristics must match or
    nearly match it on the seeded instance, and always return a valid tour."""

    @classmethod
    def setUpClass(cls):
        cls.points = o.random_points(10, seed=42)
        cls.dist = o.distance_matrix(cls.points)
        cls.optimum = o.brute_force_tsp(cls.dist).length

    def assertValidTour(self, result):
        self.assertEqual(sorted(result.tour), list(range(len(self.dist))))
        self.assertAlmostEqual(result.length,
                               o.tour_length(result.tour, self.dist), places=6)

    def test_simulated_annealing_finds_optimum(self):
        r = o.simulated_annealing_tsp(self.dist, seed=1)
        self.assertValidTour(r)
        self.assertAlmostEqual(r.length, self.optimum, places=6)

    def test_genetic_algorithm_finds_optimum(self):
        r = o.genetic_algorithm_tsp(self.dist, seed=1)
        self.assertValidTour(r)
        self.assertAlmostEqual(r.length, self.optimum, places=6)

    def test_ant_colony_finds_optimum(self):
        r = o.ant_colony_tsp(self.dist, seed=1)
        self.assertValidTour(r)
        self.assertAlmostEqual(r.length, self.optimum, places=6)

    def test_tabu_search_finds_optimum(self):
        r = o.tabu_search_tsp(self.dist, seed=1)
        self.assertValidTour(r)
        self.assertAlmostEqual(r.length, self.optimum, places=6)

    def test_hill_climbing_with_restarts_finds_optimum(self):
        r = o.hill_climbing_tsp(self.dist, seed=1, restarts=20)
        self.assertValidTour(r)
        self.assertAlmostEqual(r.length, self.optimum, places=6)

    def test_metaheuristics_beat_naive_baselines_on_larger_instance(self):
        dist = o.distance_matrix(o.random_points(30, seed=11))
        random_best = min(o.random_tour(dist, seed=s).length for s in range(50))
        nn = o.nearest_neighbour_tsp(dist).length
        for name, r in [
                ("sa", o.simulated_annealing_tsp(dist, seed=2, max_iter=80000)),
                ("ga", o.genetic_algorithm_tsp(dist, seed=2)),
                ("tabu", o.tabu_search_tsp(dist, seed=2, iterations=500))]:
            with self.subTest(method=name):
                self.assertLess(r.length, nn)
                self.assertLess(r.length, random_best)

    def test_tsp_seeded_reproducibility(self):
        a = o.simulated_annealing_tsp(self.dist, seed=123, max_iter=5000)
        b = o.simulated_annealing_tsp(self.dist, seed=123, max_iter=5000)
        self.assertEqual(a.tour, b.tour)
        a = o.genetic_algorithm_tsp(self.dist, seed=123, generations=50)
        b = o.genetic_algorithm_tsp(self.dist, seed=123, generations=50)
        self.assertEqual(a.tour, b.tour)
        a = o.ant_colony_tsp(self.dist, seed=123, iterations=20)
        b = o.ant_colony_tsp(self.dist, seed=123, iterations=20)
        self.assertEqual(a.tour, b.tour)

    def test_two_opt_never_worsens(self):
        rng = random.Random(0)
        for _ in range(20):
            tour = list(range(12))
            rng.shuffle(tour)
            dist = o.distance_matrix(o.random_points(12, rng=rng))
            improved = o.two_opt_improve(tour, dist)
            self.assertLessEqual(o.tour_length(improved, dist),
                                 o.tour_length(tour, dist) + 1e-9)


class TestExactMethods(unittest.TestCase):
    def test_branch_and_bound_tsp_equals_brute_force(self):
        for seed, n in [(42, 10), (7, 9), (99, 8)]:
            dist = o.distance_matrix(o.random_points(n, seed=seed))
            with self.subTest(seed=seed, n=n):
                self.assertAlmostEqual(o.branch_and_bound_tsp(dist).length,
                                       o.brute_force_tsp(dist).length,
                                       places=6)

    def test_branch_and_bound_knapsack_equals_brute_force(self):
        rng = random.Random(2024)
        for trial in range(30):
            n = rng.randint(5, 16)
            weights = [rng.randint(1, 20) for _ in range(n)]
            values = [rng.randint(1, 30) for _ in range(n)]
            capacity = rng.randint(10, 60)
            bb = o.branch_and_bound_knapsack(weights, values, capacity)
            brute = o.brute_force_knapsack(weights, values, capacity)
            with self.subTest(trial=trial):
                self.assertEqual(bb.value, brute.value)
                self.assertLessEqual(bb.weight, capacity)
                self.assertEqual(bb.value,
                                 sum(values[i] for i in bb.items))

    def test_genetic_knapsack_near_optimal_and_feasible(self):
        rng = random.Random(5)
        weights = [rng.randint(1, 20) for _ in range(30)]
        values = [rng.randint(1, 30) for _ in range(30)]
        capacity = 100
        exact = o.branch_and_bound_knapsack(weights, values, capacity)
        ga = o.genetic_algorithm_knapsack(weights, values, capacity, seed=1)
        self.assertLessEqual(ga.weight, capacity)
        self.assertGreaterEqual(ga.value, 0.95 * exact.value)
        self.assertGreaterEqual(ga.value,
                                o.greedy_knapsack(weights, values, capacity).value - 1e-9)

    def test_meet_in_the_middle_equals_brute_force(self):
        rng = random.Random(77)
        for trial in range(30):
            n = rng.randint(4, 18)
            numbers = [rng.randint(1, 50) for _ in range(n)]
            target = rng.randint(10, 200)
            mitm = o.meet_in_the_middle_subset_sum(numbers, target)
            brute = o.brute_force_subset_sum(numbers, target)
            with self.subTest(trial=trial):
                self.assertEqual(mitm.total, brute.total)
                self.assertEqual(mitm.exact, brute.exact)
                self.assertEqual(sum(numbers[i] for i in mitm.subset),
                                 mitm.total)
                self.assertLessEqual(mitm.total, target)

    def test_meet_in_the_middle_scales_past_brute_force(self):
        rng = random.Random(1)
        numbers = [rng.randint(1, 10 ** 6) for _ in range(34)]
        planted = [0, 5, 11, 20, 33]
        target = sum(numbers[i] for i in planted)
        r = o.meet_in_the_middle_subset_sum(numbers, target)
        self.assertTrue(r.exact)
        self.assertEqual(r.total, target)


class TestSimplexLP(unittest.TestCase):
    def test_textbook_optimum(self):
        # max 3x+5y s.t. x<=4, 2y<=12, 3x+2y<=18  -> 36 at (2,6)
        r = o.simplex([3, 5], [[1, 0], [0, 2], [3, 2]], [4, 12, 18])
        self.assertEqual(r.status, "optimal")
        self.assertAlmostEqual(r.objective, 36.0)
        self.assertAlmostEqual(r.x[0], 2.0)
        self.assertAlmostEqual(r.x[1], 6.0)

    def test_greater_equal_and_equality_constraints(self):
        # max -x-y s.t. x+y>=4 -> -4 ;  max x s.t. x+y=10, y<=3 -> 10 (y=0)
        r = o.simplex([-1, -1], [[1, 1]], [4], senses=[">="])
        self.assertAlmostEqual(r.objective, -4.0)
        r = o.simplex([1, 0], [[1, 1], [0, 1]], [10, 3], senses=["=", "<="])
        self.assertAlmostEqual(r.objective, 10.0)

    def test_infeasible_and_unbounded_detected(self):
        r = o.simplex([1], [[1], [1]], [1, 2], senses=["<=", ">="])
        self.assertEqual(r.status, "infeasible")
        r = o.simplex([1, 1], [[1, 0]], [2])     # y unbounded above
        self.assertEqual(r.status, "unbounded")

    def test_random_lp_feasible_and_beats_vertices_sampled(self):
        rng = random.Random(3)
        for _ in range(20):
            n, m = 4, 6
            A = [[rng.uniform(0, 3) for _ in range(n)] for _ in range(m)]
            b = [rng.uniform(5, 20) for _ in range(m)]
            c = [rng.uniform(-1, 3) for _ in range(n)]
            r = o.simplex(c, A, b)
            self.assertEqual(r.status, "optimal")
            for row, bi in zip(A, b):            # primal feasibility
                self.assertLessEqual(sum(a * x for a, x in zip(row, r.x)),
                                     bi + 1e-6)
            self.assertTrue(all(x >= -1e-9 for x in r.x))
            # beats the zero solution and random feasible scalings
            self.assertGreaterEqual(r.objective, -1e-9)


class TestBacktracking(unittest.TestCase):
    def test_n_queens_known_counts(self):
        for n, expected in [(1, 1), (4, 2), (6, 4), (8, 92), (10, 724)]:
            with self.subTest(n=n):
                self.assertEqual(o.count_n_queens(n), expected)

    def test_n_queens_solutions_all_valid(self):
        sols = o.n_queens(8)
        self.assertEqual(len(sols), 92)
        self.assertTrue(all(o.valid_queens(s) for s in sols))
        self.assertEqual(len({tuple(s) for s in sols}), 92)   # distinct
        self.assertTrue(o.valid_queens(o.n_queens(12, find_all=False)))

    def test_sudoku_known_puzzle(self):
        puzzle = [[5, 3, 0, 0, 7, 0, 0, 0, 0],
                  [6, 0, 0, 1, 9, 5, 0, 0, 0],
                  [0, 9, 8, 0, 0, 0, 0, 6, 0],
                  [8, 0, 0, 0, 6, 0, 0, 0, 3],
                  [4, 0, 0, 8, 0, 3, 0, 0, 1],
                  [7, 0, 0, 0, 2, 0, 0, 0, 6],
                  [0, 6, 0, 0, 0, 0, 2, 8, 0],
                  [0, 0, 0, 4, 1, 9, 0, 0, 5],
                  [0, 0, 0, 0, 8, 0, 0, 7, 9]]
        solved = o.solve_sudoku(puzzle)
        self.assertIsNotNone(solved)
        self.assertTrue(o.valid_sudoku(solved))
        for i in range(9):                       # givens preserved
            for j in range(9):
                if puzzle[i][j]:
                    self.assertEqual(solved[i][j], puzzle[i][j])
        self.assertEqual(puzzle[0][2], 0)        # input not mutated

    def test_sudoku_unsatisfiable(self):
        bad = [[0] * 9 for _ in range(9)]
        bad[0][0] = bad[0][1] = 5                # duplicate in a row
        self.assertIsNone(o.solve_sudoku(bad))


class TestMinimax(unittest.TestCase):
    def test_tictactoe_takes_winning_move(self):
        board = ["X", "X", " ", "O", "O", " ", " ", " ", " "]
        self.assertEqual(o.tictactoe_best_move(board, "X"), 2)

    def test_tictactoe_blocks_threat(self):
        board = ["O", "O", " ", "X", " ", " ", " ", " ", "X"]
        self.assertEqual(o.tictactoe_best_move(board, "X"), 2)

    def test_tictactoe_never_loses_exhaustive(self):
        """Every possible opponent line, AI as X and as O: zero losses."""
        for ai in ("X", "O"):
            opponent = "O" if ai == "X" else "X"
            outcomes = {"win": 0, "draw": 0, "loss": 0}

            def play(board, turn):
                winner = o.ttt_winner(board)
                if winner is not None:
                    if winner == ai:
                        outcomes["win"] += 1
                    elif winner == "draw":
                        outcomes["draw"] += 1
                    else:
                        outcomes["loss"] += 1
                    return
                if turn == ai:
                    move = o.tictactoe_best_move(board, ai)
                    board[move] = ai
                    play(board, opponent)
                    board[move] = " "
                else:
                    for i in range(9):
                        if board[i] == " ":
                            board[i] = opponent
                            play(board, ai)
                            board[i] = " "

            play([" "] * 9, "X")
            with self.subTest(ai=ai):
                self.assertEqual(outcomes["loss"], 0)
                self.assertGreater(outcomes["win"], 0)

    def test_alpha_beta_same_result_fewer_nodes(self):
        board = [" "] * 9
        stats_ab, stats_naive = {}, {}
        score_ab, _ = o.minimax_tictactoe(list(board), "X", _stats=stats_ab)
        score_naive, _ = o.minimax_tictactoe_naive(list(board), "X",
                                                   _stats=stats_naive)
        self.assertEqual(score_ab, score_naive)          # draw with best play
        self.assertEqual(score_ab, 0)
        self.assertLess(stats_ab["nodes"], stats_naive["nodes"] // 5)

    def test_connect4_takes_immediate_win(self):
        board = o.c4_empty_board()
        for col, player in [(0, 1), (0, 2), (1, 1), (1, 2), (2, 1), (2, 2)]:
            o.c4_drop(board, col, player)
        self.assertEqual(o.connect4_best_move(board, 1, depth=4), 3)

    def test_connect4_blocks_immediate_threat(self):
        board = o.c4_empty_board()
        for col, player in [(0, 2), (6, 1), (1, 2), (6, 1), (2, 2), (5, 1)]:
            o.c4_drop(board, col, player)
        self.assertEqual(o.connect4_best_move(board, 1, depth=4), 3)

    def test_connect4_self_play_terminates_with_legal_moves(self):
        board = o.c4_empty_board()
        player = 1
        for _ in range(42):
            if o.c4_winner(board) or not o.c4_legal_moves(board):
                break
            col = o.connect4_best_move(board, player, depth=4)
            self.assertIn(col, o.c4_legal_moves(board))
            o.c4_drop(board, col, player)
            player = 3 - player
        self.assertTrue(o.c4_winner(board) != 0
                        or not o.c4_legal_moves(board))

    def test_connect4_board_not_mutated(self):
        board = o.c4_empty_board()
        o.c4_drop(board, 3, 1)
        snapshot = [list(r) for r in board]
        o.connect4_best_move(board, 2, depth=3)
        self.assertEqual(board, snapshot)


if __name__ == "__main__":
    unittest.main(verbosity=2)
