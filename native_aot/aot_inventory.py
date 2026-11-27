"""Positive build/dispatch lists. No directory discovery or wildcard imports."""

DAS_COMMANDS = """
analyst assistant auto_evolve_core auto_researcher autonomous capability_system
code_sandbox demo dual_reflection evolution_pressure health hmi human_evolution
knot_growth llm_bridge local_agi local_llm local_validate m4_accelerate
metric_perturbation negation_knot order_audit organic_scheduler os_layer
paper_writer parallel_reason real_corpus self_evolve self_improvement spectral
spectral_natural static_time unified_evolution unified_math_physics validate
""".split()
ROOT_COMMANDS = """
make_hyperworld_assets run_24h run_autonomous_24h run_autonomous_agi
run_broad_rotation run_das_assistant run_h2q_world run_hmi run_hyperssm_transfer
run_hyperworld_group run_hyperworld_perm_long run_hyperworld_reset_diag
run_hyperworld_se3 run_hyperworld_stream run_local_agi run_rotation_evaluation
run_spectral_experiments run_static_agi run_unified_agi
""".split()
COMMANDS = frozenset(["das_agi." + name for name in DAS_COMMANDS] + ROOT_COMMANDS)
MODULES = COMMANDS.union(
    {"das_agi", "hyperworld"},
    ("das_agi." + name for name in
     "agi clifford core embedding h2q_local_world local_assistant memory reasoning rotation_memory".split()),
    ("hyperworld." + name for name in "algebra gate models scan se3_data stream tasks".split()),
)
