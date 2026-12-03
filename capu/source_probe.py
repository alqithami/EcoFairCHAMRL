"""Run the reviewed upstream step/observation methods in a deterministic fixture.

This is a source-level integration probe, not the full Gym training environment.
The selected functions are compiled from the unchanged, hash-verified file; no
upstream imports, command-line driver, optional modules, or training are run.
NumPy is required only for this probe and its tests, not for the transport.
"""

import ast
import hashlib
from pathlib import Path
from types import MethodType, SimpleNamespace

from .adapter import SOURCE_SHA256


def load_source_methods(source_path):
    import numpy as np
    data = Path(source_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("upstream source changed: review the adapter before running this probe")
    tree = ast.parse(data.decode("utf-8"), filename=str(source_path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("compute_gini", "compute_minmax_ratio"):
            selected.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "MultiAgentMaritimeEnv":
            selected.extend(x for x in node.body if isinstance(x, ast.FunctionDef)
                            and x.name in ("_get_obs", "step"))
    if {x.name for x in selected} != {"compute_gini", "compute_minmax_ratio", "_get_obs", "step"}:
        raise ValueError("reviewed source functions not found")
    module = ast.Module(body=selected, type_ignores=[])
    namespace = {"np": np, "List": list, "GYM_NEW_API": True}
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace


def make_source_probe(source_path=None, *, max_steps=60):
    import numpy as np
    if source_path is None:
        source_path = Path(__file__).resolve().parents[1] / "EcoFairCHMARL.py"
    methods = load_source_methods(source_path)
    env = SimpleNamespace(
        num_ports=3, num_vessels=2, current_step=0, max_steps=max_steps,
        hl_update_interval=5, speed_levels=[0.5, 0.75, 1.0],
        action_size_per_vessel=9, IDLE_LOAD=0.25, QUEUE_LOAD=0.10,
        debug_mode=False, weather_enabled=False, global_emissions=0.0,
        emission_cap_enabled=True, emission_cap_value=1000.0,
        fairness_enabled=True, gamma_emis=10.0, gamma_fair=5.0,
        ports=[{"name": f"Port_{i}", "capacity": 3} for i in range(3)],
        distances=np.array([[0, 100, 150], [100, 0, 125], [150, 125, 0]], dtype=float),
        port_occupancy=np.array([1, 1, 0], dtype=int),
        vessel_specs=[{"id": "Vessel_0", "max_speed": 16, "fuel_curve_factor": 0.0007},
                      {"id": "Vessel_1", "max_speed": 18, "fuel_curve_factor": 0.0008}],
        vessel_states=[], episode_fuel_usage=[0.0, 0.0],
    )
    for port in (0, 1):
        env.vessel_states.append({
            "status": "IDLE", "current_port": port, "high_level_directive": port,
            "chosen_speed_factor": 1.0, "destination_port": -1,
            "remaining_distance": 0.0, "current_speed": 0.0,
            "fuel_used_this_trip": 0.0, "total_fuel_used_episode": 0.0,
            "queue_time": 0.0,
        })
    env._get_obs = MethodType(methods["_get_obs"], env)
    env.step = MethodType(methods["step"], env)
    return env
