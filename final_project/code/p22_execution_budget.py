"""Motion-wall-time admission for a frozen P22 route. No Isaac imports.

All times exclude capture, mapping and planning. A prediction is not a hard
upper bound. The caller retains the existing reachability and safety checks.
"""
import json
import math
from pathlib import Path
import statistics

HZ = 120.0
ALPHA = 0.25
LIMITS = ([2.5] * 7 + [90.0], [25.0] * 7 + [240.0], [2500.0] * 7 + [16000.0])


def nominal_seconds(start, goal):
    if len(start) != 8 or len(goal) != 8:
        raise ValueError("expected seven joints and table angle in degrees")
    delta = [abs(float(b) - float(a)) for a, b in zip(start, goal)]
    if not all(math.isfinite(x) for x in delta):
        raise ValueError("non-finite actuator state")
    terms = ([1.875 * x for x in delta],
             [10 / math.sqrt(3) * x for x in delta], [60 * x for x in delta])
    bounds = [(x / (0.55 * limit)) ** (1 / order)
              for order, (values, limits) in enumerate(zip(terms, LIMITS), 1)
              for x, limit in zip(values, limits)]
    return math.ceil(HZ * max(2.4, *bounds) - 1e-10) / HZ + 72 / HZ


def q75(values):
    values = sorted(values)
    if not values:
        raise ValueError("empty calibration")
    return values[math.ceil(0.75 * len(values)) - 1]


def calibrate(rows):
    """Fit only on complete historical runs, in their original order."""
    scale = statistics.median(r["wall"] / r["sim"] for r in rows)
    reserve = q75([r["extra"] for r in rows])
    previous = {}
    squared_errors = []
    for row in rows:
        key = row["run_id"]
        forecast = scale * (row["nominal"] + previous.get(key, reserve))
        squared_errors.append((row["wall"] - forecast) ** 2)
        previous[key] = row["extra"]
    return {"wall_scale": scale, "reserve_q75_sim_s": reserve,
            "initial_mse_wall_s2": statistics.mean(squared_errors),
            "alpha": ALPHA, "lambda": 1.0}


class Predictor:
    def __init__(self, calibration, mode):
        if mode not in ("fixed_q75", "previous_residual", "risk_aware"):
            raise ValueError("unknown budget predictor")
        self.mode = mode
        self.scale = float(calibration["wall_scale"])
        self.reserve = float(calibration["reserve_q75_sim_s"])
        self.previous = self.reserve
        self.mse = float(calibration["initial_mse_wall_s2"])
        self.alpha = float(calibration["alpha"])
        self.weight = float(calibration["lambda"])
        if not (self.scale > 0 and self.reserve >= 0 and self.mse >= 0
                and 0 < self.alpha <= 1 and self.weight >= 0):
            raise ValueError("invalid calibration")

    def predict(self, nominal):
        reserve = self.reserve if self.mode == "fixed_q75" else self.previous
        point = self.scale * (nominal + reserve)
        margin = self.weight * math.sqrt(self.mse) if self.mode == "risk_aware" else 0.0
        return {"point_s": point, "margin_s": margin, "forecast_s": point + margin}

    def update(self, nominal, sim, wall):
        if not all(math.isfinite(x) and x > 0 for x in (nominal, sim, wall)):
            raise ValueError("invalid measured motion duration")
        point = self.scale * (nominal + self.previous)
        self.mse = (1 - self.alpha) * self.mse + self.alpha * (wall - point) ** 2
        self.previous = max(0.0, sim - nominal)


class ExecutionBudget:
    """Called at safe action boundaries by the mapper process only."""
    def __init__(self, run, config):
        self.run = Path(run).resolve()
        self.cap = float(config["motion_wall_cap_s"])
        if not math.isfinite(self.cap) or self.cap <= 0:
            raise ValueError("invalid motion budget")
        self.predictor = Predictor(config["calibration"], config["mode"])
        self.spent = 0.0
        self.pending = None
        self.events = self.run / "execution_budget" / "events.jsonl"
        self.events.parent.mkdir(exist_ok=True)
        if self.events.exists():
            raise FileExistsError(self.events)

    def record(self, event):
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")

    def admit(self, plan, route_index, observation):
        if self.pending is not None:
            raise RuntimeError("previous motion has not been settled")
        index = int(observation.observation_index)
        path = self.run / "route_reachability" / ("plan_%06d.json" % plan.map_version)
        route = json.loads(path.read_text(encoding="utf-8"))
        row = route["preflight"]["candidates"][route_index]
        candidate = plan.route_candidate_ids[route_index]
        if not route["preflight"]["approved"] or row["candidate_id"] != candidate:
            raise ValueError("budget forecast is detached from approved route")
        start = list(observation.fr3_joint_positions_rad) + [math.degrees(observation.turntable_angle_rad)]
        goal = list(row["position_rad"]) + [float(row["table_deg"])]
        nominal = nominal_seconds(start, goal)
        estimate = self.predictor.predict(nominal)
        remaining = self.cap - self.spent
        admitted = estimate["forecast_s"] <= remaining
        self.record({"event": "admission", "observation_index": index, "plan_id": plan.plan_id,
                     "candidate_id": candidate, "route_index": route_index,
                     "nominal_sim_s": nominal, "spent_s": self.spent, "remaining_s": remaining,
                     "cap_s": self.cap, "mode": self.predictor.mode, **estimate, "admitted": admitted})
        if admitted:
            self.pending = (index + 1, nominal)
        return admitted

    def complete(self, observation_index):
        if self.pending is None or self.pending[0] != observation_index:
            raise ValueError("motion completion is out of order")
        _, predicted_nominal = self.pending
        path = self.run / "robot_trajectory" / ("to_observation_%04d.json" % observation_index)
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("status") != "arrived":
            raise ValueError("cannot debit an unsuccessful motion as completed")
        sim, wall = float(row["simulation_motion_s"]), float(row["motion_wall_s"])
        actual_nominal = nominal_seconds(
            row["start_fr3_joint_positions_rad"] + [row["start_table_deg"]],
            row["requested_fr3_joint_positions_rad"] + [row["requested_table_deg"]])
        self.predictor.update(actual_nominal, sim, wall)
        self.spent += wall
        self.record({"event": "completion", "observation_index": observation_index,
                     "predicted_nominal_sim_s": predicted_nominal, "actual_nominal_sim_s": actual_nominal,
                     "measured_sim_s": sim, "measured_wall_s": wall, "spent_s": self.spent,
                     "overrun_s": max(0.0, self.spent - self.cap)})
        self.pending = None
