import turtle
import random
import math
from dataclasses import dataclass, field
from enum import Enum
from collections import deque, defaultdict

# ============================================================
# Smart Traffic Control System - 2-way road layout
# ------------------------------------------------------------
# Each direction has:
#   - 1 inbound lane (toward intersection)
#   - 1 outbound lane (away from intersection)
# Cars spawn only on inbound lanes and leave through outbound lanes.
#
# Signal phases:
#   1. North-South inbound lanes green
#   2. East-West inbound lanes green
# Each phase: green -> yellow -> all-red -> next
# ============================================================

SCREEN_WIDTH = 1100
SCREEN_HEIGHT = 850
FPS = 25
FRAME_MS = int(1000 / FPS)
SIM_DT = 0.4

ROAD_HALF_WIDTH = 52
LANE_OFFSET = 16
INTERSECTION_HALF = 72
STOP_BUFFER = 14
SPAWN_DISTANCE = 360
DESPAWN_DISTANCE = 470
CAR_LENGTH = 16
CAR_WIDTH = 10
SAFE_GAP = 12
CAR_SPEED = 3.0
TURN_SPEED = 2.2

ARRIVAL_PROB = {
    "north_in": 0.03,
    "south_in": 0.03,
    "east_in": 0.03,
    "west_in": 0.03,
}

GREEN_MIN = 5
GREEN_MAX = 5
YELLOW_TIME = 3
ALL_RED_TIME = 5
RANDOM_SEED = 7


class Movement(Enum):
    LEFT = "left"
    STRAIGHT = "straight"
    RIGHT = "right"


class Direction(Enum):
    NORTH = "north"
    SOUTH = "south"
    EAST = "east"
    WEST = "west"


class LaneRole(Enum):
    IN = "in"
    OUT = "out"


class ControllerMode(Enum):
    FIXED = "fixed"
    ADAPTIVE = "adaptive"


class Phase(Enum):
    NS_ALL = 1
    EW_ALL = 2


class LampColor(Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"


@dataclass(frozen=True)
class LaneKey:
    direction: Direction
    role: LaneRole

    def short_name(self):
        return f"{self.direction.value}_{self.role.value}"


@dataclass
class PhaseTiming:
    green_min: float
    green_max: float
    yellow: float = YELLOW_TIME
    all_red: float = ALL_RED_TIME


@dataclass
class Metrics:
    generated: int = 0
    passed: int = 0
    total_wait_time: float = 0.0
    max_wait_time: float = 0.0
    wasted_green_time: float = 0.0
    queue_samples: int = 0
    cumulative_queue_length: int = 0
    throughput_by_phase: dict = field(default_factory=lambda: defaultdict(int))

    def average_wait(self):
        return self.total_wait_time / self.passed if self.passed else 0.0

    def average_queue(self):
        return self.cumulative_queue_length / self.queue_samples if self.queue_samples else 0.0


def distance(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def lerp(a, b, t):
    return a + (b - a) * t


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def heading_to(a, b):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.degrees(math.atan2(dy, dx))


def build_lane_defs():
    lanes = {}

    lanes[LaneKey(Direction.NORTH, LaneRole.IN)] = {
        "spawn": (-LANE_OFFSET, SPAWN_DISTANCE),
        "stop": (-LANE_OFFSET, INTERSECTION_HALF + STOP_BUFFER),
        "heading": -90,
        "movements": [Movement.LEFT, Movement.STRAIGHT, Movement.RIGHT],
    }
    lanes[LaneKey(Direction.NORTH, LaneRole.OUT)] = {
        "centerline": (LANE_OFFSET, DESPAWN_DISTANCE),
    }

    lanes[LaneKey(Direction.SOUTH, LaneRole.IN)] = {
        "spawn": (LANE_OFFSET, -SPAWN_DISTANCE),
        "stop": (LANE_OFFSET, -(INTERSECTION_HALF + STOP_BUFFER)),
        "heading": 90,
        "movements": [Movement.LEFT, Movement.STRAIGHT, Movement.RIGHT],
    }
    lanes[LaneKey(Direction.SOUTH, LaneRole.OUT)] = {
        "centerline": (-LANE_OFFSET, -DESPAWN_DISTANCE),
    }

    lanes[LaneKey(Direction.EAST, LaneRole.IN)] = {
        "spawn": (SPAWN_DISTANCE, LANE_OFFSET),
        "stop": (INTERSECTION_HALF + STOP_BUFFER, LANE_OFFSET),
        "heading": 180,
        "movements": [Movement.LEFT, Movement.STRAIGHT, Movement.RIGHT],
    }
    lanes[LaneKey(Direction.EAST, LaneRole.OUT)] = {
        "centerline": (DESPAWN_DISTANCE, -LANE_OFFSET),
    }

    lanes[LaneKey(Direction.WEST, LaneRole.IN)] = {
        "spawn": (-SPAWN_DISTANCE, -LANE_OFFSET),
        "stop": (-(INTERSECTION_HALF + STOP_BUFFER), -LANE_OFFSET),
        "heading": 0,
        "movements": [Movement.LEFT, Movement.STRAIGHT, Movement.RIGHT],
    }
    lanes[LaneKey(Direction.WEST, LaneRole.OUT)] = {
        "centerline": (-DESPAWN_DISTANCE, LANE_OFFSET),
    }

    return lanes


LANE_DEFS = build_lane_defs()
INBOUND_LANES = [k for k in LANE_DEFS if k.role == LaneRole.IN]


def outbound_endpoint(direction: Direction):
    if direction == Direction.NORTH:
        return LANE_DEFS[LaneKey(Direction.NORTH, LaneRole.OUT)]["centerline"]
    if direction == Direction.SOUTH:
        return LANE_DEFS[LaneKey(Direction.SOUTH, LaneRole.OUT)]["centerline"]
    if direction == Direction.EAST:
        return LANE_DEFS[LaneKey(Direction.EAST, LaneRole.OUT)]["centerline"]
    return LANE_DEFS[LaneKey(Direction.WEST, LaneRole.OUT)]["centerline"]


def build_path(lane_key: LaneKey, movement: Movement):
    """
    Waypoint rules — every turn uses exactly TWO interior points:
      1. Corner-entry  : shares ONE axis with the stop position
                         (car travels straight along its own lane to the corner)
      2. Corner-exit   : shares ONE axis with the outbound lane centre
                         (car is now aligned with the outbound lane and drives out)
    This guarantees a clean 90-degree turn with no diagonal lean in either direction.

    Lane centre-lines (relative to road centre, LANE_OFFSET = 16):
        NORTH inbound  x = -LO   NORTH outbound  x = +LO
        SOUTH inbound  x = +LO   SOUTH outbound  x = -LO
        EAST  inbound  y = +LO   EAST  outbound  y = -LO
        WEST  inbound  y = -LO   WEST  outbound  y = +LO
    """
    lane = LANE_DEFS[lane_key]
    sx, sy = lane["spawn"]
    stx, sty = lane["stop"]
    pts = [(sx, sy), (stx, sty)]

    LO = LANE_OFFSET   # 16
    IH = INTERSECTION_HALF  # 72

    if lane_key.direction == Direction.NORTH:
        # Inbound: x=-LO, heading south (y decreasing). Stop at (-LO, +(IH+buf)).
        if movement == Movement.STRAIGHT:
            # through-centre then South outbound (x=-LO, heading south)
            pts += [(-LO, 0), outbound_endpoint(Direction.SOUTH)]

        elif movement == Movement.RIGHT:
            # Right = turn west → West outbound (y=+LO, heading west / x negative)
            # Corner-entry : (-LO, +IH)  — still on own x=-LO, at intersection edge
            # Corner-exit  : (-IH, +LO)  — now on West outbound y=+LO
            pts += [(-LO, IH), (-IH, LO), outbound_endpoint(Direction.WEST)]

        else:
            # Left = turn east → East outbound (y=-LO, heading east / x positive)
            # Corner-entry : (-LO, -IH)  — own lane x=-LO, past centre going south
            # Corner-exit  : (+IH, -LO)  — on East outbound y=-LO
            pts += [(-LO, -IH), (IH, -LO), outbound_endpoint(Direction.EAST)]

    elif lane_key.direction == Direction.SOUTH:
        # Inbound: x=+LO, heading north (y increasing). Stop at (+LO, -(IH+buf)).
        if movement == Movement.STRAIGHT:
            pts += [(LO, 0), outbound_endpoint(Direction.NORTH)]

        elif movement == Movement.RIGHT:
            # Right = turn east → East outbound (y=-LO, heading east)
            # Corner-entry : (+LO, -IH)
            # Corner-exit  : (+IH, -LO)
            pts += [(LO, -IH), (IH, -LO), outbound_endpoint(Direction.EAST)]

        else:
            # Left = turn west → West outbound (y=+LO, heading west)
            # Corner-entry : (+LO, +IH)
            # Corner-exit  : (-IH, +LO)
            pts += [(LO, IH), (-IH, LO), outbound_endpoint(Direction.WEST)]

    elif lane_key.direction == Direction.EAST:
        # Inbound: y=+LO, heading west (x decreasing). Stop at (+(IH+buf), +LO).
        if movement == Movement.STRAIGHT:
            pts += [(0, LO), outbound_endpoint(Direction.WEST)]

        elif movement == Movement.RIGHT:
            # Right = turn north (screen-up, +y) → North outbound (x=+LO, heading north)
            # Corner-entry : (+IH, +LO)  — still on own y=+LO, at intersection edge
            # Corner-exit  : (+LO, +IH)  — now on North outbound x=+LO
            pts += [(IH, LO), (LO, IH), outbound_endpoint(Direction.NORTH)]

        else:
            # Left = turn south (screen-down, -y) → South outbound (x=-LO, heading south)
            # Corner-entry : (-IH, +LO)  — own lane y=+LO, past centre heading west
            # Corner-exit  : (-LO, -IH)  — on South outbound x=-LO
            pts += [(-IH, LO), (-LO, -IH), outbound_endpoint(Direction.SOUTH)]

    elif lane_key.direction == Direction.WEST:
        # Inbound: y=-LO, heading east (x increasing). Stop at (-(IH+buf), -LO).
        if movement == Movement.STRAIGHT:
            pts += [(0, -LO), outbound_endpoint(Direction.EAST)]

        elif movement == Movement.RIGHT:
            # Right = turn south (screen-down, -y) → South outbound (x=-LO, heading south)
            # Corner-entry : (-IH, -LO)  — still on own y=-LO, at intersection edge
            # Corner-exit  : (-LO, -IH)  — now on South outbound x=-LO
            pts += [(-IH, -LO), (-LO, -IH), outbound_endpoint(Direction.SOUTH)]

        else:
            # Left = turn north (screen-up, +y) → North outbound (x=+LO, heading north)
            # Corner-entry : (+IH, -LO)  — own lane y=-LO, past centre heading east
            # Corner-exit  : (+LO, +IH)  — on North outbound x=+LO
            pts += [(IH, -LO), (LO, IH), outbound_endpoint(Direction.NORTH)]

    return pts


class SignalController:
    def __init__(self):
        self.mode = ControllerMode.ADAPTIVE
        self.active_phase = Phase.NS_ALL
        self.state = LampColor.GREEN
        self.phase_elapsed = 0.0
        self.metrics = Metrics()
        self.phase_cycle = [Phase.NS_ALL, Phase.EW_ALL]
        self.timing = {
            Phase.NS_ALL: PhaseTiming(GREEN_MIN, GREEN_MAX),
            Phase.EW_ALL: PhaseTiming(GREEN_MIN, GREEN_MAX),
        }
        self.fixed_targets = {Phase.NS_ALL: 5, Phase.EW_ALL: 5}
        self.current_green_target = self.fixed_targets[self.active_phase]

    def reset(self):
        self.__init__()

    def set_mode(self, mode: ControllerMode, sim=None):
        self.mode = mode
        self.phase_elapsed = 0.0
        self.state = LampColor.GREEN
        self.current_green_target = self._compute_green_target(sim)

    def phase_allows_lane(self, lane_key: LaneKey):
        if self.state != LampColor.GREEN or lane_key.role != LaneRole.IN:
            return False
        if self.active_phase == Phase.NS_ALL:
            return lane_key.direction in {Direction.NORTH, Direction.SOUTH}
        return lane_key.direction in {Direction.EAST, Direction.WEST}

    def phase_allows_lane_green_in_phase(self, lane_key: LaneKey, phase: Phase):
        if lane_key.role != LaneRole.IN:
            return False
        if phase == Phase.NS_ALL:
            return lane_key.direction in {Direction.NORTH, Direction.SOUTH}
        return lane_key.direction in {Direction.EAST, Direction.WEST}

    def lane_light(self, lane_key: LaneKey):
        active = self.phase_allows_lane_green_in_phase(lane_key, self.active_phase)
        if self.state == LampColor.RED:
            return LampColor.RED
        if self.state == LampColor.YELLOW:
            return LampColor.YELLOW if active else LampColor.RED
        return LampColor.GREEN if active else LampColor.RED

    def update(self, sim, dt_sim):
        self.phase_elapsed += dt_sim
        timing = self.timing[self.active_phase]
        if self.state == LampColor.GREEN:
            if self.mode == ControllerMode.ADAPTIVE:
                self._adaptive_green_adjustment(sim)
            if self.phase_elapsed >= self.current_green_target:
                self.state = LampColor.YELLOW
                self.phase_elapsed = 0.0
        elif self.state == LampColor.YELLOW:
            if self.phase_elapsed >= timing.yellow:
                self.state = LampColor.RED
                self.phase_elapsed = 0.0
        else:
            # Wait the minimum all-red time AND until the intersection is
            # completely clear of vehicles before letting the next phase go.
            if self.phase_elapsed >= timing.all_red and sim.intersection_is_clear():
                self._move_to_next_phase()
                self.state = LampColor.GREEN
                self.phase_elapsed = 0.0
                self.current_green_target = self._compute_green_target(sim)

    def _move_to_next_phase(self):
        idx = self.phase_cycle.index(self.active_phase)
        self.active_phase = self.phase_cycle[(idx + 1) % len(self.phase_cycle)]

    def _compute_green_target(self, sim):
        if self.mode == ControllerMode.FIXED or sim is None:
            return self.fixed_targets[self.active_phase]
        q = sim.sensor_queue_for_phase(self.active_phase)
        timing = self.timing[self.active_phase]
        return clamp(timing.green_min + 1.8 * q, timing.green_min, timing.green_max)

    def _adaptive_green_adjustment(self, sim):
        # Green min and max are both 5 s (fixed duration).
        # Nothing to adaptively adjust; method kept for future tuning.
        pass


class Vehicle:
    def __init__(self, lane_key: LaneKey, movement: Movement, vid: int):
        self.id = vid
        self.lane_key = lane_key
        self.movement = movement
        self.path = build_path(lane_key, movement)
        self.segment_index = 0
        self.progress = 0.0
        self.crossed_stop_line = False
        self.completed = False
        self.wait_time = 0.0

        self.body = turtle.Turtle(visible=False)
        self.body.penup()
        self.body.shape("square")
        self.body.shapesize(stretch_wid=CAR_WIDTH / 20, stretch_len=CAR_LENGTH / 20)
        self.body.color(random.choice(["royalblue", "darkorange", "forestgreen", "purple", "tomato"]))
        self.body.speed(0)
        self.body.goto(*self.path[0])
        self.body.setheading(LANE_DEFS[lane_key]["heading"])
        self.body.showturtle()

    def head_position(self):
        return self.body.xcor(), self.body.ycor()

    def stop_position(self):
        return LANE_DEFS[self.lane_key]["stop"]

    def _at_or_past_stop_line(self):
        """True when the car has reached (or passed) the stop line position."""
        x, y = self.head_position()
        sx, sy = self.stop_position()
        d = self.lane_key.direction
        # Northbound cars travel in -y direction; stop when y <= stop_y
        if d == Direction.NORTH:
            return y <= sy
        # Southbound cars travel in +y direction; stop when y >= stop_y
        if d == Direction.SOUTH:
            return y >= sy
        # Eastbound cars travel in -x direction; stop when x <= stop_x
        if d == Direction.EAST:
            return x <= sx
        # Westbound cars travel in +x direction; stop when x >= stop_x
        return x >= sx

    def update(self, sim, dt_sim, leader=None):
        if self.completed:
            return

        if not self._can_move(sim, leader):
            self.wait_time += dt_sim
            return

        p0 = self.path[self.segment_index]
        p1 = self.path[self.segment_index + 1]
        seg_len = max(distance(p0, p1), 0.001)
        speed = (
            TURN_SPEED
            if self.segment_index >= 1 and self.movement != Movement.STRAIGHT
            else CAR_SPEED
        )
        self.progress += (speed * dt_sim) / seg_len

        while self.progress >= 1.0:
            self.progress -= 1.0
            self.segment_index += 1
            if self.segment_index >= len(self.path) - 1:
                self.completed = True
                return
            p0 = self.path[self.segment_index]
            p1 = self.path[self.segment_index + 1]
            seg_len = max(distance(p0, p1), 0.001)

        x = lerp(p0[0], p1[0], self.progress)
        y = lerp(p0[1], p1[1], self.progress)
        self.body.goto(x, y)
        self.body.setheading(heading_to((x, y), p1))

        # Mark as having crossed only AFTER we have actually moved past the
        # stop line — i.e. the car was granted permission and drove through.
        if not self.crossed_stop_line and self._past_stop_line():
            self.crossed_stop_line = True

    def _past_stop_line(self):
        """True when the car's current position is inside / beyond the intersection box."""
        x, y = self.head_position()
        d = self.lane_key.direction
        if d == Direction.NORTH:
            return y < INTERSECTION_HALF
        if d == Direction.SOUTH:
            return y > -INTERSECTION_HALF
        if d == Direction.EAST:
            return x < INTERSECTION_HALF
        return x > -INTERSECTION_HALF

    def _can_move(self, sim, leader):
        at_line = self._at_or_past_stop_line()

        # ── Leader-gap check always applies ──────────────────────────────────
        if leader is not None and not sim.safe_follow_distance(self, leader):
            return False

        # ── Not yet at the stop line → drive freely toward it ────────────────
        if not at_line:
            return True

        # ── Already inside / past the intersection → never stop mid-crossing ─
        if self.crossed_stop_line:
            return True

        # ── Sitting at the stop line → obey the signal ───────────────────────
        return sim.controller.phase_allows_lane(self.lane_key)

    def destroy(self):
        self.body.hideturtle()
        self.body.clear()


class IntersectionSimulation:
    def __init__(self):
        if RANDOM_SEED is not None:
            random.seed(RANDOM_SEED)
        self.screen = turtle.Screen()
        self.screen.setup(SCREEN_WIDTH, SCREEN_HEIGHT)
        self.screen.bgcolor("white")
        self.screen.title("Smart Traffic Control System - Two-way Roads")
        self.screen.tracer(0, 0)

        self.drawer = turtle.Turtle(visible=False)
        self.drawer.penup()
        self.drawer.speed(0)
        self.ui = turtle.Turtle(visible=False)
        self.ui.penup()
        self.ui.color("black")

        self.signal_turtles = {}
        self.vehicles_by_lane = {lane: deque() for lane in INBOUND_LANES}
        self.vehicle_id_counter = 0
        self.controller = SignalController()
        self.running = True
        self.sim_clock = 0.0
        self.collision_detected = False          # FIX 3
        self.collision_pair = None               # FIX 3

        self._draw_static_scene()
        self._create_signal_icons()
        self._bind_keys()

    def _draw_static_scene(self):
        d = self.drawer
        d.clear()
        d.color("gray30", "gray30")

        # Horizontal road block
        d.goto(-SCREEN_WIDTH // 2, ROAD_HALF_WIDTH)
        d.setheading(0)
        d.pendown()
        d.begin_fill()
        for _ in range(2):
            d.forward(SCREEN_WIDTH)
            d.right(90)
            d.forward(ROAD_HALF_WIDTH * 2)
            d.right(90)
        d.end_fill()
        d.penup()

        # Vertical road block
        d.goto(ROAD_HALF_WIDTH, SCREEN_HEIGHT // 2)
        d.setheading(270)
        d.pendown()
        d.begin_fill()
        for _ in range(2):
            d.forward(SCREEN_HEIGHT)
            d.right(90)
            d.forward(ROAD_HALF_WIDTH * 2)
            d.right(90)
        d.end_fill()
        d.penup()

        # Centre divider dashes
        d.color("khaki1")
        d.pensize(2)
        self._draw_dashed_line((-SCREEN_WIDTH // 2, 0), (-INTERSECTION_HALF, 0))
        self._draw_dashed_line((INTERSECTION_HALF, 0), (SCREEN_WIDTH // 2, 0))
        self._draw_dashed_line((0, -SCREEN_HEIGHT // 2), (0, -INTERSECTION_HALF))
        self._draw_dashed_line((0, INTERSECTION_HALF), (0, SCREEN_HEIGHT // 2))

        # Stop lines
        d.color("white")
        d.pensize(4)
        d.goto(-28, INTERSECTION_HALF + 4)
        d.pendown(); d.goto(28, INTERSECTION_HALF + 4); d.penup()
        d.goto(-28, -(INTERSECTION_HALF + 4))
        d.pendown(); d.goto(28, -(INTERSECTION_HALF + 4)); d.penup()
        d.goto(INTERSECTION_HALF + 4, -28)
        d.pendown(); d.goto(INTERSECTION_HALF + 4, 28); d.penup()
        d.goto(-(INTERSECTION_HALF + 4), -28)
        d.pendown(); d.goto(-(INTERSECTION_HALF + 4), 28); d.penup()

        d.color("black")
        d.goto(-510, 390)
        d.write("Smart Traffic Control System (two-way roads)", font=("Arial", 18, "bold"))

    def _draw_dashed_line(self, p0, p1, dash=16, gap=10):
        x0, y0 = p0
        x1, y1 = p1
        total = distance(p0, p1)
        t = 0.0
        while t < total:
            t2 = min(total, t + dash)
            a = t / max(total, 1)
            b = t2 / max(total, 1)
            ax, ay = lerp(x0, x1, a), lerp(y0, y1, a)
            bx, by = lerp(x0, x1, b), lerp(y0, y1, b)
            self.drawer.goto(ax, ay)
            self.drawer.pendown()
            self.drawer.goto(bx, by)
            self.drawer.penup()
            t += dash + gap

    def _create_signal_icons(self):
        positions = {
            LaneKey(Direction.NORTH, LaneRole.IN): (-LANE_OFFSET - 10, 112),
            LaneKey(Direction.SOUTH, LaneRole.IN): (LANE_OFFSET + 10, -112),
            LaneKey(Direction.EAST, LaneRole.IN): (112, LANE_OFFSET + 10),
            LaneKey(Direction.WEST, LaneRole.IN): (-112, -LANE_OFFSET - 10),
        }
        for lane, pos in positions.items():
            t = turtle.Turtle(visible=False)
            t.penup()
            t.shape("circle")
            t.shapesize(1.0, 1.0)
            t.goto(*pos)
            t.showturtle()
            self.signal_turtles[lane] = t

    def _bind_keys(self):
        self.screen.listen()
        self.screen.onkey(self.toggle_pause, "space")
        self.screen.onkey(lambda: self.set_mode(ControllerMode.ADAPTIVE), "a")
        self.screen.onkey(lambda: self.set_mode(ControllerMode.FIXED), "f")
        self.screen.onkey(self.reset, "r")
        self.screen.onkey(self.screen.bye, "Escape")

    def toggle_pause(self):
        self.running = not self.running

    def set_mode(self, mode):
        self.controller.set_mode(mode, self)

    def reset(self):
        for lane in self.vehicles_by_lane.values():
            while lane:
                lane.popleft().destroy()
        self.vehicle_id_counter = 0
        self.controller.reset()
        self.sim_clock = 0.0
        self.running = True
        self.collision_detected = False
        self.collision_pair = None

    def queue_length(self, lane_key):
        return sum(1 for v in self.vehicles_by_lane[lane_key] if not v.crossed_stop_line)

    def total_waiting_vehicles(self):
        return sum(self.queue_length(lk) for lk in INBOUND_LANES)

    def sensor_queue_for_phase(self, phase):
        if phase == Phase.NS_ALL:
            keys = [LaneKey(Direction.NORTH, LaneRole.IN), LaneKey(Direction.SOUTH, LaneRole.IN)]
        else:
            keys = [LaneKey(Direction.EAST, LaneRole.IN), LaneKey(Direction.WEST, LaneRole.IN)]
        return sum(self.queue_length(k) for k in keys)

    def competing_queue_pressure(self, phase):
        other = Phase.EW_ALL if phase == Phase.NS_ALL else Phase.NS_ALL
        return self.sensor_queue_for_phase(other)

    def intersection_is_clear(self):
        """Return True when no vehicle with crossed_stop_line is still inside
        the intersection box (|x| < INTERSECTION_HALF and |y| < INTERSECTION_HALF)."""
        for lane_queue in self.vehicles_by_lane.values():
            for v in lane_queue:
                if v.completed or not v.crossed_stop_line:
                    continue
                x, y = v.head_position()
                if abs(x) < INTERSECTION_HALF and abs(y) < INTERSECTION_HALF:
                    return False
        return True

    def safe_follow_distance(self, follower, leader):
        return distance(follower.head_position(), leader.head_position()) >= (CAR_LENGTH + SAFE_GAP)

    def spawn_vehicles(self):
        for lane_key in INBOUND_LANES:
            if random.random() >= ARRIVAL_PROB[lane_key.short_name()]:
                continue
            lane_queue = self.vehicles_by_lane[lane_key]
            if lane_queue:
                last = lane_queue[-1]
                if distance(last.head_position(), LANE_DEFS[lane_key]["spawn"]) < (CAR_LENGTH + SAFE_GAP + 6):
                    continue
            movement = random.choice(LANE_DEFS[lane_key]["movements"])
            self.vehicle_id_counter += 1
            lane_queue.append(Vehicle(lane_key, movement, self.vehicle_id_counter))
            self.controller.metrics.generated += 1

    def update(self):
        # -------------------------------------------------------------------
        # FIX 3: If a collision was already detected, freeze the simulation
        # and keep rendering the crash banner — do not schedule another tick.
        # -------------------------------------------------------------------
        if self.collision_detected:
            self._render_collision_banner()
            self.screen.update()
            # Remain frozen; user can press R to reset or ESC to quit
            self.screen.ontimer(self._frozen_tick, FRAME_MS)
            return

        if self.running:
            self.sim_clock += SIM_DT
            self.spawn_vehicles()
            self.controller.update(self, SIM_DT)
            self._update_vehicles(SIM_DT)
            self._sample_metrics()

            # Check for collisions every frame while running
            result = self.detect_collision()
            if result is not None:
                self.collision_detected = True
                self.collision_pair = result
                self.running = False

        self._render_signals()
        self._render_ui()
        self.screen.update()
        self.screen.ontimer(self.update, FRAME_MS)

    def _frozen_tick(self):
        """Keep the window alive after a collision without advancing the sim."""
        self._render_signals()
        self._render_ui()
        self._render_collision_banner()
        self.screen.update()
        self.screen.ontimer(self._frozen_tick, FRAME_MS)

    def _update_vehicles(self, dt_sim):
        for lane_key, lane_queue in self.vehicles_by_lane.items():
            leader = None
            for v in list(lane_queue):
                v.update(self, dt_sim, leader)
                leader = v
            while lane_queue and lane_queue[0].completed:
                v = lane_queue.popleft()
                self.controller.metrics.passed += 1
                self.controller.metrics.total_wait_time += v.wait_time
                self.controller.metrics.max_wait_time = max(
                    self.controller.metrics.max_wait_time, v.wait_time
                )
                self.controller.metrics.throughput_by_phase[self.controller.active_phase.name] += 1
                v.destroy()

    def _sample_metrics(self):
        q = self.total_waiting_vehicles()
        self.controller.metrics.queue_samples += 1
        self.controller.metrics.cumulative_queue_length += q

    def _render_signals(self):
        for lane, t in self.signal_turtles.items():
            t.color(self.controller.lane_light(lane).value)

    def _render_ui(self):
        m = self.controller.metrics
        self.ui.clear()
        state_label = self.controller.state.name
        if self.controller.state == LampColor.RED and not self.intersection_is_clear():
            state_label = "RED (clearing)"
        self.ui.goto(-520, 355)
        self.ui.write(
            f"Mode: {self.controller.mode.value.upper()} | Phase: {self.controller.active_phase.name} | "
            f"State: {state_label} | Sim Time: {self.sim_clock:6.1f}s",
            font=("Arial", 12, "bold"),
        )
        self.ui.goto(-520, 325)
        self.ui.write(
            f"Generated: {m.generated} | Passed: {m.passed} | "
            f"Avg Wait: {m.average_wait():.2f}s | Max Wait: {m.max_wait_time:.2f}s | "
            f"Avg Queue: {m.average_queue():.2f}",
            font=("Arial", 11, "normal"),
        )
        self.ui.goto(-520, 295)
        self.ui.write(f"Wasted Green Time: {m.wasted_green_time:.2f}s", font=("Arial", 11, "normal"))
        self.ui.goto(-520, 260)
        self.ui.write("Inbound Queues:", font=("Arial", 11, "bold"))
        y = 235
        for lane in INBOUND_LANES:
            self.ui.goto(-520, y)
            self.ui.write(
                f"{lane.short_name():<12}: {self.queue_length(lane)}",
                font=("Courier", 10, "normal"),
            )
            y -= 20
        self.ui.goto(-520, -355)
        self.ui.write(
            "Controls: SPACE pause/resume | A adaptive | F fixed | R reset | ESC quit",
            font=("Arial", 10, "normal"),
        )

    def _render_collision_banner(self):
        """Overlay a red COLLISION DETECTED message on screen."""
        self.ui.goto(-200, 0)
        self.ui.color("red")
        self.ui.write(
            "⚠  COLLISION DETECTED — Simulation stopped\n     Press R to reset or ESC to quit",
            font=("Arial", 18, "bold"),
            align="center",
        )
        self.ui.color("black")

    def detect_collision(self):
        """
        Return the first colliding pair of vehicles, or None if no collision.
        Only checks vehicles that have crossed the stop line (i.e. are in or
        past the intersection) to avoid false positives from queued cars.
        """
        all_vehicles = []
        for lane_queue in self.vehicles_by_lane.values():
            all_vehicles.extend(
                v for v in lane_queue if not v.completed and v.crossed_stop_line
            )

        collision_distance = CAR_LENGTH * 0.85

        for i in range(len(all_vehicles)):
            for j in range(i + 1, len(all_vehicles)):
                v1 = all_vehicles[i]
                v2 = all_vehicles[j]
                if distance(v1.head_position(), v2.head_position()) < collision_distance:
                    return v1, v2

        return None


def main():
    sim = IntersectionSimulation()
    sim.update()
    turtle.done()


if __name__ == "__main__":
    main()