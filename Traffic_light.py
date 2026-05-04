import turtle
import random
import math
from dataclasses import dataclass
from enum import Enum
from collections import deque

SCREEN_WIDTH = 1100
SCREEN_HEIGHT = 850
FPS = 25
FRAME_MS = int(1000 / FPS)
SIM_DT = 0.4

GREEN_TIME = 12
YELLOW_TIME = 4
ALL_RED_TIME = 3

ROAD_HALF_WIDTH = 52
LANE_OFFSET = 16
INTERSECTION_HALF = 72
STOP_BUFFER = 14
SPAWN_DISTANCE = 360
DESPAWN_DISTANCE = 470

CAR_LENGTH = 16
CAR_WIDTH = 10
SAFE_GAP = 12
CAR_SPEED = 12
TURN_SPEED = 10


RANDOM_SEED = 7

ARRIVAL_PROB = {
    "north_in": 0.03,
    "south_in": 0.03,
    "east_in": 0.03,
    "west_in": 0.03,
}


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
class Metrics:
    generated: int = 0
    passed: int = 0
    total_wait_time: float = 0.0
    max_wait_time: float = 0.0
    queue_samples: int = 0
    cumulative_queue_length: int = 0

    def average_wait(self):
        return self.total_wait_time / self.passed if self.passed else 0.0

    def average_queue(self):
        return self.cumulative_queue_length / self.queue_samples if self.queue_samples else 0.0


def distance(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def lerp(a, b, t):
    return a + (b - a) * t


def heading_to(a, b):
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    return math.degrees(math.atan2(dy, dx))


def build_lane_defs():
    return {
        LaneKey(Direction.NORTH, LaneRole.IN): {
            "spawn": (-LANE_OFFSET, SPAWN_DISTANCE),
            "stop": (-LANE_OFFSET, INTERSECTION_HALF + STOP_BUFFER),
            "heading": -90,
        },
        LaneKey(Direction.NORTH, LaneRole.OUT): {
            "centerline": (LANE_OFFSET, DESPAWN_DISTANCE),
        },
        LaneKey(Direction.SOUTH, LaneRole.IN): {
            "spawn": (LANE_OFFSET, -SPAWN_DISTANCE),
            "stop": (LANE_OFFSET, -(INTERSECTION_HALF + STOP_BUFFER)),
            "heading": 90,
        },
        LaneKey(Direction.SOUTH, LaneRole.OUT): {
            "centerline": (-LANE_OFFSET, -DESPAWN_DISTANCE),
        },
        LaneKey(Direction.EAST, LaneRole.IN): {
            "spawn": (SPAWN_DISTANCE, LANE_OFFSET),
            "stop": (INTERSECTION_HALF + STOP_BUFFER, LANE_OFFSET),
            "heading": 180,
        },
        LaneKey(Direction.EAST, LaneRole.OUT): {
            "centerline": (DESPAWN_DISTANCE, -LANE_OFFSET),
        },
        LaneKey(Direction.WEST, LaneRole.IN): {
            "spawn": (-SPAWN_DISTANCE, -LANE_OFFSET),
            "stop": (-(INTERSECTION_HALF + STOP_BUFFER), -LANE_OFFSET),
            "heading": 0,
        },
        LaneKey(Direction.WEST, LaneRole.OUT): {
            "centerline": (-DESPAWN_DISTANCE, LANE_OFFSET),
        },
    }


LANE_DEFS = build_lane_defs()
INBOUND_LANES = [lane for lane in LANE_DEFS if lane.role == LaneRole.IN]
MOVEMENTS = [Movement.LEFT, Movement.STRAIGHT, Movement.RIGHT]


def outbound_endpoint(direction):
    return LANE_DEFS[LaneKey(direction, LaneRole.OUT)]["centerline"]


def build_path(lane_key, movement):
    lane = LANE_DEFS[lane_key]
    sx, sy = lane["spawn"]
    stx, sty = lane["stop"]

    pts = [(sx, sy), (stx, sty)]

    LO = LANE_OFFSET
    direction = lane_key.direction

    if direction == Direction.NORTH:
        if movement == Movement.STRAIGHT:
            pts += [(-LO, 0), outbound_endpoint(Direction.SOUTH)]

        elif movement == Movement.RIGHT:
            # One 90-degree turn into the west outbound lane
            pts += [(-LO, LO), outbound_endpoint(Direction.WEST)]

        else:
            # One 90-degree turn into the east outbound lane
            pts += [(-LO, -LO), outbound_endpoint(Direction.EAST)]

    elif direction == Direction.SOUTH:
        if movement == Movement.STRAIGHT:
            pts += [(LO, 0), outbound_endpoint(Direction.NORTH)]

        elif movement == Movement.RIGHT:
            # One 90-degree turn into the east outbound lane
            pts += [(LO, -LO), outbound_endpoint(Direction.EAST)]

        else:
            # One 90-degree turn into the west outbound lane
            pts += [(LO, LO), outbound_endpoint(Direction.WEST)]

    elif direction == Direction.EAST:
        if movement == Movement.STRAIGHT:
            pts += [(0, LO), outbound_endpoint(Direction.WEST)]

        elif movement == Movement.RIGHT:
            # One 90-degree turn into the north outbound lane
            pts += [(LO, LO), outbound_endpoint(Direction.NORTH)]

        else:
            # One 90-degree turn into the south outbound lane
            pts += [(-LO, LO), outbound_endpoint(Direction.SOUTH)]

    elif direction == Direction.WEST:
        if movement == Movement.STRAIGHT:
            pts += [(0, -LO), outbound_endpoint(Direction.EAST)]

        elif movement == Movement.RIGHT:
            # One 90-degree turn into the south outbound lane
            pts += [(-LO, -LO), outbound_endpoint(Direction.SOUTH)]

        else:
            # One 90-degree turn into the north outbound lane
            pts += [(LO, -LO), outbound_endpoint(Direction.NORTH)]

    return pts


class SignalController:
    def __init__(self):
        self.active_phase = Phase.NS_ALL
        self.state = LampColor.GREEN
        self.phase_elapsed = 0.0
        self.metrics = Metrics()

    def reset(self):
        self.__init__()

    def lane_has_green(self, lane_key):
        if lane_key.role != LaneRole.IN:
            return False

        if self.active_phase == Phase.NS_ALL:
            return lane_key.direction in {Direction.NORTH, Direction.SOUTH}

        return lane_key.direction in {Direction.EAST, Direction.WEST}

    def phase_allows_lane(self, lane_key):
        return self.state == LampColor.GREEN and self.lane_has_green(lane_key)

    def lane_light(self, lane_key):
        if self.state == LampColor.RED:
            return LampColor.RED

        if self.state == LampColor.YELLOW:
            return LampColor.YELLOW if self.lane_has_green(lane_key) else LampColor.RED

        return LampColor.GREEN if self.lane_has_green(lane_key) else LampColor.RED

    def update(self, sim, dt_sim):
        self.phase_elapsed += dt_sim

        if self.state == LampColor.GREEN and self.phase_elapsed >= GREEN_TIME:
            self.state = LampColor.YELLOW
            self.phase_elapsed = 0.0

        elif self.state == LampColor.YELLOW and self.phase_elapsed >= YELLOW_TIME:
            self.state = LampColor.RED
            self.phase_elapsed = 0.0

        elif self.state == LampColor.RED:
            if self.phase_elapsed >= ALL_RED_TIME and sim.intersection_is_clear():
                self.active_phase = Phase.EW_ALL if self.active_phase == Phase.NS_ALL else Phase.NS_ALL
                self.state = LampColor.GREEN
                self.phase_elapsed = 0.0


class Vehicle:
    def __init__(self, lane_key, movement, vid):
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

    def at_or_past_stop_line(self):
        x, y = self.head_position()
        sx, sy = self.stop_position()
        d = self.lane_key.direction

        if d == Direction.NORTH:
            return y <= sy
        if d == Direction.SOUTH:
            return y >= sy
        if d == Direction.EAST:
            return x <= sx
        return x >= sx

    def past_stop_line(self):
        x, y = self.head_position()
        d = self.lane_key.direction

        if d == Direction.NORTH:
            return y < INTERSECTION_HALF
        if d == Direction.SOUTH:
            return y > -INTERSECTION_HALF
        if d == Direction.EAST:
            return x < INTERSECTION_HALF
        return x > -INTERSECTION_HALF

    def can_move(self, sim, leader):
        if leader is not None and not sim.safe_follow_distance(self, leader):
            return False

        if not self.at_or_past_stop_line():
            return True

        if self.crossed_stop_line:
            return True

        return sim.controller.phase_allows_lane(self.lane_key)

    def update(self, sim, dt_sim, leader=None):
        if self.completed:
            return

        if not self.can_move(sim, leader):
            self.wait_time += dt_sim
            return

        p0 = self.path[self.segment_index]
        p1 = self.path[self.segment_index + 1]
        seg_len = max(distance(p0, p1), 0.001)

        speed = TURN_SPEED if self.movement != Movement.STRAIGHT and self.segment_index >= 1 else CAR_SPEED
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

        if not self.crossed_stop_line and self.past_stop_line():
            self.crossed_stop_line = True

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
        self.screen.title("Smart Traffic Control System")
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
        self.collision_detected = False

        self.draw_static_scene()
        self.create_signal_icons()
        self.bind_keys()

    def draw_static_scene(self):
        d = self.drawer
        d.clear()
        d.color("gray30", "gray30")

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

        d.color("khaki1")
        d.pensize(2)
        self.draw_dashed_line((-SCREEN_WIDTH // 2, 0), (-INTERSECTION_HALF, 0))
        self.draw_dashed_line((INTERSECTION_HALF, 0), (SCREEN_WIDTH // 2, 0))
        self.draw_dashed_line((0, -SCREEN_HEIGHT // 2), (0, -INTERSECTION_HALF))
        self.draw_dashed_line((0, INTERSECTION_HALF), (0, SCREEN_HEIGHT // 2))

        d.color("white")
        d.pensize(4)

        d.goto(-28, INTERSECTION_HALF + 4)
        d.pendown()
        d.goto(28, INTERSECTION_HALF + 4)
        d.penup()

        d.goto(-28, -(INTERSECTION_HALF + 4))
        d.pendown()
        d.goto(28, -(INTERSECTION_HALF + 4))
        d.penup()

        d.goto(INTERSECTION_HALF + 4, -28)
        d.pendown()
        d.goto(INTERSECTION_HALF + 4, 28)
        d.penup()

        d.goto(-(INTERSECTION_HALF + 4), -28)
        d.pendown()
        d.goto(-(INTERSECTION_HALF + 4), 28)
        d.penup()

        d.color("black")
        d.goto(-510, 390)
        d.write("Smart Traffic Control System", font=("Arial", 18, "bold"))

    def draw_dashed_line(self, p0, p1, dash=16, gap=10):
        x0, y0 = p0
        x1, y1 = p1
        total = distance(p0, p1)
        t = 0.0

        while t < total:
            t2 = min(total, t + dash)
            a = t / max(total, 1)
            b = t2 / max(total, 1)

            self.drawer.goto(lerp(x0, x1, a), lerp(y0, y1, a))
            self.drawer.pendown()
            self.drawer.goto(lerp(x0, x1, b), lerp(y0, y1, b))
            self.drawer.penup()

            t += dash + gap

    def create_signal_icons(self):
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

    def bind_keys(self):
        self.screen.listen()
        self.screen.onkey(self.toggle_pause, "space")
        self.screen.onkey(self.reset, "r")
        self.screen.onkey(self.screen.bye, "Escape")

    def toggle_pause(self):
        self.running = not self.running

    def reset(self):
        for lane in self.vehicles_by_lane.values():
            while lane:
                lane.popleft().destroy()

        self.vehicle_id_counter = 0
        self.controller.reset()
        self.sim_clock = 0.0
        self.running = True
        self.collision_detected = False

    def queue_length(self, lane_key):
        return sum(1 for v in self.vehicles_by_lane[lane_key] if not v.crossed_stop_line)

    def total_waiting_vehicles(self):
        return sum(self.queue_length(lane) for lane in INBOUND_LANES)

    def intersection_is_clear(self):
        for lane_queue in self.vehicles_by_lane.values():
            for v in lane_queue:
                if v.completed or not v.crossed_stop_line:
                    continue

                x, y = v.head_position()

                if abs(x) < INTERSECTION_HALF and abs(y) < INTERSECTION_HALF:
                    return False

        return True

    def safe_follow_distance(self, follower, leader):
        return distance(follower.head_position(), leader.head_position()) >= CAR_LENGTH + SAFE_GAP

    def spawn_vehicles(self):
        for lane_key in INBOUND_LANES:
            if random.random() >= ARRIVAL_PROB[lane_key.short_name()]:
                continue

            lane_queue = self.vehicles_by_lane[lane_key]
            spawn_pos = LANE_DEFS[lane_key]["spawn"]

            if lane_queue:
                last = lane_queue[-1]
                if distance(last.head_position(), spawn_pos) < CAR_LENGTH + SAFE_GAP + 6:
                    continue

            self.vehicle_id_counter += 1
            movement = random.choice(MOVEMENTS)
            lane_queue.append(Vehicle(lane_key, movement, self.vehicle_id_counter))
            self.controller.metrics.generated += 1

    def update(self):
        if self.collision_detected:
            self.render_collision_banner()
            self.screen.update()
            self.screen.ontimer(self.frozen_tick, FRAME_MS)
            return

        if self.running:
            self.sim_clock += SIM_DT
            self.spawn_vehicles()
            self.controller.update(self, SIM_DT)
            self.update_vehicles(SIM_DT)
            self.sample_metrics()

            if self.detect_collision():
                self.collision_detected = True
                self.running = False

        self.render_signals()
        self.render_ui()
        self.screen.update()
        self.screen.ontimer(self.update, FRAME_MS)

    def frozen_tick(self):
        self.render_signals()
        self.render_ui()
        self.render_collision_banner()
        self.screen.update()
        self.screen.ontimer(self.frozen_tick, FRAME_MS)

    def update_vehicles(self, dt_sim):
        for lane_queue in self.vehicles_by_lane.values():
            leader = None

            for vehicle in list(lane_queue):
                vehicle.update(self, dt_sim, leader)
                leader = vehicle

            while lane_queue and lane_queue[0].completed:
                vehicle = lane_queue.popleft()
                self.controller.metrics.passed += 1
                self.controller.metrics.total_wait_time += vehicle.wait_time
                self.controller.metrics.max_wait_time = max(
                    self.controller.metrics.max_wait_time,
                    vehicle.wait_time,
                )
                vehicle.destroy()

    def sample_metrics(self):
        self.controller.metrics.queue_samples += 1
        self.controller.metrics.cumulative_queue_length += self.total_waiting_vehicles()

    def render_signals(self):
        for lane, signal in self.signal_turtles.items():
            signal.color(self.controller.lane_light(lane).value)

    def render_ui(self):
        m = self.controller.metrics
        self.ui.clear()

        state = self.controller.state.name
        if self.controller.state == LampColor.RED and not self.intersection_is_clear():
            state = "RED clearing"

        self.ui.goto(-520, 355)
        self.ui.write(
            f"Phase: {self.controller.active_phase.name} | State: {state} | Time: {self.sim_clock:.1f}s",
            font=("Arial", 12, "bold"),
        )

        self.ui.goto(-520, 325)
        self.ui.write(
            f"Generated: {m.generated} | Passed: {m.passed} | "
            f"Avg Wait: {m.average_wait():.2f}s | Max Wait: {m.max_wait_time:.2f}s | "
            f"Avg Queue: {m.average_queue():.2f}",
            font=("Arial", 11, "normal"),
        )

        self.ui.goto(-520, 290)
        self.ui.write("Inbound Queues:", font=("Arial", 11, "bold"))

        y = 265
        for lane in INBOUND_LANES:
            self.ui.goto(-520, y)
            self.ui.write(
                f"{lane.short_name():<10}: {self.queue_length(lane)}",
                font=("Courier", 10, "normal"),
            )
            y -= 20

        self.ui.goto(-520, -355)
        self.ui.write(
            "Controls: SPACE pause/resume | R reset | ESC quit",
            font=("Arial", 10, "normal"),
        )

    def render_collision_banner(self):
        self.ui.goto(-200, 0)
        self.ui.color("red")
        self.ui.write(
            "⚠ COLLISION DETECTED — Simulation stopped\nPress R to reset or ESC to quit",
            font=("Arial", 18, "bold"),
            align="center",
        )
        self.ui.color("black")

    def detect_collision(self):
        vehicles = []

        for lane_queue in self.vehicles_by_lane.values():
            vehicles.extend(
                v for v in lane_queue if not v.completed and v.crossed_stop_line
            )

        collision_distance = CAR_LENGTH * 0.85

        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                if distance(vehicles[i].head_position(), vehicles[j].head_position()) < collision_distance:
                    return True

        return False


def main():
    sim = IntersectionSimulation()
    sim.update()
    turtle.done()


if __name__ == "__main__":
    main()