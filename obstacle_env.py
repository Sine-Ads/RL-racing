"""
ObstacleCarRacing: CarRacing-v3 with static obstacles scattered along the track.

Design choice: obstacles are NOT real Box2D fixtures. Wiring in real physics bodies
means subclassing FrictionDetector and re-wiring world.contactListener, which risks
destabilizing the physics step for a marginal gain here. Instead obstacles are plain
(x, y) world coordinates that are:
  1. drawn onto the render surface every frame (so the CNN policy actually SEES them
     in the 96x96 pixel observation, using the exact same zoom/translation/angle
     transform the road tiles use), and
  2. checked against car position every step via simple distance (a proxy "sensor"
     rather than a physical collision).
This keeps the whole obstacle mechanic in Python/observation space, isolated from
the Box2D track/road code, which is the safer thing to touch on a tight timeline.
"""

import math
import numpy as np
from gymnasium.envs.box2d.car_racing import CarRacing


class ObstacleCarRacing(CarRacing):
    def __init__(
        self,
        *args,
        num_obstacles: int = 6,
        obstacle_radius: float = 3.0,
        collision_penalty: float = -5.0,
        stagnation_limit: int = 150,     # steps allowed with no new tile progress before cutting the episode
        stagnation_penalty: float = -20.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_obstacles = num_obstacles
        self.obstacle_radius = obstacle_radius
        self.collision_penalty = collision_penalty
        self.stagnation_limit = stagnation_limit
        self.stagnation_penalty = stagnation_penalty
        self.obstacles = []          # list of (x, y) world coords, refreshed every reset
        self._hit_this_episode = set()  # obstacle indices already penalized this episode
        self._last_tile_count = 0
        self._steps_since_progress = 0

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self._place_obstacles()
        self._hit_this_episode = set()
        self._last_tile_count = self.tile_visited_count
        self._steps_since_progress = 0
        # re-render now that obstacles exist so the very first observation includes them
        obs = self._render("state_pixels")
        return obs, info

    def _place_obstacles(self):
        """Scatter obstacles along the track centerline with a random lateral
        offset, so they sit near the racing line but leave a gap to steer through."""
        self.obstacles = []
        if not self.track:
            return
        n = len(self.track)
        # skip the first ~10% of tiles so the car isn't hit immediately at spawn
        start_idx = max(int(n * 0.1), 5)
        pool = np.arange(start_idx, n)
        k = min(self.num_obstacles, len(pool))
        if k <= 0:
            return
        chosen = self.np_random.choice(pool, size=k, replace=False)
        for idx in chosen:
            alpha, beta, x, y = self.track[idx]
            offset = self.np_random.uniform(-4.0, 4.0)  # lateral distance from centerline
            ox = x + offset * math.cos(beta)
            oy = y + offset * math.sin(beta)
            self.obstacles.append((ox, oy))

    def step(self, action):
        obs, step_reward, terminated, truncated, info = super().step(action)
        if self.car is not None and self.obstacles:
            cx, cy = self.car.hull.position
            for i, (ox, oy) in enumerate(self.obstacles):
                if i in self._hit_this_episode:
                    continue
                if math.hypot(cx - ox, cy - oy) < self.obstacle_radius:
                    step_reward += self.collision_penalty
                    self._hit_this_episode.add(i)

        # stagnation check: looping on already-driven track earns a flat -0.1/frame
        # forever, which an undertrained agent can learn is "safer" than risking a
        # sharp corner or the final stretch. Cutting the episode short with a real
        # penalty the moment progress stalls removes that safe-loop exploit.
        if self.tile_visited_count > self._last_tile_count:
            self._last_tile_count = self.tile_visited_count
            self._steps_since_progress = 0
        else:
            self._steps_since_progress += 1
            if self._steps_since_progress >= self.stagnation_limit:
                step_reward += self.stagnation_penalty
                terminated = True
                info["stagnated"] = True

        info["total_collisions"] = len(self._hit_this_episode)
        return obs, step_reward, terminated, truncated, info

    def _render_road(self, zoom, translation, angle):
        super()._render_road(zoom, translation, angle)
        for (ox, oy) in self.obstacles:
            self._draw_obstacle(ox, oy, zoom, translation, angle)

    def _draw_obstacle(self, x, y, zoom, translation, angle):
        n_sides = 8
        poly = [
            (
                x + self.obstacle_radius * math.cos(2 * math.pi * k / n_sides),
                y + self.obstacle_radius * math.sin(2 * math.pi * k / n_sides),
            )
            for k in range(n_sides)
        ]
        self._draw_colored_polygon(self.surf, poly, (220, 40, 40), zoom, translation, angle)