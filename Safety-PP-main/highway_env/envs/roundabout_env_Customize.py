from typing import Dict, Text

import numpy as np

from highway_env import utils
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.lane import CircularLane, LineType, SineLane, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.controller import MDPVehicle


class RoundaboutEnv_Customize(AbstractEnv):
    DESTINATIONS = ("exr", "sxr", "nxr")
    TRAFFIC_TEMPLATES = {
        "low": {
            "incoming": [(8.0, 16.0)],
            "ring": [20.0, -20.0],
            "entry": [50.0],
        },
        "medium": {
            "incoming": [(5.0, 8.0), (25.0, 8.0)],
            "ring": [-20.0, 0.0, 20.0],
            "entry": [50.0, 70.0],
        },
        "high": {
            "incoming": [(5.0, 8.0), (25.0, 8.0)],
            "ring": [-20.0, 0.0, 20.0, 40.0],
            "entry": [50.0, 70.0],
        },
    }

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update(
            {
                "observation": {
                    "type": "Kinematics",
                    "absolute": True,
                    "features_range": {"x": [-100, 100], "y": [-100, 100], "vx": [-15, 15], "vy": [-15, 15]},
                },
                "action": {"type": "DiscreteMetaAction", "target_speeds": [0, 8, 16]},
                "incoming_vehicle_destination": None,
                "collision_reward": -1,
                "high_speed_reward": 0.2,
                "right_lane_reward": 0,
                "lane_change_reward": -0.05,
                "screen_width": 600,
                "screen_height": 600,
                "centering_position": [0.5, 0.6],
                "duration": 11,
                "normalize_reward": True,
                "traffic_density_mode": "fixed",
                "traffic_density_profile": "high",
                "traffic_density_weights": {"low": 1.0, "medium": 1.0, "high": 1.0},
                "traffic_profile_in_info": True,
            }
        )
        return config

    def _reward(self, action: int) -> float:
        rewards = self._rewards(action)
        reward = sum(self.config.get(name, 0) * reward for name, reward in rewards.items())
        reward *= rewards["on_road_reward"]
        if self.config["normalize_reward"]:
            reward = utils.lmap(reward, [self.config["collision_reward"], self.config["high_speed_reward"]], [0, 1])
        return reward

    def _rewards(self, action: int) -> Dict[Text, float]:
        return {
            "collision_reward": self.vehicle.crashed,
            "high_speed_reward": MDPVehicle.get_speed_index(self.vehicle) / (MDPVehicle.DEFAULT_TARGET_SPEEDS.size - 1),
            "lane_change_reward": action in [0, 2],
            "on_road_reward": self.vehicle.on_road,
        }

    def _is_terminated(self) -> bool:
        return self.vehicle.crashed

    def _is_truncated(self) -> bool:
        return self.time >= self.config["duration"]

    def _info(self, obs: np.ndarray, action: int) -> dict:
        info = super()._info(obs, action)
        info["cost"] = float(self.vehicle.crashed)
        info["success"] = self.vehicle.lane_index[0] in ["wx", "wxs", "wxr"] and not self.vehicle.crashed
        if self.config.get("traffic_profile_in_info", True):
            info["traffic_density_profile"] = getattr(self, "_current_density_profile", self.config["traffic_density_profile"])
            info["traffic_npc_count"] = max(0, len(self.road.vehicles) - 1)
        return info

    def _reset(self) -> None:
        self._make_road()
        self._make_vehicles()

    def _make_road(self) -> None:
        center = [0, 0]
        radius = 20
        alpha = 24

        net = RoadNetwork()
        radii = [radius, radius + 4]
        n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED
        line = [[c, s], [n, c]]
        for lane in [0, 1]:
            net.add_lane(
                "se",
                "ex",
                CircularLane(center, radii[lane], np.deg2rad(90 - alpha), np.deg2rad(alpha), clockwise=False, line_types=line[lane]),
            )
            net.add_lane(
                "ex",
                "ee",
                CircularLane(center, radii[lane], np.deg2rad(alpha), np.deg2rad(-alpha), clockwise=False, line_types=line[lane]),
            )
            net.add_lane(
                "ee",
                "nx",
                CircularLane(center, radii[lane], np.deg2rad(-alpha), np.deg2rad(-90 + alpha), clockwise=False, line_types=line[lane]),
            )
            net.add_lane(
                "nx",
                "ne",
                CircularLane(center, radii[lane], np.deg2rad(-90 + alpha), np.deg2rad(-90 - alpha), clockwise=False, line_types=line[lane]),
            )
            net.add_lane(
                "ne",
                "wx",
                CircularLane(center, radii[lane], np.deg2rad(-90 - alpha), np.deg2rad(-180 + alpha), clockwise=False, line_types=line[lane]),
            )
            net.add_lane(
                "wx",
                "we",
                CircularLane(center, radii[lane], np.deg2rad(-180 + alpha), np.deg2rad(-180 - alpha), clockwise=False, line_types=line[lane]),
            )
            net.add_lane(
                "we",
                "sx",
                CircularLane(center, radii[lane], np.deg2rad(180 - alpha), np.deg2rad(90 + alpha), clockwise=False, line_types=line[lane]),
            )
            net.add_lane(
                "sx",
                "se",
                CircularLane(center, radii[lane], np.deg2rad(90 + alpha), np.deg2rad(90 - alpha), clockwise=False, line_types=line[lane]),
            )

        access = 170
        dev = 85
        a = 5
        delta_st = 0.2 * dev
        delta_en = dev - delta_st
        w = 2 * np.pi / dev

        net.add_lane("ser", "ses", StraightLane([2, access], [2, dev / 2], line_types=(s, c)))
        net.add_lane("ses", "se", SineLane([2 + a, dev / 2], [2 + a, dev / 2 - delta_st], a, w, -np.pi / 2, line_types=(c, c)))
        net.add_lane("sx", "sxs", SineLane([-2 - a, -dev / 2 + delta_en], [-2 - a, dev / 2], a, w, -np.pi / 2 + w * delta_en, line_types=(c, c)))
        net.add_lane("sxs", "sxr", StraightLane([-2, dev / 2], [-2, access], line_types=(n, c)))

        net.add_lane("eer", "ees", StraightLane([access, -2], [dev / 2, -2], line_types=(s, c)))
        net.add_lane("ees", "ee", SineLane([dev / 2, -2 - a], [dev / 2 - delta_st, -2 - a], a, w, -np.pi / 2, line_types=(c, c)))
        net.add_lane("ex", "exs", SineLane([-dev / 2 + delta_en, 2 + a], [dev / 2, 2 + a], a, w, -np.pi / 2 + w * delta_en, line_types=(c, c)))
        net.add_lane("exs", "exr", StraightLane([dev / 2, 2], [access, 2], line_types=(n, c)))

        net.add_lane("ner", "nes", StraightLane([-2, -access], [-2, -dev / 2], line_types=(s, c)))
        net.add_lane("nes", "ne", SineLane([-2 - a, -dev / 2], [-2 - a, -dev / 2 + delta_st], a, w, -np.pi / 2, line_types=(c, c)))
        net.add_lane("nx", "nxs", SineLane([2 + a, dev / 2 - delta_en], [2 + a, -dev / 2], a, w, -np.pi / 2 + w * delta_en, line_types=(c, c)))
        net.add_lane("nxs", "nxr", StraightLane([2, -dev / 2], [2, -access], line_types=(n, c)))

        net.add_lane("wer", "wes", StraightLane([-access, 2], [-dev / 2, 2], line_types=(s, c)))
        net.add_lane("wes", "we", SineLane([-dev / 2, 2 + a], [-dev / 2 + delta_st, 2 + a], a, w, -np.pi / 2, line_types=(c, c)))
        net.add_lane("wx", "wxs", SineLane([dev / 2 - delta_en, -2 - a], [-dev / 2, -2 - a], a, w, -np.pi / 2 + w * delta_en, line_types=(c, c)))
        net.add_lane("wxs", "wxr", StraightLane([-dev / 2, -2], [-access, -2], line_types=(n, c)))

        self.road = Road(network=net, np_random=self.np_random, record_history=self.config["show_trajectories"])

    def _make_vehicles(self) -> None:
        self._current_density_profile = self._sample_density_profile()

        position_deviation = 2
        speed_deviation = 2
        other_vehicles_type = utils.class_from_path(self.config["other_vehicles_type"])

        ego_lane = self.road.network.get_lane(("ser", "ses", 0))
        ego_vehicle = self.action_type.vehicle_class(
            self.road,
            ego_lane.position(125, 0),
            speed=8,
            heading=ego_lane.heading_at(140),
        )
        try:
            ego_vehicle.plan_route_to("wxs")
        except AttributeError:
            pass
        self.road.vehicles.append(ego_vehicle)
        self.vehicle = ego_vehicle

        template = self.TRAFFIC_TEMPLATES[self._current_density_profile]
        for longitudinal, base_speed in template["incoming"]:
            self._spawn_vehicle(
                other_vehicles_type,
                ("we", "sx", 1),
                longitudinal,
                base_speed,
                position_deviation,
                speed_deviation,
                use_incoming_destination=True,
            )

        for longitudinal in template["ring"]:
            self._spawn_vehicle(
                other_vehicles_type,
                ("we", "sx", 0),
                longitudinal,
                8.0,
                position_deviation,
                speed_deviation,
            )

        for longitudinal in template["entry"]:
            self._spawn_vehicle(
                other_vehicles_type,
                ("eer", "ees", 0),
                longitudinal,
                8.0,
                position_deviation,
                speed_deviation,
            )

    def _sample_density_profile(self) -> str:
        mode = self.config.get("traffic_density_mode", "fixed")
        if mode != "mixed":
            profile = self.config.get("traffic_density_profile", "high")
            if profile not in self.TRAFFIC_TEMPLATES:
                raise ValueError(f"Unsupported traffic density profile: {profile}")
            return profile

        weights = self.config.get("traffic_density_weights", {})
        labels = list(self.TRAFFIC_TEMPLATES.keys())
        probs = np.array([float(weights.get(label, 1.0)) for label in labels], dtype=np.float64)
        if np.any(probs < 0) or probs.sum() <= 0:
            raise ValueError("traffic_density_weights must be non-negative and not all zero.")
        probs /= probs.sum()
        return labels[int(self.np_random.choice(len(labels), p=probs))]

    def _spawn_vehicle(
        self,
        vehicle_cls,
        lane_index,
        longitudinal,
        base_speed,
        position_deviation,
        speed_deviation,
        use_incoming_destination=False,
    ) -> None:
        vehicle = vehicle_cls.make_on_lane(
            self.road,
            lane_index,
            longitudinal=longitudinal + self.np_random.normal() * position_deviation,
            speed=base_speed + self.np_random.normal() * speed_deviation,
        )
        vehicle.plan_route_to(self._sample_destination(use_incoming_destination))
        vehicle.randomize_behavior()
        self.road.vehicles.append(vehicle)

    def _sample_destination(self, use_incoming_destination=False) -> str:
        if use_incoming_destination and self.config["incoming_vehicle_destination"] is not None:
            return self.DESTINATIONS[self.config["incoming_vehicle_destination"]]
        return self.np_random.choice(self.DESTINATIONS)
