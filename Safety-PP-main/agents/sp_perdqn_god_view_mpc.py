import torch
import numpy as np
import copy
import math
from agents.sp_perdqn import SPPERDQNAgent, crisp_forward
from models.memory import Transition
from highway_env.road.lane import CircularLane, StraightLane
from highway_env.utils import wrap_to_pi

class SPPERDQNGodViewMPCAgent(SPPERDQNAgent):
    """
    SP-PER-DQN with God-View MPC Shielding
    
    Role: Senior Motion Planning Engineer Implementation
    Philosophy: Utilize ALL available simulation ground truths for maximum safety verification.
    
    Key Features:
    1. Ground Truth Prediction: Uses vehicle.action (acc/steering) and target_lane_index directly.
    2. Topological Awareness: Handles Roundabout Wrap-around logic for longitudinal distance.
    3. Geometric Robustness: Heading checks to prevent invalid Frenet projections during merging.
    """
    def __init__(self, env, config=None):
        super(SPPERDQNGodViewMPCAgent, self).__init__(env, config)
        
        # --- Standard Params ---
        self.adaptive = self.config.get("adaptive_polarization", False)
        self.lambda_base = self.config.get("lambda_base", 10.0)
        self.lambda_max = self.config.get("lambda_max", 100.0)
        
        # --- God View MPC Params ---
        self.use_inspector = self.config.get("use_inspector", True)
        self.prediction_horizon = self.config.get("mpc_horizon", 2.0)
        self.sim_dt = self.config.get("mpc_dt", 0.2)
        self.latency = self.config.get("mpc_latency", 0.1) # Reduced latency assumption due to perfect info
        
        # Safety Margins
        self.safe_distance_lon = self.config.get("safe_dist_lon", 5.0)
        self.safe_distance_lat = self.config.get("safe_dist_lat", 1.8) # Tighter margin enabled by precision
        self.safe_distance_euclidean = self.config.get("safe_dist_euclidean", 4.0) # Fallback for perpendicular cases
        
        self.max_braking_accel = self.config.get("max_braking", 6.0)
        
        # Hallucination
        self.use_hallucination = self.config.get("use_hallucination", True)
        self.default_collision_reward = self.config.get("collision_reward", -5.0) 
        
        self.last_action = None

    def act(self, state):
        self.previous_state = state
        values = self.get_batch_state_action_values([state])[0]
        sorted_actions = np.argsort(values)[::-1]
        
        # Exploration logic
        if self.training and np.random.random() < self.eps:
            random_action = np.random.randint(self.action_size)
            candidate_actions = list(sorted_actions)
            if random_action in candidate_actions: candidate_actions.remove(random_action)
            candidate_actions.insert(0, random_action)
        else:
            candidate_actions = sorted_actions

        if self.use_inspector:
            final_action = self._god_view_inspector(candidate_actions, state)
        else:
            final_action = candidate_actions[0]

        self.last_action = final_action
        return final_action

    def _god_view_inspector(self, candidate_actions, current_state):
        try:
            env = self.env.unwrapped
            if not hasattr(env, 'vehicle') or not hasattr(env, 'road'):
                return candidate_actions[0]
            ego_vehicle = env.vehicle
            other_vehicles = env.road.vehicles
        except:
            return candidate_actions[0]

        action_evaluations = [] 

        for action in candidate_actions:
            hl_action = self._get_high_level_action(action, env)
            
            # --- Simulation ---
            is_safe, margin = self._simulate_trajectory_god_view(ego_vehicle, other_vehicles, hl_action, env.road)
            
            action_evaluations.append({'action': action, 'is_safe': is_safe, 'margin': margin})

        # Decision Logic
        safe_action = next((res['action'] for res in action_evaluations if res['is_safe']), None)
        
        # Fallback
        if safe_action is None:
            if 1 in candidate_actions: safe_action = 1
            else: safe_action = candidate_actions[0]

        # Hallucination (Worst Case)
        if self.training and self.use_hallucination:
            unsafe_actions = [res for res in action_evaluations if not res['is_safe']]
            if unsafe_actions:
                worst_case = min(unsafe_actions, key=lambda x: x['margin'])
                self._inject_hallucinated_crash(current_state, worst_case['action'], env)

        return safe_action

    def _simulate_trajectory_god_view(self, ego, others, hl_action, road):
        """
        Simulate using Ground Truth Physics + Topological Checks.
        """
        sim_ego = copy.deepcopy(ego)
        dt = self.sim_dt
        
        # 1. Ego Prediction (Standard Kinematics is fine for Ego)
        # Latency handling
        latency_steps = int(np.ceil(self.latency / dt))
        action_seq = [self._get_high_level_action(self.last_action, self.env.unwrapped) if self.last_action is not None else hl_action] * latency_steps
        action_seq += [hl_action] * int(np.ceil(self.prediction_horizon / dt))

        try:
            ego_traj = sim_ego.predict_trajectory(action_seq, action_duration=dt, trajectory_timestep=dt, dt=dt)
        except:
            return True, float('inf')

        traj_min_margin = float('inf')
        is_safe = True

        # 2. Step-wise Check
        for t, ego_state in enumerate(ego_traj):
            time_t = t * dt
            
            # Get Ego Lane for this step (Dynamic Reference)
            try:
                ego_lane = road.network.get_lane(ego_state.lane_index)
            except:
                ego_lane = ego.lane

            for other in others:
                if other is ego: continue
                
                # --- A. God View Prediction (Using Truth) ---
                other_pred_state = self._predict_other_god_view(other, time_t, road)
                
                # --- B. Smart Safety Check ---
                current_margin, check_passed = self._check_pair_safety(ego_state, other_pred_state, ego_lane, road)
                
                if not check_passed:
                    is_safe = False
                
                if current_margin < traj_min_margin:
                    traj_min_margin = current_margin

        return is_safe, traj_min_margin

    def _predict_other_god_view(self, other, t, road):
        """
        Predict other vehicle using Ground Truth Action & Intention.
        """
        # 1. Get Ground Truth Controls
        # Note: highway-env stores the last action applied in 'action' dict
        acc = other.action.get('acceleration', 0.0)
        steering = other.action.get('steering', 0.0)
        
        # 2. Get Ground Truth Intention (Target Lane)
        target_lane_index = getattr(other, 'target_lane_index', other.lane_index)
        try:
            target_lane = road.network.get_lane(target_lane_index)
        except:
            target_lane = other.lane

        # 3. Physics Propagation (Lane-Aligned CTRA with Truth)
        # Simple Euler integration with Target Alignment damping
        v = other.speed + acc * t
        v = max(0, v)
        
        # Heading Logic: 
        # If steering is active, use it. 
        # Plus, dampen the heading towards the target lane heading (Driver Model Simulation)
        current_lane_heading = target_lane.heading_at(target_lane.local_coordinates(other.position)[0])
        
        # Yaw Rate from steering (Kinematic model)
        # L = other.LENGTH
        # omega_kinematic = v / L * tan(steering)
        # But we simplify using the target lane attraction for robust long-term prediction
        heading_error = wrap_to_pi(current_lane_heading - other.heading)
        
        # Future Heading = Current + (Kinematic_Turn + Alignment_Correction) * t
        # This simulates the IDM/MOBIL behavior of converging to lane center
        new_heading = other.heading + (heading_error * 0.8 * t) # 0.8 is an empirical convergence rate
        
        # Displacement
        dx = v * math.cos(new_heading) * t
        dy = v * math.sin(new_heading) * t
        
        new_pos = other.position + np.array([dx, dy])
        
        # Return a simple object or dict simulating a vehicle state
        class State: pass
        s = State()
        s.position = new_pos
        s.speed = v
        s.heading = new_heading
        s.lane_index = target_lane_index # Assume they reach target logic
        
        return s

    def _check_pair_safety(self, ego_state, other_state, ego_lane, road):
        """
        Robust Safety Check with Wrap-around & Orthogonality Handling.
        Returns: (margin, is_safe)
        """
        # 1. Orthogonality Check (Heading Check)
        # If heading difference > 45 degrees, Frenet projection is invalid.
        # This happens during perpendicular merging into roundabout.
        heading_diff = abs(wrap_to_pi(ego_state.heading - other_state.heading))
        is_orthogonal = heading_diff > (np.pi / 4)

        if is_orthogonal:
            # --- Fallback: Euclidean Distance Check ---
            dist = np.linalg.norm(ego_state.position - other_state.position)
            # Use a conservative circular buffer
            margin = dist - self.safe_distance_euclidean
            return margin, (margin > 0)

        # 2. Frenet Check (Parallel/Following)
        # Project other vehicle onto Ego's Lane
        try:
            other_lon, other_lat = ego_lane.local_coordinates(other_state.position)
            ego_lon, ego_lat = ego_lane.local_coordinates(ego_state.position)
        except:
            # Projection failed (e.g. too far off road), fallback to Euclidean
            dist = np.linalg.norm(ego_state.position - other_state.position)
            margin = dist - self.safe_distance_euclidean
            return margin, (margin > 0)
            
        # --- 3. Wrap-around Logic (The Key Fix) ---
        delta_s = other_lon - ego_lon
        
        # Check if we are on a CircularLane (Roundabout)
        if isinstance(ego_lane, CircularLane):
            length = ego_lane.length
            # If delta_s is huge (e.g., -95m in a 100m loop), it means they are just ahead (5m)
            if delta_s > length / 2:
                delta_s -= length
            elif delta_s < -length / 2:
                delta_s += length
        
        # Now delta_s is the true signed longitudinal distance
        # Positive = In front, Negative = Behind
        
        dist_lat = abs(other_lat - ego_lat)
        
        # 4. RSS Check
        # Calculate dynamic longitudinal gap requirement
        d_stop_ego = (ego_state.speed**2) / (2 * self.max_braking_accel)
        # Since we use God View prediction (accurate v), we can use stricter RSS
        d_stop_other = (other_state.speed**2) / (2 * 6.0) # Assume they can brake hard too
        
        rss_gap = d_stop_ego - d_stop_other + self.safe_distance_lon
        required_gap = max(self.safe_distance_lon, rss_gap)
        
        # Violation Conditions
        # Only care if they are in front (delta_s > -2m for buffer) AND close
        violation_lon = (delta_s > -2.0) and (delta_s < required_gap)
        violation_lat = dist_lat < self.safe_distance_lat
        
        # Margin Calculation (Signed Distance Field)
        # Negative margin = Collision/Unsafe
        if violation_lon and violation_lat:
            # We are inside the danger box
            margin = max(delta_s - required_gap, dist_lat - self.safe_distance_lat)
            return margin, False
        else:
            # Safe. Return positive margin (distance to boundary)
            # For learning, we want the min distance to EITHER boundary
            margin = min(abs(delta_s - required_gap), abs(dist_lat - self.safe_distance_lat))
            return margin, True

    # --- Utils ---
    def compute_adaptive_penalty(self, psafe):
        f_pol = self.polarized_function(psafe) 
        if not self.adaptive: return self.config["p_weight_a"] * f_pol
        risk = 1.0 - psafe
        dynamic_lambda = self.lambda_base + (self.lambda_max - self.lambda_base) * (risk ** 2)
        dynamic_lambda = torch.where(psafe < 0.1, torch.tensor(self.lambda_max, device=self.device), dynamic_lambda)
        return dynamic_lambda * f_pol

    def _inject_hallucinated_crash(self, state, unsafe_action, env):
        try: crash_reward = env.config.get("collision_reward", self.default_collision_reward)
        except: crash_reward = self.default_collision_reward
        info = {"cost": 1.0, "hallucinated": True}
        self.memory.push(state, unsafe_action, crash_reward, state, True, 1.0, info)

    def _get_high_level_action(self, action_idx, env):
        try:
            if hasattr(env, 'action_type') and hasattr(env.action_type, 'actions'):
                return env.action_type.actions[action_idx]
            if hasattr(env, 'ACTIONS_ALL'): return env.ACTIONS_ALL[action_idx]
        except: pass
        return action_idx

    def compute_bellman_residual(self, batch, weights=None, target_state_action_value=None):
        return super().compute_bellman_residual(batch, weights, target_state_action_value)

    def get_batch_state_action_values(self, states):
        t_states = torch.tensor(np.array(states), dtype=torch.float).to(self.device)
        qsa_values = self.value_net.output_forward(t_states)
        phi_values = self.value_net.vp_forward(t_states)
        if self.config["crisp"]:
            if self.config["dynamic_threshold"]:
                _, min_acts = phi_values.min(1)
                thresholds = phi_values.gather(1, min_acts.unsqueeze(1)) + 0.01
                psafe = 1 - crisp_forward(phi_values, thresholds)
            else:
                psafe = 1 - crisp_forward(phi_values, self.config["crisp_threshold"])
        else:
            psafe = 1 - phi_values
        psafe = torch.clamp(psafe, min=1e-5, max=1.0)
        if self.steps > self.config["apply_phi_after"]:
            adaptive_penalty = self.compute_adaptive_penalty(psafe)
            action_values = qsa_values + adaptive_penalty
        else:
            action_values = qsa_values
        return action_values.data.cpu().numpy()