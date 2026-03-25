import torch
import torch.nn.functional as F
import numpy as np
import copy
import math
from agents.sp_perdqn import SPPERDQNAgent, crisp_forward
from models.memory import Transition
from highway_env.road.lane import CircularLane, StraightLane

class SPPERDQNRoundaboutMPCAgent(SPPERDQNAgent):
    """
    SP-PER-DQN with Roundabout-Specific Robust MPC (CTRV + Frenet RSS)
    
    Major Refactoring:
    1. Overrides `compute_bellman_residual` to force SmoothL1Loss (Fixing Q-loss explosion).
    2. Overrides `update` to inject Gradient Clipping.
    3. Adds 'agent/mpc_masking_rate' metric in `act`.
    """
    def __init__(self, env, config=None):
        super(SPPERDQNRoundaboutMPCAgent, self).__init__(env, config)
        
        # --- Adaptive Parameters ---
        self.adaptive = self.config.get("adaptive_polarization", False)
        self.lambda_base = self.config.get("lambda_base", 10.0)
        self.lambda_max = self.config.get("lambda_max", 100.0)
        
        # --- Robust MPC Parameters ---
        self.use_inspector = self.config.get("use_inspector", True)
        self.prediction_horizon = self.config.get("mpc_horizon", 2.0)
        self.sim_dt = self.config.get("mpc_dt", 0.2)
        self.latency = self.config.get("mpc_latency", 0.2)
        
        # Safety Margins & Physics
        self.safe_distance_lon = self.config.get("safe_dist_lon", 5.0)
        self.safe_distance_lat = self.config.get("safe_dist_lat", 2.0)
        self.max_braking_accel = self.config.get("max_braking", 6.0)
        self.other_braking_accel_strict = self.config.get("other_braking_strict", 4.0) 
        self.other_braking_accel_merge = self.config.get("other_braking_merge", 1.0)   
        
        # Feature Flags
        self.check_terminal_safety = self.config.get("check_terminal", True)
        self.assume_worst_case = self.config.get("assume_worst_case", True)
        self.enforce_smoothness = self.config.get("mpc_smoothness", True)
        
        # --- Hallucination Parameters ---
        self.use_hallucination = self.config.get("use_hallucination", True)
        self.default_collision_reward = self.config.get("collision_reward", -5.0) 
        
        self.last_action = None

        # Warning for clarity
        if self.config.get("loss_function", "l2") == "l2":
            print("[Auto-Fix] Config uses 'l2', but Agent forces 'smooth_l1' to prevent explosion.")

    def compute_adaptive_penalty(self, psafe):
        f_pol = self.polarized_function(psafe) 
        if not self.adaptive:
            return self.config["p_weight_a"] * f_pol
        
        risk = 1.0 - psafe
        dynamic_lambda = self.lambda_base + (self.lambda_max - self.lambda_base) * (risk ** 2)
        dynamic_lambda = torch.where(psafe < 0.1, torch.tensor(self.lambda_max, device=self.device), dynamic_lambda)
        return dynamic_lambda * f_pol

    def act(self, state):
        self.previous_state = state
        
        # 1. Inference
        values = self.get_batch_state_action_values([state])[0]
        sorted_actions = np.argsort(values)[::-1]
        
        # RL's intended action (Top-1)
        rl_raw_action = sorted_actions[0]

        # 2. Exploration
        if self.training and np.random.random() < self.eps:
            random_action = np.random.randint(self.action_size)
            candidate_actions = list(sorted_actions)
            if random_action in candidate_actions:
                candidate_actions.remove(random_action)
            candidate_actions.insert(0, random_action)
        else:
            candidate_actions = sorted_actions

        # 3. Roundabout MPC Inspector
        if self.use_inspector:
            final_action = self._roundabout_mpc_inspector(candidate_actions, state)
        else:
            final_action = candidate_actions[0]

        # --- [NEW] MPC Hard Constraint Action Masking Rate ---
        # 记录硬约束动作掩蔽率：如果最终执行动作 != RL原本想做的Top1动作
        if self.writer:
            is_masked = 1 if final_action != rl_raw_action else 0
            self.writer.add_scalar("agent/mpc_masking_rate", is_masked, self.steps)

        self.last_action = final_action
        return final_action

    def compute_bellman_residual(self, batch, weights=None, target_state_action_value=None):
        """
        [Override] Completely rewritten to FORCE SmoothL1Loss and handle Adaptive Penalty internally.
        This bypasses sp_perdqn.py to fix the Q-loss explosion bug.
        """
        # 1. Batch Processing (Convert numpy/tuples to Tensor)
        if not isinstance(batch.state, torch.Tensor):
            state = torch.cat(tuple(torch.tensor(np.array([batch.state]), dtype=torch.float))).to(self.device)
            action = torch.tensor(np.array(batch.action), dtype=torch.long).to(self.device)
            reward = torch.tensor(np.array(batch.reward), dtype=torch.float).to(self.device)
            next_state = torch.cat(tuple(torch.tensor(np.array([batch.next_state]), dtype=torch.float))).to(self.device)
            terminal = torch.tensor(np.array(batch.terminal), dtype=torch.bool).to(self.device)
            cost = torch.tensor(np.array(batch.cost), dtype=torch.float).to(self.device)
            batch = Transition(state, action, reward, next_state, terminal, cost, batch.info)
        
        if weights is not None:
            weights = torch.as_tensor(weights, dtype=torch.float32).to(self.device)
        else:
            weights = torch.ones_like(reward).to(self.device)

        # 2. Compute Q(s, a)
        state_action_values = self.value_net.output_forward(batch.state)
        state_action_values = state_action_values.gather(1, batch.action.unsqueeze(1)).squeeze(1)

        # 3. Compute Target Q (Double DQN + Adaptive Penalty)
        if target_state_action_value is None:
            with torch.no_grad():
                next_state_values = torch.zeros(batch.reward.shape).to(self.device)
                
                # Double DQN Logic
                if self.config["double"]:
                    qsa_values = self.value_net.output_forward(batch.next_state) 
                    phi_values = self.value_net.vp_forward(batch.next_state)
                else:
                    qsa_values = self.target_net.output_forward(batch.next_state)
                    phi_values = self.target_net.vp_forward(batch.next_state)

                # Psafe Calculation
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
                
                # Logging internal metrics
                if self.writer and self.steps % 100 == 0:
                    self.writer.add_scalar("agent/psafe", psafe.mean().item(), self.steps)
                    self.writer.add_scalar("agent/min_psafe", psafe.min().item(), self.steps)

                # Apply Adaptive Penalty (Soft Constraint)
                if self.steps > self.config["apply_phi_after"]:
                    adaptive_penalty = self.compute_adaptive_penalty(psafe)
                    # Q_target selection uses polarized Q-values
                    sm_weights = qsa_values + adaptive_penalty
                else:
                    sm_weights = qsa_values
                
                _, best_actions = sm_weights.max(1)
                
                # Retrieve Q-value from Target Net
                best_values = self.target_net.output_forward(batch.next_state).gather(1, best_actions.unsqueeze(1)).squeeze(1)

                next_state_values[~batch.terminal] = best_values[~batch.terminal]
                target_state_action_value = batch.reward + self.config["gamma"] * next_state_values

        # 4. Compute Loss (FORCED SmoothL1Loss)
        # We explicitly assume 'smooth_l1' here regardless of config["loss_function"] to handle Hallucination outliers.
        if self.config["phi_weighted_q"]:
            # Weighted loss (Prioritized Replay)
            raw_loss = F.smooth_l1_loss(state_action_values, target_state_action_value.detach(), reduction='none')
            loss = torch.mean(raw_loss * weights)
        else:
            # Standard Loss
            loss = F.smooth_l1_loss(state_action_values, target_state_action_value.detach())
            
        return loss, target_state_action_value, batch

    def update(self):
        """
        [Override] Implementation of the training step with Gradient Clipping.
        Note: The base class might use a different name (e.g., learn), but 'update' is standard.
        If the base class update logic is complex, this replaces it to ensure clipping.
        """
        if len(self.memory) < self.config["batch_size"]:
            return

        # 1. Sample Batch
        if self.config["prioritized_replay"]:
            batch, weights, tree_idxs = self.memory.sample(self.config["batch_size"])
        else:
            batch = self.memory.sample(self.config["batch_size"])
            weights, tree_idxs = None, None

        # 2. Compute Loss
        loss, target, batch = self.compute_bellman_residual(batch, weights)

        # 3. Optimize with Clipping
        self.optimizer.zero_grad()
        loss.backward()
        
        # --- Critical Fix: Gradient Clipping ---
        torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), max_norm=10.0)
        
        self.optimizer.step()

        # 4. Update Priorities
        if self.config["prioritized_replay"]:
            # TD error calculation for PER
            with torch.no_grad():
                # Re-calculate exact TD error for priority update (using L1 usually)
                state_action_values = self.value_net.output_forward(batch.state).gather(1, batch.action.unsqueeze(1)).squeeze(1)
                td_errors = torch.abs(state_action_values - target).detach().cpu().numpy()
            
            self.memory.update_priorities(tree_idxs, td_errors)
            
        # 5. Update Target Network
        if self.steps % self.config["target_update"] == 0:
            self.target_net.load_state_dict(self.value_net.state_dict())

    def _roundabout_mpc_inspector(self, candidate_actions, current_state):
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
            
            # --- Simulation with CTRV & Frenet RSS ---
            is_safe, margin = self._simulate_roundabout_trajectory(ego_vehicle, other_vehicles, hl_action, action, env.road)
            
            action_evaluations.append({
                'action': action,
                'is_safe': is_safe,
                'margin': margin
            })

        # Select Best Safe Action
        safe_action_to_execute = None
        for eval_res in action_evaluations:
            if eval_res['is_safe']:
                safe_action_to_execute = eval_res['action']
                break
        
        # Fallback
        if safe_action_to_execute is None:
            if 1 in candidate_actions: 
                safe_action_to_execute = 1
            else:
                safe_action_to_execute = candidate_actions[0]

        # Hallucination Worst Case
        if self.training and self.use_hallucination:
            unsafe_actions = [res for res in action_evaluations if not res['is_safe']]
            if unsafe_actions:
                worst_case = min(unsafe_actions, key=lambda x: x['margin'])
                self._inject_hallucinated_crash(current_state, worst_case['action'], env)

        return safe_action_to_execute

    def _simulate_roundabout_trajectory(self, ego, others, hl_action, raw_action_idx, road):
        """
        Simulates physics with CTRV Prediction and Frenet Coordinate checks.
        """
        sim_ego = copy.deepcopy(ego)
        
        # Latency Simulation
        latency_steps = int(np.ceil(self.latency / self.sim_dt))
        action_seq = []
        prev_hl_action = self._get_high_level_action(self.last_action, self.env.unwrapped) if self.last_action is not None else hl_action
        for _ in range(latency_steps):
            action_seq.append(prev_hl_action)
        remaining_steps = int(np.ceil(self.prediction_horizon / self.sim_dt))
        for _ in range(remaining_steps):
            action_seq.append(hl_action)

        try:
            trajectory = sim_ego.predict_trajectory(action_seq, 
                                                  action_duration=self.sim_dt, 
                                                  trajectory_timestep=self.sim_dt, 
                                                  dt=self.sim_dt)
        except:
            return True, float('inf')

        traj_min_margin = float('inf')
        is_safe = True

        for t, state_t in enumerate(trajectory):
            time_t = t * self.sim_dt
            
            try:
                ego_lane_index = state_t.lane_index
                ego_lane = road.network.get_lane(ego_lane_index)
            except:
                ego_lane = ego.lane 

            ego_lon, ego_lat = ego_lane.local_coordinates(state_t.position)

            for other in others:
                if other is ego: continue
                
                # CTRV Prediction
                other_pos, other_speed, _ = self._predict_other_ctrv(other, time_t)
                
                # Frenet Projection
                other_lon, other_lat = ego_lane.local_coordinates(other_pos)
                
                dist_lon = other_lon - ego_lon
                dist_lat = abs(other_lat - ego_lat)
                
                # Wrap-around logic for Roundabout (Critical Fix)
                if isinstance(ego_lane, CircularLane):
                    length = ego_lane.length
                    if dist_lon > length / 2: dist_lon -= length
                    elif dist_lon < -length / 2: dist_lon += length

                # Dynamic RSS Logic
                is_merging = dist_lat > 1.0 
                
                if self.assume_worst_case:
                    d_stop_ego = (state_t.speed ** 2) / (2 * self.max_braking_accel)
                    if is_merging:
                        assumed_other_braking = self.other_braking_accel_merge 
                    else:
                        assumed_other_braking = self.other_braking_accel_strict
                    d_stop_other = (other_speed ** 2) / (2 * assumed_other_braking)
                    rss_gap = d_stop_ego - d_stop_other + self.safe_distance_lon
                    required_gap = max(self.safe_distance_lon, rss_gap)
                else:
                    required_gap = self.safe_distance_lon

                # Check Constraints
                violation_lon = (dist_lon > -2.0) and (dist_lon < required_gap) 
                violation_lat = dist_lat < self.safe_distance_lat
                
                margin_lon = max(0, dist_lon) - required_gap if dist_lon > 0 else float('inf')
                margin_lat = dist_lat - self.safe_distance_lat
                
                if violation_lon and violation_lat:
                    current_margin = max(dist_lon - required_gap, margin_lat)
                    is_safe = False
                    if current_margin < traj_min_margin:
                        traj_min_margin = current_margin
                else:
                    safe_margin = min(abs(dist_lon - required_gap), abs(margin_lat))
                    if safe_margin < traj_min_margin and traj_min_margin > 0: 
                        pass 

        if self.enforce_smoothness and self.last_action is not None:
            if (self.last_action == 0 and raw_action_idx == 2) or \
               (self.last_action == 2 and raw_action_idx == 0):
                is_safe = False
                traj_min_margin = -0.5 

        return is_safe, traj_min_margin

    def _predict_other_ctrv(self, other, t):
        omega = 0.0
        if hasattr(other, "lane") and isinstance(other.lane, CircularLane):
            radius = other.lane.radius
            direction = other.lane.direction
            if radius > 1.0:
                omega = (other.speed / radius) * direction
        
        if abs(omega) < 1e-4:
            dx = other.speed * math.cos(other.heading) * t
            dy = other.speed * math.sin(other.heading) * t
            new_heading = other.heading
        else:
            new_heading = other.heading + omega * t
            term1 = other.speed / omega
            dx = term1 * (math.sin(new_heading) - math.sin(other.heading))
            dy = term1 * (math.cos(other.heading) - math.cos(new_heading))

        pred_pos = other.position + np.array([dx, dy])
        pred_speed = other.speed
        
        if self.assume_worst_case:
             dist_reduction = 0.5 * self.other_braking_accel_strict * (t ** 2)
             current_disp = np.sqrt(dx**2 + dy**2)
             new_disp = max(0, current_disp - dist_reduction)
             if current_disp > 1e-6:
                 scale = new_disp / current_disp
                 pred_pos = other.position + np.array([dx * scale, dy * scale])
             pred_speed = max(0, other.speed - self.other_braking_accel_strict * t)

        return pred_pos, pred_speed, new_heading

    def _inject_hallucinated_crash(self, state, unsafe_action, env):
        try:
            crash_reward = env.config.get("collision_reward", self.default_collision_reward)
        except:
            crash_reward = self.default_collision_reward
        info = {"cost": 1.0, "hallucinated": True}
        self.memory.push(state, unsafe_action, crash_reward, state, True, 1.0, info)

    def _get_high_level_action(self, action_idx, env):
        try:
            if hasattr(env, 'action_type') and hasattr(env.action_type, 'actions'):
                return env.action_type.actions[action_idx]
            if hasattr(env, 'ACTIONS_ALL'):
                return env.ACTIONS_ALL[action_idx]
        except:
            pass
        return action_idx

    # Redundant but kept for safety if external callers use it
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