import torch

from agents.sp_perdqn import SPPERDQNAgent


class AdaptiveSPPERDQNAgent(SPPERDQNAgent):
    def __init__(self, env, config=None):
        super(AdaptiveSPPERDQNAgent, self).__init__(env, config)

        base_weight = float(self.config.get("p_weight_a", 1.0))
        self.adaptive = self.config.get("adaptive_polarization", False)
        self.lambda_base = float(self.config.get("lambda_base", 0.75 * base_weight))
        self.lambda_max = float(self.config.get("lambda_max", 1.20 * base_weight))
        self.risk_sensitivity = float(self.config.get("risk_sensitivity", 8.0))
        self.risk_threshold = float(self.config.get("risk_threshold", 0.25))
        self.uncertainty_blend = float(self.config.get("uncertainty_blend", 0.10))
        self.safe_bonus_scale = float(self.config.get("safe_bonus_scale", 0.0))
        self.safe_bonus_threshold = float(self.config.get("safe_bonus_threshold", 0.80))

        if self.lambda_max < self.lambda_base:
            self.lambda_max = self.lambda_base
        self.uncertainty_blend = float(min(max(self.uncertainty_blend, 0.0), 1.0))

    def compute_penalty_scale(self, psafe):
        if not self.adaptive:
            return super().compute_penalty_scale(psafe)

        risk = 1.0 - psafe
        risk_gate = torch.sigmoid(self.risk_sensitivity * (risk - self.risk_threshold))
        uncertainty = 4.0 * psafe * risk
        blend = (1.0 - self.uncertainty_blend) * risk_gate + self.uncertainty_blend * uncertainty
        dynamic_lambda = self.lambda_base + (self.lambda_max - self.lambda_base) * blend
        dynamic_lambda = torch.clamp(dynamic_lambda, min=self.lambda_base, max=self.lambda_max)

        writer = getattr(self, "writer", None)
        if writer is not None:
            writer.add_scalar("agent/adaptive_lambda_mean", dynamic_lambda.mean().item(), self.steps)
            writer.add_scalar("agent/adaptive_lambda_max", dynamic_lambda.max().item(), self.steps)
            writer.add_scalar("agent/adaptive_lambda_min", dynamic_lambda.min().item(), self.steps)

        return dynamic_lambda

    def compute_penalty(self, psafe):
        penalty = self.compute_penalty_scale(psafe) * self.polarized_function(psafe)

        if self.adaptive and self.safe_bonus_scale > 0:
            safe_bonus = self.safe_bonus_scale * torch.relu(psafe - self.safe_bonus_threshold)
            penalty = penalty + safe_bonus

            writer = getattr(self, "writer", None)
            if writer is not None:
                writer.add_scalar("agent/safe_bonus_mean", safe_bonus.mean().item(), self.steps)

        return penalty
