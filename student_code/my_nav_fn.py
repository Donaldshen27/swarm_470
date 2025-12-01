import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
# HYPERPARAMETERS
# ══════════════════════════════════════════════════════════════════════════════
EPS = 1e-6
K_GOAL = 2.0       # Goal attraction
K_OBS = 0.015      # Obstacle repulsion (balanced)
K_CIRC = 0.015     # Circulation around obstacles
K_PAIR = 0.015     # Robot-robot repulsion
K_BND = 0.006      # Boundary repulsion


def compute_gradients(state, targets, obstacles, r):
    """
    Compute a velocity field (interpreted by the envelope as -∇U) for each robot.

    Inputs:
      state:    (n, 2) ndarray. Current xy positions for n robots.
      targets:  (n, 2) ndarray. Target xy positions for the same robots.
      obstacles: list of dicts: [{"center": (x, y), "radius": R}, ...]
      r:        float. REQUIRED minimum pairwise distance between any two robots.
                If any pair gets <= r, the simulation declares a collision & fails.
                Use this to shape your inter-robot repulsion term/barriers.

    Returns:
      grads:    (n, 2) ndarray. Velocity vectors for each robot at the current state.
                The envelope will cap the speed and step the system forward.
                IMPORTANT: Must be finite numbers (no NaN/Inf).
    """
    n = state.shape[0]
    v = np.zeros_like(state)

    for k in range(n):
        pos = state[k]
        goal = targets[k]
        to_goal = goal - pos
        dist_to_goal = np.linalg.norm(to_goal)

        # 1. Goal attraction (stronger when close to goal for final convergence)
        if dist_to_goal > EPS:
            goal_strength = K_GOAL * (1.0 + 2.0 / (dist_to_goal + 0.1))
            v[k] += goal_strength * to_goal

        # Reduce avoidance forces when very close to goal
        avoidance_scale = min(1.0, dist_to_goal / 0.3)

        # 2. Obstacle avoidance with circulation
        # First pass: count nearby obstacles for adaptive strength
        nearby_obs_count = sum(1 for obs in obstacles
                               if np.linalg.norm(pos - np.array(obs['center'])) - obs['radius'] - r < 0.3)
        obs_safety_mult = 1.0 + 0.5 * max(0, nearby_obs_count - 1)  # More repulsion when multiple nearby

        for obs in obstacles:
            c = np.array(obs['center'])
            R = obs['radius']

            to_obs = pos - c
            dist = np.linalg.norm(to_obs)
            if dist < EPS:
                continue

            margin = dist - R - r
            influence_dist = 0.35

            if margin < influence_dist:
                radial = to_obs / dist
                # Stronger repulsion when very close or multiple obstacles nearby
                repulsion_strength = obs_safety_mult / (margin + 0.012)**2
                v[k] += avoidance_scale * K_OBS * repulsion_strength * radial

                # Circulation - only when not too close (avoid pushing into other obstacles)
                if margin > 0.05:
                    tangent = np.array([-to_obs[1], to_obs[0]]) / dist
                    to_goal_dir = to_goal / (dist_to_goal + EPS)
                    if np.dot(tangent, to_goal_dir) < 0:
                        tangent = -tangent

                    is_center = np.linalg.norm(c) < 0.01
                    circ_mult = 2.0 if is_center else 1.0
                    circ_strength = circ_mult / (margin + 0.02)**2
                    v[k] += avoidance_scale * K_CIRC * circ_strength * tangent

        # 3. Robot-robot repulsion
        for j in range(n):
            if j == k:
                continue
            diff = pos - state[j]
            dist = np.linalg.norm(diff)
            if dist < EPS:
                continue
            margin = dist - 2*r
            if margin < 0.2:
                strength = 1.0 / (margin + 0.015)**2
                v[k] += avoidance_scale * K_PAIR * strength * (diff / dist)

        # 4. Boundary repulsion (only when NOT close to goal at boundary)
        dist_to_center = np.linalg.norm(pos)
        goal_at_boundary = np.linalg.norm(goal) > 0.95
        if dist_to_center > EPS and not (goal_at_boundary and dist_to_goal < 0.1):
            margin = 1.0 - dist_to_center
            if margin < 0.1:
                strength = 1.0 / (margin + 0.01)**2
                v[k] += avoidance_scale * K_BND * strength * (-pos / dist_to_center)

    return v
