import equinox as eqx
import jax
import jax.numpy as jnp


class MppiCemSolver(eqx.Module):
    x_goal: jax.Array
    control_limits: jax.Array
    Q: jax.Array
    Qf: jax.Array
    R: jax.Array
    obstacle_centers: jax.Array
    obstacle_radii: jax.Array

    dt: float
    T: int
    num_samples: int
    num_elite: int
    num_iter: int
    kappa: float
    L: float
    v_lim: tuple
    delta_lim: tuple
    safety_margin: float
    w_barrier: float # may or may not use in obstacle_cost
    w_collision: float # may or may not use in obstacle_cost
    state_dim: int
    control_dim: int

    def __init__(
        self,
        x_goal,
        dt=0.1,
        T=100,
        num_samples=1000,
        num_iter=30,
        num_elite=10,
        kappa=5.0,
        L=2.5,
        v_lim=(0.0, 2.0),
        delta_lim=(-0.4, 0.4),
        acc_lim=(-1.0, 1.0),
        delta_dot_lim=(-1.0, 1.0),
        obstacles=(((2.0, 6.0), 1.0),),
        safety_margin=0.1,
        Q  = jnp.diag(jnp.array([5.0, 5.0, 0.0, 0.1, 0.1])),
        Qf = jnp.diag(jnp.array([2000.0, 2000.0, 0.0, 100.0, 1.0])),
        R  = jnp.diag(jnp.array([0.1, 2.0])),
        w_barrier=500, # these are costs that might be helpful to use in obstacle_cost. Possible to just use one or the other
        w_collision=1e5,
    ):
        state_dim = 5
        control_dim = 2

        centers = [jnp.asarray(center, dtype=float) for center, _ in obstacles]
        radii = [radius for _, radius in obstacles]

        # Keep empty-obstacle inputs valid and shape-stable.
        obstacle_centers = (
            jnp.stack(centers)
            if centers
            else jnp.zeros((0, 2), dtype=float)
        )
        obstacle_radii = jnp.asarray(radii, dtype=float)

        object.__setattr__(self, "x_goal", jnp.asarray(x_goal, dtype=float))
        object.__setattr__(
            self,
            "control_limits",
            jnp.asarray(
                [
                    [acc_lim[0], acc_lim[1]],
                    [delta_dot_lim[0], delta_dot_lim[1]],
                ],
                dtype=float,
            ),
        )
        object.__setattr__(self, "state_dim", state_dim)
        object.__setattr__(self, "control_dim", control_dim)
        
        object.__setattr__(
            self, "Q", jnp.eye(state_dim) if Q is None else jnp.asarray(Q)
        )
        object.__setattr__(
            self, "Qf", jnp.eye(state_dim) if Qf is None else jnp.asarray(Qf)
        )
        object.__setattr__(
            self, "R", jnp.eye(control_dim) if R is None else jnp.asarray(R)
        )
        object.__setattr__(self, "obstacle_centers", obstacle_centers)
        object.__setattr__(self, "obstacle_radii", obstacle_radii)

        object.__setattr__(self, "dt", dt)
        object.__setattr__(self, "T", T)
        object.__setattr__(self, "num_samples", num_samples)
        object.__setattr__(self, "num_elite", num_elite)
        object.__setattr__(self, "num_iter", num_iter)
        object.__setattr__(self, "kappa", kappa)
        object.__setattr__(self, "L", L)
        object.__setattr__(self, "v_lim", v_lim)
        object.__setattr__(self, "delta_lim", delta_lim)
        object.__setattr__(self, "safety_margin", safety_margin)
        object.__setattr__(
            self, "w_barrier", 0.1 if w_barrier is None else w_barrier
        )
        object.__setattr__(
            self, "w_collision", 10.0 if w_collision is None else w_collision
        )

    def dynamics_step(self, state, control):
        """ return x_k+1 given x_k, u_k"""
        state = state + self.dt*jnp.array([state[3]*jnp.cos(state[2]),
                                            state[3]*jnp.sin(state[2]),
                                            state[3]*jnp.tan(state[4])/self.L,
                                            control[0],
                                            control[1]])
        state = state.at[3].set(jnp.clip(state[3], self.v_lim[0], self.v_lim[1]))
        state = state.at[4].set(jnp.clip(state[4], self.delta_lim[0], self.delta_lim[1]))

        return state

    @eqx.filter_jit
    def trajectory_rollout(self, x0, controls):
        """Roll out controls with shape (T, 2); return states with shape (T+1, 5)."""

        final_state, states = jax.lax.scan(
            lambda state, control: (self.dynamics_step(state, control), state),
            x0,
            controls,
        )

        return jnp.concatenate([states, final_state[None]], axis=0)

    def obstacle_cost(self, state):
        if self.obstacle_centers is None:
            return 0.0

        pos = state[:2]

        d = jnp.linalg.norm(pos - self.obstacle_centers, axis=1) - self.obstacle_radii

        collision = jnp.sum(jnp.where(d < 0.0, 1.0 - d, 0.0))

        barrier = jnp.sum(jnp.clip(1.0 - d / self.safety_margin, 0.0, 1.0))
        cost = self.w_collision * collision + self.w_barrier * barrier

        return cost

    @eqx.filter_jit
    def cost(self, states, controls):
        """Cost for states shaped (T+1, 5) and controls shaped (T, 2)."""
        quadcost = lambda x, u, Q, R: x.T@Q@x + u.T@R@u

        J = (states[-1] - self.x_goal)@self.Qf@(states[-1] - self.x_goal) + jnp.sum(jax.vmap(quadcost, in_axes=(0, 0, None, None))(states[:-1] - self.x_goal, controls, self.Q, self.R))
        obs = jnp.sum(jax.vmap(self.obstacle_cost)(states))

        cost = J + obs
        return cost


    def solve_mppi(self, x0, key):
        """MPPI; returns (states, controls). Pass in a JAX key for randomization."""
        sigma = jnp.array([0.3, 0.3])

        controls = jnp.zeros((self.T, self.control_dim))
        for k in range(self.num_iter):
            key, subkey = jax.random.split(key)
            eps = jax.random.normal(subkey, (self.num_samples, self.T, self.control_dim))
            U_samples = jnp.clip(controls + sigma * eps,
                     self.control_limits[:, 0], self.control_limits[:, 1])
            samples = jax.vmap(self.trajectory_rollout, in_axes=(None, 0))(x0, U_samples)
            costs = jax.vmap(self.cost)(samples, U_samples)

            w = jax.nn.softmax(-costs/self.kappa)

            controls = jnp.sum(w[:, None, None] * U_samples, axis=0)
        
        states = self.trajectory_rollout(x0, controls)

        return states, controls

    def solve_cem(self, x0, key):
        """CEM; returns (states, controls). Pass in a JAX key for randomization."""
        sigma = jnp.array([0.3, 0.3])
        mu = jnp.zeros((self.T, self.control_dim))

        for k in range(self.num_iter):
            key, subkey = jax.random.split(key)
            eps = jax.random.normal(subkey, (self.num_samples, self.T, self.control_dim))
            U_samples = jnp.clip(mu + sigma * eps,
                     self.control_limits[:, 0], self.control_limits[:, 1])
            samples = jax.vmap(self.trajectory_rollout, in_axes=(None, 0))(x0, U_samples)
            costs = jax.vmap(self.cost)(samples, U_samples)

            elite_indices = jnp.argsort(costs)[:self.num_elite]
            U_elite = U_samples[elite_indices]

            mu = jnp.mean(U_elite, axis=0)
            sigma = jnp.std(U_elite, axis=0)

        states = self.trajectory_rollout(x0, mu)

        return states, mu