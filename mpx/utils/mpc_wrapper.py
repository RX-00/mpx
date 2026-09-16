import jax
import jax.numpy as jnp
from functools import partial
import numpy as np
from mpx.config.gait_presets import GO2_CONTACT_ORDER, get_go2_gait_phase
import mpx.utils.mpc_utils as mpc_utils
import mpx.utils.models as mpc_dyn_model
import mpx.utils.objectives as mpc_objectives
import mujoco
from mujoco import mjx
import mpx.primal_dual_ilqr.primal_dual_ilqr.optimizers as optimizers
from mujoco.mjx._src.dataclasses import PyTreeNode 
# Try to import torch for dlpack conversion, but continue if torch is not available
from timeit import default_timer as timer


def _maybe_apply_go2_sysid_joint_dynamics(
    model: mujoco.MjModel,
    *,
    use_go2_sysid: bool = True,
) -> None:
    """Apply the repo-local Go2 sysID patch when available.

    MPX is also usable as a standalone dependency, so keep this import lazy and
    optional instead of introducing a hard package dependency at import time.
    """
    if not use_go2_sysid:
        return

    try:
        from mpc_rl.envs.go2_sysid import (
            apply_go2_sysid_joint_dynamics,
            looks_like_go2_model,
        )
    except ImportError:
        return

    if looks_like_go2_model(model):
        apply_go2_sysid_joint_dynamics(model)


def _yaw_from_quat_wxyz(quat):
    return np.arctan2(
        2 * (quat[0] * quat[3] + quat[1] * quat[2]),
        1 - 2 * (quat[2] * quat[2] + quat[3] * quat[3]),
    )


def _resolve_gait_parameters(
    config,
    *,
    gait=None,
    initial_phase=None,
    duty_factor=None,
    step_frequency_hz=None,
    step_height_m=None,
):
    """Resolve and validate controller-owned gait parameters."""
    if gait is not None and initial_phase is not None:
        raise ValueError("Specify either gait or initial_phase, not both")

    if gait is not None:
        contact_order = tuple(config.contact_frame)
        if contact_order != GO2_CONTACT_ORDER:
            raise ValueError(
                "Named Go2 gait presets require contact order "
                f"{list(GO2_CONTACT_ORDER)}, got {list(contact_order)}"
            )
        phase_source = get_go2_gait_phase(gait)
        gait_name = gait
    elif initial_phase is not None:
        phase_source = initial_phase
        gait_name = "custom"
    else:
        phase_source = config.timer_t
        gait_name = "config_default"

    phase = np.asarray(phase_source, dtype=float)
    expected_shape = (int(config.n_contact),)
    if phase.shape != expected_shape:
        raise ValueError(
            f"initial_phase must have shape {expected_shape}, got {phase.shape}"
        )
    if not np.all(np.isfinite(phase)):
        raise ValueError("initial_phase must contain only finite values")
    if np.any(phase < 0.0) or np.any(phase >= 1.0):
        raise ValueError("initial_phase values must be in the normalized range [0, 1)")

    resolved_duty_factor = float(
        config.duty_factor if duty_factor is None else duty_factor
    )
    resolved_step_frequency_hz = float(
        config.step_freq if step_frequency_hz is None else step_frequency_hz
    )
    resolved_step_height_m = float(
        config.step_height if step_height_m is None else step_height_m
    )

    if not np.isfinite(resolved_duty_factor) or not (
        0.0 < resolved_duty_factor <= 1.0
    ):
        raise ValueError("duty_factor must be finite and satisfy 0 < value <= 1")
    if not np.isfinite(resolved_step_frequency_hz) or (
        resolved_step_frequency_hz <= 0.0
    ):
        raise ValueError("step_frequency_hz must be finite and positive")
    if not np.isfinite(resolved_step_height_m) or resolved_step_height_m < 0.0:
        raise ValueError("step_height_m must be finite and non-negative")

    return (
        gait_name,
        jnp.asarray(phase),
        resolved_duty_factor,
        resolved_step_frequency_hz,
        resolved_step_height_m,
    )


# MJX style class to store all the data needed for the MPC controller   
class mpx_data(PyTreeNode):

    dt : float # Time step for the simulation
    duty_factor: float # Duty factor for the gait cycle
    step_freq: float # Step frequency for the gait cycle
    step_height: float # Step height for the gait cycle
    contact_time: jnp.ndarray # timer state for each foot in the gait cycle
    liftoff: jnp.ndarray # Liftoff position for each foot in the gait cycle
    X0: jnp.ndarray  # Initial state trajectory for the MPC controller
    U0: jnp.ndarray # Initial control input trajectory for the MPC controller
    V0: jnp.ndarray # Initial lagrangian for the MPC controller
    W : jnp.ndarray # Weight matrix for the MPC controller
    grf: jnp.ndarray
class BatchedMPCControllerWrapper:
    def __init__(
        self,
        config,
        n_env,
        limited_memory=False,
        use_go2_sysid=True,
        *,
        gait=None,
        initial_phase=None,
        duty_factor=None,
        step_frequency_hz=None,
        step_height_m=None,
        enable_planned_contact_diagnostics=False,
    ):
        """
        Initializes the MPC controller wrapper.

        Args:
            config: Configuration object containing MPC and gait parameters.
            mpc_frequency: Frequency (Hz) at which MPC updates occur.
        """
        jax.config.update("jax_compilation_cache_dir", "./jax_cache")
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

        if any(
            value is not None
            for value in (
                gait,
                initial_phase,
                duty_factor,
                step_frequency_hz,
                step_height_m,
            )
        ) or enable_planned_contact_diagnostics:
            raise NotImplementedError(
                "BatchedMPCControllerWrapper does not support gait overrides or "
                "planned-contact diagnostics; use MPCControllerWrapper for the "
                "instance-owned gait API"
            )

        (
            self.gait_name,
            self.initial_phase,
            self.duty_factor,
            self.step_freq,
            self.step_height,
        ) = _resolve_gait_parameters(config)

        self.n_env = n_env
        model = mujoco.MjModel.from_xml_path(config.model_path)
        _maybe_apply_go2_sysid_joint_dynamics(
            model,
            use_go2_sysid=use_go2_sysid,
        )
        data = mujoco.MjData(model)
        mujoco.mj_fwdPosition(model, data)
        robot_mass = data.qM[0]
        mjx_model = mjx.put_model(model)
        self.config = config
        self.mpc_frequency = config.mpc_frequency
        self.shift = int(1 / (config.dt * config.mpc_frequency))
        # Timer and liftoff states for the reference generator.
        self.q0 = config.q0.copy()          # Initial joint configuration

        if config.grf_as_state:
            self.initial_state = jnp.concatenate([config.p0, config.quat0,config.q0, jnp.zeros(6+config.n_joints),config.p_legs0,jnp.zeros(3*config.n_contact)])
        else:
            self.initial_state = jnp.concatenate([config.p0, config.quat0,config.q0, jnp.zeros(6+config.n_joints),config.p_legs0])
        # Get contact and body IDs from configuration
        self.contact_id = []
        for name in config.contact_frame:
            self.contact_id.append(mjx.name2id(mjx_model,mujoco.mjtObj.mjOBJ_GEOM,name))
        self.body_id = []
        for name in config.body_name:
            self.body_id.append(mjx.name2id(mjx_model,mujoco.mjtObj.mjOBJ_BODY,name))
        # Define cost, hessian approximation, and dynamics functions for MPC.
        cost = partial(config.cost,
                            config.n_joints, config.n_contact, config.N)
        hessian_approx = partial(config.hessian_approx,
                            config.n_joints, config.n_contact)
        dynamics = partial(config.dynamics,
                                model, mjx_model, self.contact_id, self.body_id,
                                config.n_joints, config.dt)

        self.work = partial(optimizers.mpc, cost, dynamics, hessian_approx, limited_memory)

        self.reference_generator = partial(mpc_utils.reference_generator,
            config.use_terrain_estimation ,config.N, config.dt, config.n_joints, config.n_contact, robot_mass, foot0 = config.p_legs0, q0 = config.q0,clearence_speed = 0.2)

        def update_and_extract_helper(U, X, V, x0, X0, U0):
            def safe_update():
                new_U0 = jnp.concatenate([U[self.shift:], jnp.tile(U[-1:], (self.shift, 1))])
                new_X0 = jnp.concatenate([X[self.shift:], jnp.tile(X[-1:], (self.shift, 1))])
                new_V0 = jnp.concatenate([V[self.shift:], jnp.tile(V[-1:], (self.shift, 1))])
                tau = U[0, :config.n_joints]
                q = X[0, 7:config.n_joints + 7]
                dq = X[1, 13 + config.n_joints:2 * config.n_joints + 13]
                return new_U0, new_X0, new_V0,tau,q ,dq
            def unsafe_update():
                new_U0 = jnp.tile(self.config.u_ref, (self.config.N, 1))
                new_X0 = jnp.tile(x0, (self.config.N + 1, 1))
                new_V0 = jnp.zeros((self.config.N + 1, self.config.n ))
                tau = U0[1, :config.n_joints]
                q = X0[1, 7:config.n_joints + 7]
                dq = X0[1, 13 + config.n_joints:2 * config.n_joints + 13]
                return new_U0, new_X0, new_V0, tau, q, dq
            return jax.lax.cond(jnp.isnan(U[0,0]),unsafe_update,safe_update)
        
        self.update_and_extract = update_and_extract_helper
    
    def make_data(self):
        return mpx_data(
            dt = self.config.dt,
            duty_factor = self.duty_factor,
            step_freq = self.step_freq,
            step_height = self.step_height,
            contact_time = self.initial_phase.copy(),
            liftoff = jnp.zeros(3*self.config.n_contact),
            X0 = jnp.tile(self.initial_state, (self.config.N + 1, 1)),
            U0 = jnp.tile(self.config.u_ref, (self.config.N, 1)),
            V0 = jnp.zeros((self.config.N + 1, self.config.n)),
            W = self.config.W,
            grf = jnp.zeros(3*self.config.n_contact)
        )
    
    def run(self,data, x0, input):
        """
        Runs one MPC update using the current state, input, and foot positions.

        Args:
            config: Configuration object containing MPC solver and reference generator.
            data: mpx_data object containing the current state of the MPC controller.
            x0: Current system state vector.
            input: Input
            foot_op: Flattened current foot positions vector.

        Returns:
            A tuple (X, U, V) representing the computed state trajectory, control sequence,
            and auxiliary variable trajectory.
        """

        # Update the timer state for the gait reference.
        _ , contact_time = mpc_utils.timer_run(data.duty_factor,data.step_freq,data.contact_time,1/self.mpc_frequency)

        contact = jnp.zeros(self.config.n_contact)

        # Generate reference trajectory and additional MPC parameters.
        reference, parameter, liftoff = self.reference_generator(
            duty_factor = data.duty_factor,
            step_freq = data.step_freq,
            step_height = data.step_height,
            t_timer = data.contact_time,
            x = x0,
            foot = x0[13+2*self.config.n_joints:13+2*self.config.n_joints + 3*self.config.n_contact],
            input = input,
            liftoff = data.liftoff,
            contact = contact,
        )

        # Execute the MPC optimization (work function).
        X, U, V = self.work(
            reference,
            parameter,
            data.W,
            x0,
            data.X0,
            data.U0,
            data.V0
            )

        U0, X0, V0, tau, _, _ = self.update_and_extract(U, X, V, x0, data.X0, data.U0)

        # Warm-start for the next call: shift trajectories forward.
        data = data.replace(X0 = X0,
                            U0 = U0,
                            V0 = V0,
                            contact_time = contact_time,
                            liftoff = liftoff,
                            grf = X0[0,13 + 2*self.config.n_joints + 3*self.config.n_contact:13 + 2*self.config.n_joints + 6*self.config.n_contact])

        return data, tau

    def reset(self,data,qpos,qvel,foot):
        """
        Resets the MPC controller state."
        """
        contact_time = self.initial_phase.copy()
        liftoff = foot
        if self.config.grf_as_state:
            initial_state = jnp.concatenate([qpos,qvel,foot,jnp.zeros(3*self.config.n_contact)])
        else:
            initial_state = jnp.concatenate([qpos,qvel,foot])
        U0 = jnp.tile(self.config.u_ref, (self.config.N, 1))
        X0 = jnp.tile(initial_state, (self.config.N + 1, 1))
        V0 = jnp.zeros((self.config.N + 1, self.config.n))
        grf = jnp.zeros(3*self.config.n_contact)
        data = data.replace(U0=U0,
                     X0=X0,
                     V0=V0,
                     contact_time=contact_time,
                     liftoff=liftoff,
                     grf = grf)
        return data

class MPCControllerWrapper:
    def __init__(
        self,
        config,
        limited_memory=False,
        use_go2_sysid=True,
        *,
        gait=None,
        initial_phase=None,
        duty_factor=None,
        step_frequency_hz=None,
        step_height_m=None,
        enable_planned_contact_diagnostics=False,
    ):
        """
        Initializes the MPC controller wrapper.

        Args:
            config: Configuration object containing MPC and gait parameters.
            mpc_frequency: Frequency (Hz) at which MPC updates occur.
        """
        jax.config.update("jax_compilation_cache_dir", "./jax_cache")
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

        if getattr(config, "reference", None) is mpc_utils.reference_barell_roll:
            config.validate_go2_model()
        (
            self.gait_name,
            self.initial_phase,
            self.duty_factor,
            self.step_freq,
            self.step_height,
        ) = _resolve_gait_parameters(
            config,
            gait=gait,
            initial_phase=initial_phase,
            duty_factor=duty_factor,
            step_frequency_hz=step_frequency_hz,
            step_height_m=step_height_m,
        )
        # The trajectory generator may smoothly vary these during a command
        # ramp.  Keep the requested values so reset() starts every rollout
        # from the same gait definition.
        self._bound_implementation = (
            gait in ("bound_hind_first", "bound_front_first")
            or config.dynamics is mpc_dyn_model.quadruped_wb_dynamics_bound
        )
        self._configured_duty_factor = self.duty_factor
        self._configured_step_height = self.step_height
        self.enable_planned_contact_diagnostics = bool(
            enable_planned_contact_diagnostics
        )
        self._last_planned_contact_schedule = None

        self.model = mujoco.MjModel.from_xml_path(config.model_path)
        _maybe_apply_go2_sysid_joint_dynamics(
            self.model,
            use_go2_sysid=use_go2_sysid,
        )
        self.data = mujoco.MjData(self.model)
        mujoco.mj_fwdPosition(self.model, self.data)
        robot_mass = self.data.qM[0]
        mjx_model = mjx.put_model(self.model)
        self.config = config
        self.mpc_frequency = config.mpc_frequency
        self.shift = int(1 / (config.dt * config.mpc_frequency))

        # Timer and liftoff states for the reference generator.
        self.foot0 = config.p_legs0.copy()  # Initial foot positions (could be adjusted if needed)
        self.q0 = config.q0.copy()          # Initial joint configuration

        if self.config.grf_as_state:
            self.initial_state = jnp.concatenate([config.p0, config.quat0,config.q0, jnp.zeros(6+config.n_joints),config.p_legs0,jnp.zeros(3*config.n_contact)])
        else:
            self.initial_state = jnp.concatenate([config.p0, config.quat0,config.q0, jnp.zeros(6+config.n_joints),config.p_legs0])

        # Get contact and body IDs from configuration
        self.contact_id = []
        for name in config.contact_frame:
            self.contact_id.append(mjx.name2id(mjx_model,mujoco.mjtObj.mjOBJ_GEOM,name))
        self.body_id = []
        for name in config.body_name:
            self.body_id.append(mjx.name2id(mjx_model,mujoco.mjtObj.mjOBJ_BODY,name))
        # Trajectory warm-start variables (used between MPC calls)
        self.U0 = jnp.tile(config.u_ref, (config.N, 1))
        self.X0 = jnp.tile(self.initial_state, (config.N + 1, 1))
        self.V0 = jnp.zeros((config.N + 1, config.n))

        # Define cost, hessian approximation, and dynamics functions for MPC.
        self.cost = partial(config.cost,config.n_joints, config.n_contact, config.N)
        hessian_approx = partial(config.hessian_approx,config.n_joints, config.n_contact)
        dynamics = config.dynamics
        if self._bound_implementation and dynamics is mpc_dyn_model.quadruped_wb_dynamics:
            dynamics = mpc_dyn_model.quadruped_wb_dynamics_bound
        self.dynamics = partial(dynamics,
                                self.model, mjx_model, self.contact_id, self.body_id,
                                config.n_joints, config.dt)

        work = partial(optimizers.mpc, self.cost, self.dynamics, hessian_approx, limited_memory)

        reference_function = (
            mpc_utils.reference_generator_bound
            if self._bound_implementation else mpc_utils.reference_generator
        )
        reference_generator = partial(reference_function,
            config.use_terrain_estimation ,config.N, config.dt, config.n_joints, config.n_contact, robot_mass,foot0 = config.p_legs0, q0 = config.q0)

        self._solve = jax.jit(work)
        self._ref_gen = jax.jit(reference_generator)
        self._timer_run = jax.jit(mpc_utils.timer_run)


        self.contact_time = self.initial_phase.copy()
        self.liftoff = config.p_legs0.copy()

        self.tau = jnp.zeros(config.n_joints)
        self.q = jnp.zeros(config.n_joints)
        self.dq = jnp.zeros(config.n_joints)

        @partial(jax.jit, static_argnums=(0,1))
        def update_and_extract_helper(n_joints,shift,U, X, V, x0, X0, U0):
            def safe_update():
                new_U0 = jnp.concatenate([U[shift:], jnp.tile(U[-1:], (shift, 1))])
                new_X0 = jnp.concatenate([X[shift:], jnp.tile(X[-1:], (shift, 1))])
                new_V0 = jnp.concatenate([V[shift:], jnp.tile(V[-1:], (shift, 1))])
                tau = U[0, :n_joints]
                # X[0] is constrained to x0, not a future position reference.
                # Use the authoritative measured state so a bad equality solve
                # cannot create an arbitrarily large environment action.
                q = x0[7:n_joints + 7] if self._bound_implementation else X[0, 7:n_joints + 7]
                dq = X[1, 13 + n_joints:2 * n_joints + 13]
                return new_U0, new_X0, new_V0,tau,q ,dq
            def unsafe_update():
                new_U0 = jnp.tile(self.config.u_ref, (self.config.N, 1))
                new_X0 = jnp.tile(x0, (self.config.N + 1, 1))
                new_V0 = jnp.zeros((self.config.N + 1, self.config.n ))
                tau = U0[1, :n_joints]
                q = x0[7:n_joints + 7] if self._bound_implementation else X0[1, 7:n_joints + 7]
                dq = X0[1, 13 + n_joints:2 * n_joints + 13]
                return new_U0, new_X0, new_V0, tau, q, dq

            if not self._bound_implementation:
                return jax.lax.cond(jnp.isnan(U[0,0]),unsafe_update,safe_update)
            solution_finite = (
                jnp.all(jnp.isfinite(U))
                & jnp.all(jnp.isfinite(X))
                & jnp.all(jnp.isfinite(V))
            )
            initial_state_consistent = jnp.max(jnp.abs(X[0] - x0)) <= 0.1
            first_torque_plausible = jnp.max(jnp.abs(U[0, :n_joints])) <= (
                4.0 * self.config.max_torque
            )
            solution_usable = (
                solution_finite
                & initial_state_consistent
                & first_torque_plausible
            )
            return jax.lax.cond(solution_usable,safe_update,unsafe_update)
        update_and_extract = partial(update_and_extract_helper,self.config.n_joints,self.shift)
        self.update_and_extract = jax.jit(update_and_extract)

        self.robot_height = config.initial_height
        self.tau0 = np.zeros(config.n_joints)
        self.start_time = 0
        self.contact = np.zeros(config.n_contact)
        # self.obstacle_timer = 0
        self.clearence_speed = 0.4 #* jnp.ones(config.n_contact)
        self.p_collision = np.zeros(3*config.n_contact)
        self.collision = [0,0,0,0]
        self.collision_cycle = np.zeros(config.n_contact)
        self.position_ref_xy = np.array(config.p0[:2], dtype=float)
        self.yaw_ref = float(_yaw_from_quat_wxyz(config.quat0))
        self.last_offline_diagnostics = None
        self.last_barrel_roll_diagnostics = None
        self._barrel_roll_phase_index = None

        if getattr(config, "reference", None) is mpc_utils.reference_barell_roll:
            reference, parameter = config.reference(
                config.N + 1,
                config.dt,
                config.n_joints,
                config.n_contact,
                config.p_legs0,
                config.q0,
            )
            self._barrel_roll_reference = jnp.asarray(reference)
            self._barrel_roll_parameter = jnp.asarray(parameter)

            def barrel_roll_model_evaluator(reference, parameter, x0, X, U):
                cost = partial(self.cost, self.config.W, reference)
                dynamics = partial(self.dynamics, parameter=parameter)
                return optimizers.model_evaluator_helper(cost, dynamics, x0, X, U)

            self._barrel_roll_model_evaluator = jax.jit(barrel_roll_model_evaluator)

    @property
    def gait_parameters(self):
        """Return a copy of the effective instance-owned gait parameters."""
        return {
            "gait_name": self.gait_name,
            "initial_phase": np.asarray(self.initial_phase).copy(),
            "duty_factor": self.duty_factor,
            "step_frequency_hz": self.step_freq,
            "step_height_m": self.step_height,
        }

    @property
    def planned_contact_schedule(self):
        """Return the exact contact schedule passed to the most recent solve."""
        if not self.enable_planned_contact_diagnostics:
            raise RuntimeError(
                "Planned-contact diagnostics are disabled; construct the controller "
                "with enable_planned_contact_diagnostics=True"
            )
        if self._last_planned_contact_schedule is None:
            return None
        return self._last_planned_contact_schedule.copy()

    def run(self, qpos, qvel, input, contact):
        """
        Runs one MPC update using the current state positions, velocities, input, and contact information.

        Args:
            qpos: Generalized position.
            qvel: Generalized velocity.
            input: Control input vector.
            contact: Contact state vector.

        Returns:
            A tuple (tau, q, dq) representing the computed joint torques, joint positions, and joint velocities.
        """
        self.contact = contact.copy()
        #get forward kinematics for foot position

        self.data.qpos = qpos

        mujoco.mj_kinematics(self.model, self.data)
        foot_op = np.array([self.data.geom_xpos[self.contact_id[i]] for i in range(self.config.n_contact)]).flatten()
        #set initial state
        input = np.array(input, dtype=float, copy=True)
        input[6] = self.robot_height
        input_ref = np.concatenate([input, self.position_ref_xy])

        if self.config.grf_as_state:
            x0 = jnp.concatenate([qpos, qvel,foot_op,jnp.zeros(3*self.config.n_contact)])
        else:
            x0 = jnp.concatenate([qpos, qvel,foot_op])

        
        contact = jnp.array(contact)

        # Update the timer state for the gait reference.
        des_contact , self.contact_time = self._timer_run(self.duty_factor,self.step_freq,self.contact_time,1/self.mpc_frequency)        
        input = jnp.array(input_ref)
        # Generate reference trajectory and additional MPC parameters.
        reference, parameter, self.liftoff = self._ref_gen(
            duty_factor = self.duty_factor,
            step_freq = self.step_freq,
            step_height = self.step_height,
            t_timer = self.contact_time.copy(),
            x = x0,
            foot = foot_op,
            input = input,
            liftoff = self.liftoff,
            contact = contact,
            clearence_speed = self.clearence_speed
        )
        if self.enable_planned_contact_diagnostics:
            self._last_planned_contact_schedule = np.asarray(
                parameter, dtype=np.int8
            ).copy()
        ref_lin_vel_xy = np.array([
            np.cos(self.yaw_ref) * input_ref[0] - np.sin(self.yaw_ref) * input_ref[1],
            np.sin(self.yaw_ref) * input_ref[0] + np.cos(self.yaw_ref) * input_ref[1],
        ])
        self.position_ref_xy = self.position_ref_xy + ref_lin_vel_xy / self.mpc_frequency
        self.yaw_ref = self.yaw_ref + input_ref[5] / self.mpc_frequency

        # Execute the MPC optimization.
        X, U, V = self._solve(
            reference,
            parameter,
            self.config.W,
            x0,
            self.X0,
            self.U0,
            self.V0
            )

        # # Warm-start for the next call: shift trajectories forward.

        self.U0, self.X0, self.V0, tau_temp, q_temp, dq_temp = self.update_and_extract(U, X, V, x0, self.X0, self.U0)

        # TO DO change to values from config
        tau = np.clip(np.array(tau_temp),self.config.min_torque,self.config.max_torque)
        q = np.array(q_temp)
        dq = np.array(dq_temp)

        return tau, q, dq 

    def reset(self,qpos,qvel):
        """
        Resets the MPC controller state."
        """
        self.data.qpos = qpos
        if self._bound_implementation:
            self.duty_factor = self._configured_duty_factor
            self.step_height = self._configured_step_height
        # self.data.qvel = qvel
        mujoco.mj_kinematics(self.model, self.data)
        foot_op = np.array([self.data.geom_xpos[self.contact_id[i]] for i in range(self.config.n_contact)])
        if self.config.grf_as_state:
            x0 = jnp.concatenate([qpos, qvel,foot_op.flatten(),jnp.zeros(3*self.config.n_contact)])
        else:
            x0 = jnp.concatenate([qpos, qvel,foot_op.flatten()])
        self.contact_time = self.initial_phase.copy()
        self._last_planned_contact_schedule = None
        self.liftoff = foot_op.flatten()
        self.U0 = jnp.tile(self.config.u_ref, (self.config.N, 1))
        self.X0 = jnp.tile(x0, (self.config.N + 1, 1))
        self.V0 = jnp.zeros((self.config.N + 1, self.config.n))
        self.position_ref_xy = np.array(qpos[:2], dtype=float)
        self.yaw_ref = float(_yaw_from_quat_wxyz(qpos[3:7]))
        self._barrel_roll_phase_index = None
        self.last_barrel_roll_diagnostics = None
        print("MPC Controller Reset")
        return

    @staticmethod
    def _shift_and_pad(trajectory, shift):
        """Shift a fixed-size trajectory and repeat its terminal row."""
        if shift <= 0:
            return trajectory
        return jnp.concatenate(
            [trajectory[shift:], jnp.tile(trajectory[-1:], (shift, 1))],
            axis=0,
        )

    def run_barrel_roll(
        self, qpos, qvel, elapsed_time, *, iterations=1, replan=True
    ):
        """Run one phase-aware MPC update for the fixed barrel-roll schedule.

        The returned control, joint-position, and joint-velocity segments cover
        one 50 Hz control interval.  Unlike :meth:`run`, this method never calls
        the generic gait reference generator.
        """
        if not hasattr(self, "_barrel_roll_reference"):
            raise ValueError("run_barrel_roll requires the barrel-roll config")
        if not np.isfinite(elapsed_time):
            raise ValueError("elapsed_time must be finite")
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if not isinstance(replan, (bool, np.bool_)):
            raise ValueError("replan must be boolean")
        if self._barrel_roll_phase_index is None and not replan:
            raise ValueError("the first barrel-roll update must replan")

        qpos = np.asarray(qpos, dtype=float)
        qvel = np.asarray(qvel, dtype=float)
        if qpos.shape != (self.model.nq,) or qvel.shape != (self.model.nv,):
            raise ValueError(
                "measured state shape mismatch: "
                f"expected qpos/qvel {(self.model.nq, self.model.nv)}, "
                f"got {(qpos.shape, qvel.shape)}"
            )
        if not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
            raise ValueError("measured state must be finite")

        requested_phase_index = int(round(float(elapsed_time) / self.config.dt))
        requested_aligned_time = requested_phase_index * self.config.dt
        if not np.isclose(float(elapsed_time), requested_aligned_time, atol=1e-9):
            raise ValueError(
                f"elapsed_time must align with the {self.config.dt}s MPC grid"
            )
        phase_index = int(np.clip(requested_phase_index, 0, self.config.N))
        aligned_time = phase_index * self.config.dt
        if (
            self._barrel_roll_phase_index is not None
            and phase_index < self._barrel_roll_phase_index
        ):
            raise ValueError("barrel-roll phase cannot move backwards; call reset first")

        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_kinematics(self.model, self.data)
        foot_position = np.asarray(
            [self.data.geom_xpos[contact_id] for contact_id in self.contact_id]
        ).reshape(-1)
        x0_parts = [qpos, qvel, foot_position]
        if self.config.grf_as_state:
            x0_parts.append(np.zeros(3 * self.config.n_contact))
        x0 = jnp.asarray(np.concatenate(x0_parts))

        reference = self._shift_and_pad(self._barrel_roll_reference, phase_index)
        parameter = self._shift_and_pad(self._barrel_roll_parameter, phase_index)

        if self._barrel_roll_phase_index is None:
            # Keep the measured feet/GRFs from reset, but seed the body and joint
            # portion with the phase-aligned maneuver reference.
            reference_state_width = 13 + self.config.n_joints
            self.X0 = self.X0.at[:, :reference_state_width].set(
                reference[:, :reference_state_width]
            )
            warm_start_shift = 0
        else:
            warm_start_shift = phase_index - self._barrel_roll_phase_index
            self.X0 = self._shift_and_pad(self.X0, warm_start_shift)
            self.U0 = self._shift_and_pad(self.U0, warm_start_shift)
            self.V0 = self._shift_and_pad(self.V0, warm_start_shift)

        solve_started = timer()
        X, U, V = self.X0, self.U0, self.V0
        last_objective_norm_sq = np.inf
        objective = None
        constraint = None
        iterations_run = 0
        if replan:
            for _ in range(iterations):
                X, U, V = self._solve(
                    reference,
                    parameter,
                    self.config.W,
                    x0,
                    X,
                    U,
                    V,
                )
                X.block_until_ready()
                objective, constraint = self._barrel_roll_model_evaluator(
                    reference, parameter, x0, X, U
                )
                constraint.block_until_ready()
                iterations_run += 1
                objective_norm_sq = float(np.asarray(objective) ** 2)
                constraint_norm_sq = float(np.sum(np.asarray(constraint) ** 2))
                if (
                    last_objective_norm_sq - objective_norm_sq < 1e-3
                    and constraint_norm_sq < 1e-5
                ):
                    break
                last_objective_norm_sq = objective_norm_sq
        else:
            objective, constraint = self._barrel_roll_model_evaluator(
                reference, parameter, x0, X, U
            )
            constraint.block_until_ready()

        assert objective is not None and constraint is not None

        self.X0, self.U0, self.V0 = X, U, V
        self._barrel_roll_phase_index = phase_index
        segment_nodes = self.shift
        X_np = np.asarray(X)
        U_np = np.asarray(U)
        objective_np = np.asarray(objective)
        constraint_np = np.asarray(constraint)
        finite = bool(
            np.isfinite(X_np).all()
            and np.isfinite(U_np).all()
            and np.isfinite(objective_np).all()
            and np.isfinite(constraint_np).all()
        )
        self.last_barrel_roll_diagnostics = {
            "iterations": iterations_run,
            "iteration_limit": iterations if replan else 0,
            "replanned": bool(replan),
            "phase_index": phase_index,
            "elapsed_time": aligned_time,
            "warm_start_shift": warm_start_shift,
            "final_objective_norm_sq": float(objective_np ** 2),
            "final_constraint_norm_sq": float(np.sum(constraint_np ** 2)),
            "finite": finite,
            "solve_seconds": float(timer() - solve_started),
        }

        return {
            "tau": U_np[:segment_nodes, : self.config.n_joints],
            "q": X_np[1 : segment_nodes + 1, 7 : 7 + self.config.n_joints],
            "dq": X_np[
                1 : segment_nodes + 1,
                13 + self.config.n_joints : 13 + 2 * self.config.n_joints,
            ],
            "X": X_np,
            "U": U_np,
            "reference": np.asarray(reference),
            "parameter": np.asarray(parameter),
            "diagnostics": self.last_barrel_roll_diagnostics.copy(),
        }

    def runOffline(self, qpos, qvel):
        """
        Runs one MPC update using the current state, input, and foot positions.

        Args:
            x0: Current system state vector.
            input: Input
            foot_op: Flattened current foot positions vector.

        Returns:
            A tuple (X, U, V) representing the computed state trajectory, control sequence,
            and auxiliary variable trajectory.
        """
        #compensate for the time delay
        #get forward kinematics for foot position

        self.data.qpos = qpos

        mujoco.mj_kinematics(self.model, self.data)
        foot_op = np.array([self.data.geom_xpos[self.contact_id[i]] for i in range(self.config.n_contact)])
        #set initial state

        x0 = jnp.concatenate([qpos, qvel,foot_op.flatten(),jnp.zeros(3*self.config.n_contact)])



        reference, parameter = self.config.reference(self.config.N + 1,self.config.dt,self.config.n_joints,self.config.n_contact,self.config.p_legs0,self.config.q0)

        reference = jnp.array(reference)
        parameter = jnp.array(parameter)
        # Warm start
        self.X0 = self.X0.at[:,:13+self.config.n_joints].set(reference[:,:13+self.config.n_joints])

        _cost = partial(self.cost,self.config.W,reference)
        _dynamics = partial(self.dynamics,parameter=parameter)
        model_evaluator = partial(optimizers.model_evaluator_helper, _cost, _dynamics,x0)
        jitted_model_evaluator = jax.jit(model_evaluator)

        _exit = False
        max_iter = 100
        last_cost = 1e10
        i = 0
        solve_started = timer()
        output = []
        output.append((self.X0))
        while not _exit:
            start = timer()

            X, U, V = self._solve(
                reference,
                parameter,
                self.config.W,
                x0,
                self.X0,
                self.U0,
                self.V0
                )

            X.block_until_ready()

            self.X0 = X
            self.U0 = U
            self.V0 = V

            output.append((self.X0))

            g, c = jitted_model_evaluator(X,U)

            stop = timer()

            l2_cost = np.sum(g*g)

            if i == 0:
                print("{:<10} {:<20} {:<20} {:<20}".format("Iter", "Cost", "Constraint", "Time Elapsed"))
            print("{:<10d} {:<20.5f} {:<20.5f} {:<20.5f}".format(i, l2_cost, np.sum(c*c), stop-start))
            i += 1

            if i >= max_iter:
                _exit = True
            if last_cost - l2_cost < 1e-3 and np.sum(c*c) < 1e-5:
                _exit = True
            last_cost = l2_cost

        self.last_offline_diagnostics = {
            "iterations": int(i),
            "final_objective_norm_sq": float(l2_cost),
            "final_constraint_norm_sq": float(np.sum(c * c)),
            "finite": bool(
                np.isfinite(np.asarray(self.X0)).all()
                and np.isfinite(np.asarray(self.U0)).all()
            ),
            "elapsed_seconds": float(timer() - solve_started),
        }
        return self.X0, self.U0, reference, output
