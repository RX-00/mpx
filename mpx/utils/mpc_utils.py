import jax
from jax import numpy as jnp
from functools import partial
from mujoco.mjx._src import math
from jax.scipy.spatial.transform import Rotation

def timer_run(duty_factor,step_freq, leg_time, dt):
    # Extract relevant fields
    # Update timer
    leg_time = leg_time + dt * step_freq
    leg_time = jnp.where(leg_time > 1, leg_time - 1, leg_time)
    contact = jnp.where(leg_time < duty_factor, 1, 0)

    return contact, leg_time
def terrain_orientation(liftoff_pos,Ryaw):

    # Calculate the vectors between the legs
    vec_front_back = (liftoff_pos[:3] + liftoff_pos[3:6] - liftoff_pos[6:9] - liftoff_pos[9:12])/2
    # vec_left_right = (liftoff_pos[:3] + liftoff_pos[6:9] - liftoff_pos[3:6] - liftoff_pos[9:12])/2
    #DO NOT ADJUST THE ROLL
    vec_left_right = Ryaw@jnp.array([0,1,0])
    # Compute the normal vector to the plane
    normal_vector = jnp.cross(vec_front_back, vec_left_right)

    # Normalize the vectors
    vec_front_back = vec_front_back / math.norm(vec_front_back)
    vec_left_right = vec_left_right / math.norm(vec_left_right)
    normal_vector = normal_vector / math.norm(normal_vector)

    # Create the rotation matrix
    rotation_matrix = Rotation.from_matrix(jnp.stack([vec_front_back, vec_left_right, normal_vector], axis=1))

    # Convert the rotation matrix to a quaternion
    quat = rotation_matrix.as_quat()

    return jnp.roll(quat,1)

@partial(jax.jit, static_argnums=(0,1,2,3,4,5))
def reference_generator(use_terrain_estimator,N,dt,n_joints,n_contact,mass,foot0,q0,t_timer, x, foot, input, duty_factor, step_freq,step_height,liftoff,contact,clearence_speed):
    p = x[:3]
    quat = x[3:7]
    # q = x[7:7+n_joints]
    dp = x[7+n_joints:10+n_joints]
    # omega = x[10+n_joints:13+n_joints]
    # dq = x[13+n_joints:13+2*n_joints]
    yaw = jnp.arctan2(2*(quat[0]*quat[3] + quat[1]*quat[2]), 1 - 2*(quat[2]*quat[2] + quat[3]*quat[3]))
    Ryaw = jnp.array([[jnp.cos(yaw), -jnp.sin(yaw), 0],[jnp.sin(yaw), jnp.cos(yaw), 0],[0, 0, 1]])
    proprio_height = input[6] + jnp.sum(liftoff[2::3])/n_contact
    position_ref_xy = input[7:9] if input.shape[0] >= 9 else p[:2]
    p = jnp.array([position_ref_xy[0], position_ref_xy[1], proprio_height])
    if use_terrain_estimator:
        quat_ref = jnp.tile(terrain_orientation(liftoff,Ryaw), (N+1, 1))
    else:
        quat_ref = jnp.tile(jnp.array([1, 0, 0, 0]), (N+1, 1))
    q_ref = jnp.tile(q0, (N+1, 1))
    contact_sequence = jnp.zeros(((N+1), n_contact))
    pitch = jnp.arcsin(2 * (quat_ref[0,0] * quat_ref[0,2] - quat_ref[0,3] * quat_ref[0,1]))
    Rpitch = jnp.array([[jnp.cos(pitch), 0, jnp.sin(pitch)], [0, 1, 0], [-jnp.sin(pitch), 0, jnp.cos(pitch)]])
    
    ref_lin_vel = Ryaw@Rpitch@input[:3]
    ref_ang_vel = input[3:6]
    p_ref_x = jnp.arange(N+1) * dt * ref_lin_vel[0] + p[0]
    p_ref_y = jnp.arange(N+1) * dt * ref_lin_vel[1] + p[1]
    p_ref_z = jnp.ones(N+1) * proprio_height
    p_ref = jnp.stack([p_ref_x, p_ref_y, p_ref_z], axis=1)
    dp_ref = jnp.tile(ref_lin_vel, (N+1, 1))
    omega_ref = jnp.tile(ref_ang_vel, (N+1, 1))
    foot_ref = jnp.tile(foot, (N+1, 1))
    foot0_projected = jnp.tile(p, n_contact) + foot0 @ jax.scipy.linalg.block_diag(*([Ryaw] * n_contact)).T
    grf_ref = jnp.zeros((N+1, 3*n_contact))

    #Estimate Early contact
    des_contact, current_timer = timer_run(duty_factor, step_freq, t_timer, dt)
    early_contact = jnp.where(jnp.logical_and(jnp.logical_and(des_contact==0,contact==1),current_timer > 0.5 + 0.5*duty_factor),1,0)    

    def foot_fn(t,carry):

        timer_seq, contact_sequence,new_foot,liftoff_x,liftoff_y,liftoff_z,grf_new = carry

        new_foot_x = new_foot[t-1,::3]
        new_foot_y = new_foot[t-1,1::3]
        new_foot_z = new_foot[t-1,2::3]

        new_contact_sequence, new_t = timer_run(duty_factor, step_freq, timer_seq[t-1,:], dt)

        contact_sequence = contact_sequence.at[t,:].set(new_contact_sequence)
        timer_seq = timer_seq.at[t,:].set(new_t)

        liftoff_x = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_x,liftoff_x)
        liftoff_y = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_y,liftoff_y)
        liftoff_z = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_z,liftoff_z)

        def calc_foothold(direction):
            f1 = 0.5*ref_lin_vel[direction]*duty_factor/step_freq
            f2 = jnp.sqrt(input[6]/9.81)*(dp[direction]-ref_lin_vel[direction])
            f = f1 + f2 + foot0_projected[direction::3]
            return f

        foothold_x = calc_foothold(0)
        foothold_y = calc_foothold(1)

        def cubic_splineXY(current_foot, foothold,initial_velocity,val):
            a0 = current_foot
            a1 = initial_velocity
            a2 = 3*(foothold - current_foot) - 2*initial_velocity
            a3 = initial_velocity - 2*(foothold - current_foot)
            return a0 + a1*val + a2*val**2 + a3*val**3

        def cubic_splineZ(current_foot, foothold, step_height,val):
            
            initial_speed = 0.7

            a = 16*step_height - 8*foothold - 8*current_foot - 2*initial_speed
            b = 5*initial_speed + 14*foothold + 18*current_foot - 32*step_height
            c = 16*step_height - 5*foothold - 11*current_foot - 4*initial_speed
            d = initial_speed
            e = current_foot
            return a*val**4 + b*val**3 + c*val**2 + d*val + e
        
        initial_speed = - ref_lin_vel / (jnp.linalg.norm(ref_lin_vel) + 1e-6) * clearence_speed

        new_foot_x = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,::3], cubic_splineXY(liftoff_x, foothold_x,initial_speed[0],(new_t-duty_factor)/(1-duty_factor)))
        new_foot_y = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,1::3], cubic_splineXY(liftoff_y, foothold_y,initial_speed[1],(new_t-duty_factor)/(1-duty_factor)))
        new_foot_z = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,2::3], cubic_splineZ(liftoff_z,liftoff_z,liftoff_z + step_height,(new_t-duty_factor)/(1-duty_factor)))

        new_foot = new_foot.at[t,::3].set(new_foot_x)
        new_foot = new_foot.at[t,1::3].set(new_foot_y)
        new_foot = new_foot.at[t,2::3].set(new_foot_z)

        grf_new = grf_new.at[t,2::3].set((new_contact_sequence*mass*9.81/(jnp.sum(new_contact_sequence)+1e-5)))

        return (timer_seq, contact_sequence,new_foot,liftoff_x,liftoff_y,liftoff_z,grf_new)

    liftoff_x = liftoff[::3]
    liftoff_y = liftoff[1::3]
    liftoff_z = liftoff[2::3]
    timer_sequence_in = jnp.tile(t_timer, (N+1, 1))
    init_carry = (timer_sequence_in, contact_sequence,foot_ref,liftoff_x,liftoff_y,liftoff_z,grf_ref)
    timer_sequence, contact_sequence,foot_ref, liftoff_x,liftoff_y,liftoff_z,grf_ref = jax.lax.fori_loop(0,N+1,foot_fn, init_carry)

    liftoff = liftoff.at[::3].set(liftoff_x)
    liftoff = liftoff.at[1::3].set(liftoff_y)
    liftoff = liftoff.at[2::3].set(liftoff_z)

    return jnp.concatenate([p_ref, quat_ref, q_ref, dp_ref, omega_ref, foot_ref, contact_sequence,grf_ref], axis=1),jnp.concatenate([contact_sequence], axis=1), liftoff

@partial(jax.jit, static_argnums=(0,1,2,3))
def reference_generator_srbd(use_terrain_estimator,N,dt,n_contact,mass,foot0,t_timer, x, foot, input, duty_factor, step_freq,step_height,liftoff,contact,clearence_speed):
    p = x[:3]
    quat = x[3:7]
    dp = x[7:10]
    yaw = jnp.arctan2(2*(quat[0]*quat[3] + quat[1]*quat[2]), 1 - 2*(quat[2]*quat[2] + quat[3]*quat[3]))
    Ryaw = jnp.array([[jnp.cos(yaw), -jnp.sin(yaw), 0],[jnp.sin(yaw), jnp.cos(yaw), 0],[0, 0, 1]])
    proprio_height = input[6] + jnp.sum(liftoff[2::3])/n_contact
    p = jnp.array([p[0], p[1], proprio_height])
    if use_terrain_estimator:
        quat_ref = jnp.tile(terrain_orientation(liftoff,Ryaw), (N+1, 1))
    else:
        quat_ref = jnp.tile(jnp.array([1, 0, 0, 0]), (N+1, 1))
    contact_sequence = jnp.zeros(((N+1), n_contact))
    pitch = jnp.arcsin(2 * (quat_ref[0,0] * quat_ref[0,2] - quat_ref[0,3] * quat_ref[0,1]))
    Rpitch = jnp.array([[jnp.cos(pitch), 0, jnp.sin(pitch)], [0, 1, 0], [-jnp.sin(pitch), 0, jnp.cos(pitch)]])
    ref_lin_vel = Ryaw@Rpitch@input[:3]
    ref_ang_vel = input[3:6]
    p_ref_x = jnp.arange(N+1) * dt * ref_lin_vel[0] + p[0]
    p_ref_y = jnp.arange(N+1) * dt * ref_lin_vel[1] + p[1]
    p_ref_z = jnp.ones(N+1) * proprio_height
    p_ref = jnp.stack([p_ref_x, p_ref_y, p_ref_z], axis=1)
    dp_ref = jnp.tile(ref_lin_vel, (N+1, 1))
    omega_ref = jnp.tile(ref_ang_vel, (N+1, 1))
    foot_ref = jnp.tile(foot, (N+1, 1))
    foot_ref_dot = jnp.zeros(((N+1), 3*n_contact))
    foot0_projected = jnp.tile(p, n_contact) + foot0 @ jax.scipy.linalg.block_diag(*([Ryaw] * n_contact)).T
    grf_ref = jnp.zeros((N+1, 3*n_contact))

    #Estimate Early contact
    des_contact, current_timer = timer_run(duty_factor, step_freq, t_timer, dt)
    early_contact = jnp.where(jnp.logical_and(jnp.logical_and(des_contact==0,contact==1),current_timer > 0.5 + 0.5*duty_factor),1,0)
    
    def foot_fn(t,carry):

        new_t, contact_sequence,new_foot,new_foot_dot,liftoff_x,liftoff_y,liftoff_z,grf_new = carry

        new_foot_x = new_foot[t-1,::3]
        new_foot_y = new_foot[t-1,1::3]
        new_foot_z = new_foot[t-1,2::3]

        new_contact_sequence, new_t = timer_run(duty_factor, step_freq, new_t, dt)

        contact_sequence = contact_sequence.at[t,:].set(new_contact_sequence)

        liftoff_x = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_x,liftoff_x)
        liftoff_y = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_y,liftoff_y)
        liftoff_z = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_z,liftoff_z)

        def calc_foothold(direction):
            f1 = 0.5*ref_lin_vel[direction]*duty_factor/step_freq
            f2 = jnp.sqrt(input[6]/9.81)*(dp[direction]-ref_lin_vel[direction])
            f = f1 + f2 + foot0_projected[direction::3]
            return f

        foothold_x = calc_foothold(0)
        foothold_y = calc_foothold(1)

        def cubic_splineXY(current_foot, foothold,initial_velocity,val):
            a0 = current_foot
            a1 = initial_velocity
            a2 = 3*(foothold - current_foot) - 2*initial_velocity
            a3 = initial_velocity - 2*(foothold - current_foot)
            return a0 + a1*val + a2*val**2 + a3*val**3

        def cubic_splineZ(current_foot, foothold, step_height,val):
            
            initial_speed = 0.7

            a = 16*step_height - 8*foothold - 8*current_foot - 2*initial_speed
            b = 5*initial_speed + 14*foothold + 18*current_foot - 32*step_height
            c = 16*step_height - 5*foothold - 11*current_foot - 4*initial_speed
            d = initial_speed
            e = current_foot
            return a*val**4 + b*val**3 + c*val**2 + d*val + e

        def cubic_splineXY_dot(current_foot, foothold,initial_velocity,val):
            a1 = initial_velocity
            a2 = 3*(foothold - current_foot) - 2*initial_velocity
            a3 = initial_velocity - 2*(foothold - current_foot)
            return 2*a2*val + 3*a3*val**2 + a1

        def cubic_splineZ_dot(current_foot, foothold, step_height,val):
            
            initial_speed = 0.7
            a = 16*step_height - 8*foothold - 8*current_foot - 2*initial_speed
            b = 5*initial_speed + 14*foothold + 18*current_foot - 32*step_height
            c = 16*step_height - 5*foothold - 11*current_foot - 4*initial_speed
            d = initial_speed
            return 4*a*val**3 + 3*b*val**2 + 2*c*val + d

        new_foot_x = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,::3], cubic_splineXY(liftoff_x, foothold_x,initial_speed[0],(new_t-duty_factor)/(1-duty_factor)))
        new_foot_y = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,1::3], cubic_splineXY(liftoff_y, foothold_y,initial_speed[1],(new_t-duty_factor)/(1-duty_factor)))
        new_foot_z = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,2::3], cubic_splineZ(liftoff_z,liftoff_z,liftoff_z + step_height,(new_t-duty_factor)/(1-duty_factor)))

        new_foot = new_foot.at[t,::3].set(new_foot_x)
        new_foot = new_foot.at[t,1::3].set(new_foot_y)
        new_foot = new_foot.at[t,2::3].set(new_foot_z)

        new_foot_dot = new_foot_dot.at[t,::3].set(jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), 0, cubic_splineXY_dot(liftoff_x, foothold_x,initial_speed[0],(new_t-duty_factor)/(1-duty_factor))))
        new_foot_dot = new_foot_dot.at[t,1::3].set(jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), 0, cubic_splineXY_dot(liftoff_y, foothold_y,initial_speed[1],(new_t-duty_factor)/(1-duty_factor))))
        new_foot_dot = new_foot_dot.at[t,2::3].set(jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), 0, cubic_splineZ_dot(liftoff_z,liftoff_z,liftoff_z + step_height,(new_t-duty_factor)/(1-duty_factor))))

        # new_foot_ddot = new_foot_ddot.at[t,::3].set(jnp.where(new_contact_sequence>0, 0, cubic_splineXY_ddot(liftoff_x, foothold_x,(new_t-duty_factor)/(1-duty_factor))))
        # new_foot_ddot = new_foot_ddot.at[t,1::3].set(jnp.where(new_contact_sequence>0, 0, cubic_splineXY_ddot(liftoff_y, foothold_y,(new_t-duty_factor)/(1-duty_factor))))
        # new_foot_ddot = new_foot_ddot.at[t,2::3].set(jnp.where(new_contact_sequence>0, 0, cubic_splineZ_ddot(liftoff_z,liftoff_z,liftoff_z + step_height,(new_t-duty_factor)/(1-duty_factor))))

        grf_new = grf_new.at[t,2::3].set((new_contact_sequence*mass*9.81/(jnp.sum(new_contact_sequence)+1e-5)))

        return (new_t, contact_sequence,new_foot,new_foot_dot,liftoff_x,liftoff_y,liftoff_z,grf_new)

    liftoff_x = liftoff[::3]
    liftoff_y = liftoff[1::3]
    liftoff_z = liftoff[2::3]

    initial_speed = - ref_lin_vel / (jnp.linalg.norm(ref_lin_vel) + 1e-6) * clearence_speed

    init_carry = (t_timer, contact_sequence,foot_ref,foot_ref_dot,liftoff_x,liftoff_y,liftoff_z,grf_ref)
    _, contact_sequence,foot_ref,foot_ref_dot, liftoff_x,liftoff_y,liftoff_z,grf_ref = jax.lax.fori_loop(0,N+1,foot_fn, init_carry)

    liftoff = liftoff.at[::3].set(liftoff_x)
    liftoff = liftoff.at[1::3].set(liftoff_y)
    liftoff = liftoff.at[2::3].set(liftoff_z)

    return jnp.concatenate([p_ref, quat_ref, dp_ref, omega_ref,contact_sequence], axis=1),jnp.concatenate([ contact_sequence,foot_ref], axis=1), liftoff , foot_ref_dot

import mujoco
from mujoco import mjx

@partial(jax.jit, static_argnums=(0))
def whole_body_interface(model, mjx_model, contact_id, body_id,sim_frequency,Kp,Kd,qpos,qvel,grf,foot_ref,foot_ref_dot,contact):

    mjx_data = mjx.make_data(model)
    # Update the position and velocity in the data object
    mjx_data = mjx_data.replace(qpos=qpos, qvel=qvel)
    # Perform forward kinematics and dynamics computations
    mjx_data = mjx.fwd_position(mjx_model, mjx_data)
    mjx_data = mjx.fwd_velocity(mjx_model, mjx_data)

    # Extract the mass matrix and bias forces
    M = mjx_data.qM
    D = mjx_data.qfrc_bias

    # Get the positions of the contact points on the legs
    FL_leg = mjx_data.geom_xpos[contact_id[0]]
    FR_leg = mjx_data.geom_xpos[contact_id[1]]
    RL_leg = mjx_data.geom_xpos[contact_id[2]]
    RR_leg = mjx_data.geom_xpos[contact_id[3]]

    # Compute the Jacobians for each leg
    J_FL, _ = mjx.jac(mjx_model, mjx_data, FL_leg, body_id[0])
    J_FR, _ = mjx.jac(mjx_model, mjx_data, FR_leg, body_id[1])
    J_RL, _ = mjx.jac(mjx_model, mjx_data, RL_leg, body_id[2])
    J_RR, _ = mjx.jac(mjx_model, mjx_data, RR_leg, body_id[3])

    # Concatenate the Jacobians into a single matrix
    J = jnp.concatenate([J_FL, J_FR, J_RL, J_RR], axis=1)
    # Concatenate the positions of the legs into a single vector
    current_leg = jnp.concatenate([FL_leg, FR_leg, RL_leg, RR_leg], axis=0)
    current_leg_dot = J.T @ mjx_data.qvel
    cartesian_space_action = Kp@(foot_ref-current_leg) + Kd@(foot_ref_dot-current_leg_dot)
    tau_fb_lin = D[6:] + (M @ jnp.linalg.pinv(J.T) @ (cartesian_space_action))[6:]
    tau_mpc = -(J@grf)[6:]
    tau_PD = (J @ cartesian_space_action)[6:]
    contact_mask = jnp.array([contact[0],contact[0],contact[0],contact[1],contact[1],contact[1],contact[2],contact[2],contact[2],contact[3],contact[3],contact[3]])
    tau = tau_mpc*contact_mask + (1-contact_mask)*(tau_fb_lin) 

    return tau , J

@partial(jax.jit, static_argnums=(0,1,2,3))
def reference_barell_roll(N,dt,n_joints,n_contact,foot0,q0):
    # Keep the historic misspelled symbol; external users already import it.
    from mpx.config import config_barrel_roll as barrel_config

    if N != barrel_config.N + 1:
        raise ValueError("barrel-roll reference requires one node per control boundary")

    t1 = barrel_config.INITIAL_STANCE_DURATION
    t2 = barrel_config.LATERAL_SUPPORT_DURATION
    t3 = barrel_config.FLIGHT_DURATION
    t4 = barrel_config.LANDING_DURATION
    b1 = t1
    b2 = b1 + t2
    b3 = b2 + t3
    b4 = b3 + t4
    i1 = int(round(b1 / dt))
    i2 = int(round(b2 / dt))
    i3 = int(round(b3 / dt))
    i4 = int(round(b4 / dt))
    node = jnp.arange(N)

    def phase(start, end):
        return jnp.clip((node - start) / (end - start), 0.0, 1.0)

    def smoothstep(value):
        value = jnp.clip(value, 0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    def blend(start, end, value):
        amount = smoothstep(value)
        return start + amount[..., None] * (end - start)

    def hermite(s, duration, p_start, v_start, p_end, v_end):
        s2 = s * s
        s3 = s2 * s
        position = (
            (2.0 * s3 - 3.0 * s2 + 1.0) * p_start
            + (s3 - 2.0 * s2 + s) * duration * v_start
            + (-2.0 * s3 + 3.0 * s2) * p_end
            + (s3 - s2) * duration * v_end
        )
        velocity = (
            (6.0 * s2 - 6.0 * s) * p_start
            + (3.0 * s2 - 4.0 * s + 1.0) * duration * v_start
            + (-6.0 * s2 + 6.0 * s) * p_end
            + (3.0 * s2 - 2.0 * s) * duration * v_end
        ) / duration
        return position, velocity

    gravity = 9.81
    takeoff_velocity_z = (
        barrel_config.BARREL_TOUCHDOWN_HEIGHT
        - barrel_config.BARREL_TAKEOFF_HEIGHT
        + 0.5 * gravity * t3 * t3
    ) / t3
    touchdown_velocity_z = takeoff_velocity_z - gravity * t3

    crouch_z, crouch_dz = hermite(
        phase(0, i1),
        t1,
        barrel_config.BARREL_STANCE_HEIGHT,
        0.0,
        barrel_config.BARREL_CROUCH_HEIGHT,
        0.0,
    )
    push_z, push_dz = hermite(
        phase(i1, i2),
        t2,
        barrel_config.BARREL_CROUCH_HEIGHT,
        0.0,
        barrel_config.BARREL_TAKEOFF_HEIGHT,
        takeoff_velocity_z,
    )
    flight_phase = phase(i2, i3)
    flight_time = flight_phase * t3
    flight_z = (
        barrel_config.BARREL_TAKEOFF_HEIGHT
        + takeoff_velocity_z * flight_time
        - 0.5 * gravity * flight_time * flight_time
    )
    flight_dz = takeoff_velocity_z - gravity * flight_time
    landing_z, landing_dz = hermite(
        phase(i3, i4),
        t4,
        barrel_config.BARREL_TOUCHDOWN_HEIGHT,
        touchdown_velocity_z,
        barrel_config.BARREL_LANDING_HEIGHT,
        0.0,
    )
    z = jnp.where(
        node < i1,
        crouch_z,
        jnp.where(
            node < i2,
            push_z,
            jnp.where(
                node < i3,
                flight_z,
                jnp.where(node < i4, landing_z, barrel_config.BARREL_LANDING_HEIGHT),
            ),
        ),
    )
    dz = jnp.where(
        node < i1,
        crouch_dz,
        jnp.where(
            node < i2,
            push_dz,
            jnp.where(node < i3, flight_dz, jnp.where(node < i4, landing_dz, 0.0)),
        ),
    )

    takeoff_y = barrel_config.BARREL_LATERAL_SPEED * t2
    touchdown_y = takeoff_y + barrel_config.BARREL_LATERAL_SPEED * t3
    final_y = touchdown_y + 0.5 * barrel_config.BARREL_LATERAL_SPEED * t4
    push_y, push_dy = hermite(
        phase(i1, i2),
        t2,
        0.0,
        0.0,
        takeoff_y,
        barrel_config.BARREL_LATERAL_SPEED,
    )
    flight_y = takeoff_y + barrel_config.BARREL_LATERAL_SPEED * flight_time
    landing_y, landing_dy = hermite(
        phase(i3, i4),
        t4,
        touchdown_y,
        barrel_config.BARREL_LATERAL_SPEED,
        final_y,
        0.0,
    )
    y = jnp.where(
        node < i1,
        0.0,
        jnp.where(
            node < i2,
            push_y,
            jnp.where(node < i3, flight_y, jnp.where(node < i4, landing_y, final_y)),
        ),
    )
    dy = jnp.where(
        node < i1,
        0.0,
        jnp.where(
            node < i2,
            push_dy,
            jnp.where(
                node < i3,
                barrel_config.BARREL_LATERAL_SPEED,
                jnp.where(node < i4, landing_dy, 0.0),
            ),
        ),
    )
    p_ref = jnp.stack((jnp.zeros_like(y), y, z), axis=1)
    dp_ref = jnp.stack((jnp.zeros_like(dy), dy, dz), axis=1)

    roll_end_index = int(round(barrel_config.ROLL_END_TIME / dt))
    roll_duration = barrel_config.ROLL_END_TIME - b1
    roll_phase = phase(i1, roll_end_index)
    roll_fraction = smoothstep(roll_phase)
    roll_angle = barrel_config.ROLL_DIRECTION_SIGN * 2.0 * jnp.pi * roll_fraction
    roll_speed = (
        barrel_config.ROLL_DIRECTION_SIGN
        * 2.0
        * jnp.pi
        * 6.0
        * roll_phase
        * (1.0 - roll_phase)
        / roll_duration
    )
    roll_speed = jnp.where(
        (node > i1) & (node < roll_end_index), roll_speed, 0.0
    )
    quat_ref = jnp.stack(
        (
            jnp.cos(0.5 * roll_angle),
            jnp.sin(0.5 * roll_angle),
            jnp.zeros_like(roll_angle),
            jnp.zeros_like(roll_angle),
        ),
        axis=1,
    )
    omega_ref = jnp.stack(
        (roll_speed, jnp.zeros_like(roll_speed), jnp.zeros_like(roll_speed)), axis=1
    )

    q0 = jnp.asarray(q0)
    q_crouch = barrel_config.BARREL_CROUCH_Q
    q_push = barrel_config.BARREL_PUSH_OFF_Q
    q_tuck = barrel_config.BARREL_TUCK_Q
    q_touchdown = barrel_config.BARREL_TOUCHDOWN_Q
    q_final = barrel_config.BARREL_FINAL_Q
    q_initial = blend(q0, q_crouch, phase(0, i1))
    q_push_phase = blend(q_crouch, q_push, phase(i1, i2))
    tuck_in_nodes = int(round(barrel_config.BARREL_TUCK_IN_DURATION / dt))
    tuck_out_nodes = int(round(barrel_config.BARREL_TUCK_OUT_DURATION / dt))
    tuck_out_start = int(round(barrel_config.BARREL_TUCK_OUT_START_TIME / dt))
    tuck_out_end = tuck_out_start + tuck_out_nodes
    q_tuck_in = blend(q_push, q_tuck, phase(i2, i2 + tuck_in_nodes))
    q_tuck_out = blend(q_tuck, q_touchdown, phase(tuck_out_start, tuck_out_end))
    recovery_end = tuck_out_end + int(
        round(barrel_config.BARREL_RECOVERY_DURATION / dt)
    )
    q_recovery = blend(q_touchdown, q_final, phase(tuck_out_end, recovery_end))
    q_post_push = jnp.where(
        (node < i2 + tuck_in_nodes)[..., None],
        q_tuck_in,
        jnp.where(
            (node < tuck_out_end)[..., None],
            q_tuck_out,
            jnp.where((node < recovery_end)[..., None], q_recovery, q_final),
        ),
    )
    q_ref = jnp.where(
        (node < i1)[..., None],
        q_initial,
        jnp.where(
            (node < i2)[..., None],
            q_push_phase,
            q_post_push,
        ),
    )

    full_contact = jnp.ones((N, n_contact))
    side_contact = jnp.tile(barrel_config.BARREL_SUPPORT_CONTACTS, (N, 1))
    no_contact = jnp.zeros((N, n_contact))
    contact_sequence = jnp.where(
        (node < i1)[..., None],
        full_contact,
        jnp.where(
            (node < i2)[..., None],
            side_contact,
            jnp.where((node < i3)[..., None], no_contact, full_contact),
        ),
    )

    initial_feet = jnp.asarray(foot0).reshape(n_contact, 3)
    touchdown_feet = initial_feet.at[:, 1].add(final_y)
    touchdown_feet = touchdown_feet.at[:, 2].set(0.0)
    foot_blend = smoothstep(phase(i2, i3))
    foot_ref = (
        initial_feet[None, :, :]
        + foot_blend[:, None, None]
        * (touchdown_feet - initial_feet)[None, :, :]
    ).reshape(N, 3 * n_contact)

    grf_ref = jnp.zeros((N, 3 * n_contact))
    reference = jnp.concatenate(
        (
            p_ref,
            quat_ref,
            q_ref,
            dp_ref,
            omega_ref,
            foot_ref,
            contact_sequence,
            grf_ref,
        ),
        axis=1,
    )
    parameter = jnp.concatenate((contact_sequence, foot_ref), axis=1)
    return reference, parameter


def swing_duration(duty_factor, step_freq):
    """Return swing duration in seconds for a normalized periodic gait."""
    return (1.0 - duty_factor) / step_freq


def cubic_spline_xy(current_foot, foothold, initial_velocity, phase, duration):
    """Cubic swing position with ``initial_velocity`` expressed in m/s."""
    initial_tangent = initial_velocity * duration
    a0 = current_foot
    a1 = initial_tangent
    a2 = 3 * (foothold - current_foot) - 2 * initial_tangent
    a3 = initial_tangent - 2 * (foothold - current_foot)
    return a0 + a1 * phase + a2 * phase**2 + a3 * phase**3


def cubic_spline_xy_dot(
    current_foot, foothold, initial_velocity, phase, duration
):
    """Physical velocity in m/s for :func:`cubic_spline_xy`."""
    initial_tangent = initial_velocity * duration
    a1 = initial_tangent
    a2 = 3 * (foothold - current_foot) - 2 * initial_tangent
    a3 = initial_tangent - 2 * (foothold - current_foot)
    return (a1 + 2 * a2 * phase + 3 * a3 * phase**2) / duration


def quartic_spline_z(
    current_foot,
    foothold,
    peak_height,
    phase,
    duration,
    initial_velocity=0.7,
):
    """Swing height whose requested apex is the actual maximum.

    The historical public name is retained, but the curve is now two cubic
    Hermite segments. This guarantees a zero-velocity apex and landing. The
    liftoff speed is clipped only when it would make the ascent non-monotonic.
    """
    half_duration = duration / 2.0
    max_liftoff_velocity = 3.0 * (peak_height - current_foot) / half_duration
    liftoff_velocity = jnp.clip(initial_velocity, 0.0, max_liftoff_velocity)

    def hermite_position(start, end, start_velocity, end_velocity, local_phase):
        h00 = 2 * local_phase**3 - 3 * local_phase**2 + 1
        h10 = local_phase**3 - 2 * local_phase**2 + local_phase
        h01 = -2 * local_phase**3 + 3 * local_phase**2
        h11 = local_phase**3 - local_phase**2
        return (
            h00 * start
            + h10 * half_duration * start_velocity
            + h01 * end
            + h11 * half_duration * end_velocity
        )

    ascent_phase = 2.0 * phase
    descent_phase = 2.0 * phase - 1.0
    ascent = hermite_position(
        current_foot, peak_height, liftoff_velocity, 0.0, ascent_phase
    )
    descent = hermite_position(
        peak_height, foothold, 0.0, 0.0, descent_phase
    )
    return jnp.where(phase <= 0.5, ascent, descent)


def quartic_spline_z_dot(
    current_foot,
    foothold,
    peak_height,
    phase,
    duration,
    initial_velocity=0.7,
):
    """Physical velocity in m/s for :func:`quartic_spline_z`."""
    half_duration = duration / 2.0
    max_liftoff_velocity = 3.0 * (peak_height - current_foot) / half_duration
    liftoff_velocity = jnp.clip(initial_velocity, 0.0, max_liftoff_velocity)

    def hermite_velocity(start, end, start_velocity, end_velocity, local_phase):
        dh00 = 6 * local_phase**2 - 6 * local_phase
        dh10 = 3 * local_phase**2 - 4 * local_phase + 1
        dh01 = -6 * local_phase**2 + 6 * local_phase
        dh11 = 3 * local_phase**2 - 2 * local_phase
        derivative_by_phase = (
            dh00 * start
            + dh10 * half_duration * start_velocity
            + dh01 * end
            + dh11 * half_duration * end_velocity
        )
        return derivative_by_phase / half_duration

    ascent_phase = 2.0 * phase
    descent_phase = 2.0 * phase - 1.0
    ascent = hermite_velocity(
        current_foot, peak_height, liftoff_velocity, 0.0, ascent_phase
    )
    descent = hermite_velocity(
        peak_height, foothold, 0.0, 0.0, descent_phase
    )
    return jnp.where(phase <= 0.5, ascent, descent)


@partial(jax.jit, static_argnums=(0,1,2,3,4,5))
def reference_generator_bound(use_terrain_estimator,N,dt,n_joints,n_contact,mass,foot0,q0,t_timer, x, foot, input, duty_factor, step_freq,step_height,liftoff,contact,clearence_speed):
    p = x[:3]
    quat = x[3:7]
    # q = x[7:7+n_joints]
    dp = x[7+n_joints:10+n_joints]
    # omega = x[10+n_joints:13+n_joints]
    # dq = x[13+n_joints:13+2*n_joints]
    yaw = jnp.arctan2(2*(quat[0]*quat[3] + quat[1]*quat[2]), 1 - 2*(quat[2]*quat[2] + quat[3]*quat[3]))
    Ryaw = jnp.array([[jnp.cos(yaw), -jnp.sin(yaw), 0],[jnp.sin(yaw), jnp.cos(yaw), 0],[0, 0, 1]])
    proprio_height = input[6] + jnp.sum(liftoff[2::3])/n_contact
    position_ref_xy = input[7:9] if input.shape[0] >= 9 else p[:2]
    p = jnp.array([position_ref_xy[0], position_ref_xy[1], proprio_height])
    if use_terrain_estimator:
        quat_ref = jnp.tile(terrain_orientation(liftoff,Ryaw), (N+1, 1))
    else:
        quat_ref = jnp.tile(jnp.array([1, 0, 0, 0]), (N+1, 1))
    q_ref = jnp.tile(q0, (N+1, 1))
    contact_sequence = jnp.zeros(((N+1), n_contact))
    pitch = jnp.arcsin(2 * (quat_ref[0,0] * quat_ref[0,2] - quat_ref[0,3] * quat_ref[0,1]))
    Rpitch = jnp.array([[jnp.cos(pitch), 0, jnp.sin(pitch)], [0, 1, 0], [-jnp.sin(pitch), 0, jnp.cos(pitch)]])
    
    ref_lin_vel = Ryaw@Rpitch@input[:3]
    ref_ang_vel = input[3:6]
    p_ref_x = jnp.arange(N+1) * dt * ref_lin_vel[0] + p[0]
    p_ref_y = jnp.arange(N+1) * dt * ref_lin_vel[1] + p[1]
    p_ref_z = jnp.ones(N+1) * proprio_height
    p_ref = jnp.stack([p_ref_x, p_ref_y, p_ref_z], axis=1)
    dp_ref = jnp.tile(ref_lin_vel, (N+1, 1))
    omega_ref = jnp.tile(ref_ang_vel, (N+1, 1))
    foot_ref = jnp.tile(foot, (N+1, 1))
    foot0_projected = jnp.tile(p, n_contact) + foot0 @ jax.scipy.linalg.block_diag(*([Ryaw] * n_contact)).T
    grf_ref = jnp.zeros((N+1, 3*n_contact))
    swing_duration_s = swing_duration(duty_factor, step_freq)

    #Estimate Early contact
    des_contact, current_timer = timer_run(duty_factor, step_freq, t_timer, dt)
    early_contact = jnp.where(jnp.logical_and(jnp.logical_and(des_contact==0,contact==1),current_timer > 0.5 + 0.5*duty_factor),1,0)    

    def foot_fn(t,carry):

        timer_seq, contact_sequence,new_foot,liftoff_x,liftoff_y,liftoff_z,grf_new = carry

        new_foot_x = new_foot[t-1,::3]
        new_foot_y = new_foot[t-1,1::3]
        new_foot_z = new_foot[t-1,2::3]

        new_contact_sequence, new_t = timer_run(duty_factor, step_freq, timer_seq[t-1,:], dt)

        contact_sequence = contact_sequence.at[t,:].set(new_contact_sequence)
        timer_seq = timer_seq.at[t,:].set(new_t)

        liftoff_x = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_x,liftoff_x)
        liftoff_y = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_y,liftoff_y)
        liftoff_z = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_z,liftoff_z)

        def calc_foothold(direction):
            f1 = 0.5*ref_lin_vel[direction]*duty_factor/step_freq
            f2 = jnp.sqrt(input[6]/9.81)*(dp[direction]-ref_lin_vel[direction])
            f = f1 + f2 + foot0_projected[direction::3]
            return f

        foothold_x = calc_foothold(0)
        foothold_y = calc_foothold(1)

        initial_speed = - ref_lin_vel / (jnp.linalg.norm(ref_lin_vel) + 1e-6) * clearence_speed
        swing_phase = (new_t-duty_factor)/(1-duty_factor)

        new_foot_x = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,::3], cubic_spline_xy(liftoff_x, foothold_x,initial_speed[0],swing_phase,swing_duration_s))
        new_foot_y = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,1::3], cubic_spline_xy(liftoff_y, foothold_y,initial_speed[1],swing_phase,swing_duration_s))
        new_foot_z = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,2::3], quartic_spline_z(liftoff_z,liftoff_z,liftoff_z + step_height,swing_phase,swing_duration_s))

        new_foot = new_foot.at[t,::3].set(new_foot_x)
        new_foot = new_foot.at[t,1::3].set(new_foot_y)
        new_foot = new_foot.at[t,2::3].set(new_foot_z)

        grf_new = grf_new.at[t,2::3].set((new_contact_sequence*mass*9.81/(jnp.sum(new_contact_sequence)+1e-5)))

        return (timer_seq, contact_sequence,new_foot,liftoff_x,liftoff_y,liftoff_z,grf_new)

    liftoff_x = liftoff[::3]
    liftoff_y = liftoff[1::3]
    liftoff_z = liftoff[2::3]
    timer_sequence_in = jnp.tile(t_timer, (N+1, 1))
    init_carry = (timer_sequence_in, contact_sequence,foot_ref,liftoff_x,liftoff_y,liftoff_z,grf_ref)
    timer_sequence, contact_sequence,foot_ref, liftoff_x,liftoff_y,liftoff_z,grf_ref = jax.lax.fori_loop(0,N+1,foot_fn, init_carry)

    liftoff = liftoff.at[::3].set(liftoff_x)
    liftoff = liftoff.at[1::3].set(liftoff_y)
    liftoff = liftoff.at[2::3].set(liftoff_z)

    return jnp.concatenate([p_ref, quat_ref, q_ref, dp_ref, omega_ref, foot_ref, contact_sequence,grf_ref], axis=1),jnp.concatenate([contact_sequence], axis=1), liftoff


@partial(jax.jit, static_argnums=(0,1,2,3))
def reference_generator_srbd_bound(use_terrain_estimator,N,dt,n_contact,mass,foot0,t_timer, x, foot, input, duty_factor, step_freq,step_height,liftoff,contact,clearence_speed):
    p = x[:3]
    quat = x[3:7]
    dp = x[7:10]
    yaw = jnp.arctan2(2*(quat[0]*quat[3] + quat[1]*quat[2]), 1 - 2*(quat[2]*quat[2] + quat[3]*quat[3]))
    Ryaw = jnp.array([[jnp.cos(yaw), -jnp.sin(yaw), 0],[jnp.sin(yaw), jnp.cos(yaw), 0],[0, 0, 1]])
    proprio_height = input[6] + jnp.sum(liftoff[2::3])/n_contact
    p = jnp.array([p[0], p[1], proprio_height])
    if use_terrain_estimator:
        quat_ref = jnp.tile(terrain_orientation(liftoff,Ryaw), (N+1, 1))
    else:
        quat_ref = jnp.tile(jnp.array([1, 0, 0, 0]), (N+1, 1))
    contact_sequence = jnp.zeros(((N+1), n_contact))
    pitch = jnp.arcsin(2 * (quat_ref[0,0] * quat_ref[0,2] - quat_ref[0,3] * quat_ref[0,1]))
    Rpitch = jnp.array([[jnp.cos(pitch), 0, jnp.sin(pitch)], [0, 1, 0], [-jnp.sin(pitch), 0, jnp.cos(pitch)]])
    ref_lin_vel = Ryaw@Rpitch@input[:3]
    ref_ang_vel = input[3:6]
    p_ref_x = jnp.arange(N+1) * dt * ref_lin_vel[0] + p[0]
    p_ref_y = jnp.arange(N+1) * dt * ref_lin_vel[1] + p[1]
    p_ref_z = jnp.ones(N+1) * proprio_height
    p_ref = jnp.stack([p_ref_x, p_ref_y, p_ref_z], axis=1)
    dp_ref = jnp.tile(ref_lin_vel, (N+1, 1))
    omega_ref = jnp.tile(ref_ang_vel, (N+1, 1))
    foot_ref = jnp.tile(foot, (N+1, 1))
    foot_ref_dot = jnp.zeros(((N+1), 3*n_contact))
    foot0_projected = jnp.tile(p, n_contact) + foot0 @ jax.scipy.linalg.block_diag(*([Ryaw] * n_contact)).T
    grf_ref = jnp.zeros((N+1, 3*n_contact))
    swing_duration_s = swing_duration(duty_factor, step_freq)

    #Estimate Early contact
    des_contact, current_timer = timer_run(duty_factor, step_freq, t_timer, dt)
    early_contact = jnp.where(jnp.logical_and(jnp.logical_and(des_contact==0,contact==1),current_timer > 0.5 + 0.5*duty_factor),1,0)
    
    def foot_fn(t,carry):

        new_t, contact_sequence,new_foot,new_foot_dot,liftoff_x,liftoff_y,liftoff_z,grf_new = carry

        new_foot_x = new_foot[t-1,::3]
        new_foot_y = new_foot[t-1,1::3]
        new_foot_z = new_foot[t-1,2::3]

        new_contact_sequence, new_t = timer_run(duty_factor, step_freq, new_t, dt)

        contact_sequence = contact_sequence.at[t,:].set(new_contact_sequence)

        liftoff_x = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_x,liftoff_x)
        liftoff_y = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_y,liftoff_y)
        liftoff_z = jnp.where(jnp.logical_and(jnp.logical_not(contact_sequence[t,:]),contact_sequence[t-1,:]),new_foot_z,liftoff_z)

        def calc_foothold(direction):
            f1 = 0.5*ref_lin_vel[direction]*duty_factor/step_freq
            f2 = jnp.sqrt(input[6]/9.81)*(dp[direction]-ref_lin_vel[direction])
            f = f1 + f2 + foot0_projected[direction::3]
            return f

        foothold_x = calc_foothold(0)
        foothold_y = calc_foothold(1)

        swing_phase = (new_t-duty_factor)/(1-duty_factor)
        new_foot_x = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,::3], cubic_spline_xy(liftoff_x, foothold_x,initial_speed[0],swing_phase,swing_duration_s))
        new_foot_y = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,1::3], cubic_spline_xy(liftoff_y, foothold_y,initial_speed[1],swing_phase,swing_duration_s))
        new_foot_z = jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), new_foot[t-1,2::3], quartic_spline_z(liftoff_z,liftoff_z,liftoff_z + step_height,swing_phase,swing_duration_s))

        new_foot = new_foot.at[t,::3].set(new_foot_x)
        new_foot = new_foot.at[t,1::3].set(new_foot_y)
        new_foot = new_foot.at[t,2::3].set(new_foot_z)

        new_foot_dot = new_foot_dot.at[t,::3].set(jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), 0, cubic_spline_xy_dot(liftoff_x, foothold_x,initial_speed[0],swing_phase,swing_duration_s)))
        new_foot_dot = new_foot_dot.at[t,1::3].set(jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), 0, cubic_spline_xy_dot(liftoff_y, foothold_y,initial_speed[1],swing_phase,swing_duration_s)))
        new_foot_dot = new_foot_dot.at[t,2::3].set(jnp.where(jnp.logical_or(new_contact_sequence>0,early_contact==1), 0, quartic_spline_z_dot(liftoff_z,liftoff_z,liftoff_z + step_height,swing_phase,swing_duration_s)))

        # new_foot_ddot = new_foot_ddot.at[t,::3].set(jnp.where(new_contact_sequence>0, 0, cubic_splineXY_ddot(liftoff_x, foothold_x,(new_t-duty_factor)/(1-duty_factor))))
        # new_foot_ddot = new_foot_ddot.at[t,1::3].set(jnp.where(new_contact_sequence>0, 0, cubic_splineXY_ddot(liftoff_y, foothold_y,(new_t-duty_factor)/(1-duty_factor))))
        # new_foot_ddot = new_foot_ddot.at[t,2::3].set(jnp.where(new_contact_sequence>0, 0, cubic_splineZ_ddot(liftoff_z,liftoff_z,liftoff_z + step_height,(new_t-duty_factor)/(1-duty_factor))))

        grf_new = grf_new.at[t,2::3].set((new_contact_sequence*mass*9.81/(jnp.sum(new_contact_sequence)+1e-5)))

        return (new_t, contact_sequence,new_foot,new_foot_dot,liftoff_x,liftoff_y,liftoff_z,grf_new)

    liftoff_x = liftoff[::3]
    liftoff_y = liftoff[1::3]
    liftoff_z = liftoff[2::3]

    initial_speed = - ref_lin_vel / (jnp.linalg.norm(ref_lin_vel) + 1e-6) * clearence_speed

    init_carry = (t_timer, contact_sequence,foot_ref,foot_ref_dot,liftoff_x,liftoff_y,liftoff_z,grf_ref)
    _, contact_sequence,foot_ref,foot_ref_dot, liftoff_x,liftoff_y,liftoff_z,grf_ref = jax.lax.fori_loop(0,N+1,foot_fn, init_carry)

    liftoff = liftoff.at[::3].set(liftoff_x)
    liftoff = liftoff.at[1::3].set(liftoff_y)
    liftoff = liftoff.at[2::3].set(liftoff_z)

    return jnp.concatenate([p_ref, quat_ref, dp_ref, omega_ref,contact_sequence], axis=1),jnp.concatenate([ contact_sequence,foot_ref], axis=1), liftoff , foot_ref_dot
