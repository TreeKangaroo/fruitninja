"""Publish the native interception scene to a loopback-only browser viewer."""

from contextlib import contextmanager

import mujoco


@contextmanager
def browser_view(model, port):
  import viser
  from mjviser import ViserMujocoScene

  server = viser.ViserServer(host="127.0.0.1", port=port, label="Fruit interception")
  try:
    server.initial_camera.position = (2.4, 2.2, 1.7)
    server.initial_camera.look_at = (0.35, 0.0, 0.7)
    scene = ViserMujocoScene(server, model, num_envs=1)
    # Forward the render snapshot separately so visualization cannot alter the
    # simulation's pre-forward blade positions used by the slice detector.
    snapshot = mujoco.MjData(model)

    def publish(data):
      snapshot.qpos[:] = data.qpos
      snapshot.mocap_pos[:] = data.mocap_pos
      snapshot.mocap_quat[:] = data.mocap_quat
      mujoco.mj_kinematics(model, snapshot)
      scene.update_from_mjdata(snapshot)

    print(f"Open http://localhost:{server.get_port()} in your browser.", flush=True)
    yield publish
  finally:
    server.stop()
