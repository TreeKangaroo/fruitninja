"""Direct NumPy calls to C generated from the existing CasADi arm model."""

import ctypes as ct
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
from threading import local

import numpy as np


class GeneratedFunction:
  """Call a dense CasADi C function with thread-local scratch space."""

  def __init__(self, library, name, shapes):
    self.evaluate = getattr(library, name)
    self.evaluate.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p),
                              ct.POINTER(ct.c_int), ct.POINTER(ct.c_double), ct.c_int]
    self.evaluate.restype = ct.c_int
    sizes = (ct.c_int * 4)()
    work = getattr(library, f"{name}_work")
    if work(*(ct.byref(sizes, index * ct.sizeof(ct.c_int)) for index in range(4))):
      raise RuntimeError(f"Cannot determine workspace size for {name}")
    self.sizes = tuple(sizes)
    self.shapes = shapes
    self.cache = local()

  def __call__(self, *values):
    if not hasattr(self.cache, "workspace"):
      na, nr, ni, nw = self.sizes
      self.cache.workspace = ((ct.c_void_p * na)(), (ct.c_void_p * nr)(),
                              (ct.c_int * ni)(), (ct.c_double * nw)())
    args, results, iw, w = self.cache.workspace
    inputs = tuple(np.asarray(value, dtype=np.float64, order="F") for value in values)
    outputs = tuple(np.empty(shape, dtype=np.float64, order="F") for shape in self.shapes)
    for index, value in enumerate(inputs):
      args[index] = value.ctypes.data
    for index, value in enumerate(outputs):
      results[index] = value.ctypes.data
    if self.evaluate(args, results, iw, w, 0):
      raise RuntimeError("Generated arm model evaluation failed")
    return outputs[0] if len(outputs) == 1 else outputs


def compile_arm_functions(fns):
  """Build the experiment's shared library once per process."""
  import casadi as ca

  position, jacobian, dynamics = (fns[key] for key in
                                  ("ee_pos", "ee_jacobian", "inverse_dynamics"))
  n = position.size1_in(0)
  q = ca.SX.sym("q", n)
  qv, vv, av = (ca.SX.sym(name, n, 5) for name in ("qv", "vv", "av"))
  v, a = (ca.SX.sym(name, n) for name in ("v", "a"))
  specs = {
    "blade_pose_jac": (ca.Function("blade_pose_jac", [q], [
      ca.densify(position(q)), ca.densify(jacobian(q))
    ]), ((3,), (3, n))),
    "arm_torque": (ca.Function("arm_torque", [q, v, a], [
      ca.densify(dynamics(q, v, a))
    ]), ((n,),)),
    "arm_torque_batch": (ca.Function("arm_torque_batch", [qv, vv, av], [
      ca.densify(dynamics.map(5)(qv, vv, av))
    ]), ((n, 5),)),
  }
  generator = ca.CodeGenerator("arm_model.c", {"casadi_int": "int"})
  for function, _ in specs.values():
    generator.add(function)
  with TemporaryDirectory(prefix="fruitninja-c-") as directory:
    compiler = shlex.split(os.environ.get("CC", "cc"))
    library_path = Path(directory) / "arm_model.so"
    source = generator.generate(directory + os.sep)
    build = subprocess.run([*compiler, "-O3", "-shared", "-fPIC", source,
                            "-o", str(library_path), "-lm"], capture_output=True, text=True)
    if build.returncode:
      raise RuntimeError(f"Could not compile the arm model\n{build.stderr}")
    library = ct.CDLL(str(library_path))
  return {name: GeneratedFunction(library, name, shapes) for name, (_, shapes) in specs.items()}
