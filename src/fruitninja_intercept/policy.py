"""Deadline-bounded search and execution over verified intercept legs."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
import time

import numpy as np


@dataclass
class SearchResult:
  legs: list
  elapsed: float
  finished: float
  failure: str | None


class InterceptPolicy:
  def __init__(self, planner, validator, worker: ThreadPoolExecutor, lead=2, depth=2, reference=False):
    self.planner, self.validator, self.worker = planner, validator, worker
    self.dt, self.lead, self.depth = planner.cfg.dt, lead, depth
    self.reference = reference
    self.active = None
    self.tail = []
    self.pending = None
    self.handoff_checked = False
    self.seen = set()
    self.retry = 0
    self.records = []

  def _search(self, q, v, t, fruits, stop_tick, deadline, predict, depth, fallback):
    started = time.perf_counter()
    pl = self.planner
    stats = dict(ik=0, screened=0)

    def validate(leg, fruit, limit):
      return self.validator.validate(pl, leg, fruit, limit)

    def connection(q, v, t, key, fruit, limit):
      lo = round(t / self.dt) + 1
      hi = min(stop_tick, int(fruit.landing_time(pl.cfg.z_floor) / self.dt))
      return pl.plan_leg(q, v, t, fruit, lo, hi, validate, target=key,
                         deadline=limit, stats=stats)

    if predict:
      self.validator.reset(q, v)
      for _ in range(self.lead):
        self.validator.step(pl.hold(self.validator.data.qpos))
      q, v = self.validator.data.qpos.copy(), self.validator.data.qvel.copy()
    ordered = sorted(fruits.items(), key=lambda item: item[1].landing_time(pl.cfg.z_floor))
    best, score = [], (0, 0.0, 0.0)
    found = False
    # Keep a verified single-cut incumbent before spending time on another cut.
    for key, fruit in ordered:
      if time.perf_counter() >= deadline:
        break
      first = connection(q, v, t, key, fruit, deadline - 0.004)
      if first is None:
        continue
      found = True
      recovery = pl.recover(*first.goal_state, validate, deadline)
      if recovery is None:
        continue
      first = replace(first, recovery=recovery)
      candidate = [first, recovery]
      rank = (1, -max(leg.margin for leg in candidate), -first.segment.t1)
      if rank > score:
        best, score = candidate, rank
      if not fallback.done():
        now = time.perf_counter()
        fallback.set_result(SearchResult(candidate, now - started, now, None))
      if depth == 1:
        break
      for second_key, second_fruit in ordered:
        if second_key == key or time.perf_counter() >= deadline:
          continue
        second = connection(*first.goal_state, second_key, second_fruit, deadline - 0.004)
        if second is None:
          continue
        recovery = pl.recover(*second.goal_state, validate, deadline)
        if recovery is not None:
          candidate = [first, replace(second, recovery=recovery), recovery]
          rank = (2, -max(leg.margin for leg in candidate), -second.segment.t1)
          if rank > score:
            best, score = candidate, rank
    if not best and not ordered and np.max(np.abs(v)) > 0.15:
      recovery = pl.recover(q, v, t, validate, deadline)
      if recovery is not None:
        best = [recovery]
    finished = time.perf_counter()
    failure = None
    if not best:
      if finished >= deadline:
        failure = "search_budget_exhausted"
      elif found:
        failure = "no_valid_recovery"
      elif stats["screened"]:
        failure = "held_rollout_failed"
      elif stats["ik"]:
        failure = "no_limit_feasible_connection"
      else:
        failure = "no_reachable_candidate"
    return SearchResult(best, finished - started, finished, failure)

  def __call__(self, tick, q, v, fruits, stop_tick, release):
    t = tick * self.dt
    completed = None
    if self.active is not None and t >= self.active.segment.t1 - 1e-9:
      completed, self.active = self.active, None
    if self.pending is not None:
      handoff, deadline, committed, snapshot, fallback, future = self.pending
      if tick >= handoff and not self.handoff_checked:
        self.handoff_checked = True
        current = self.active or completed
        identity_ok = (committed is None and current is None) or (
          committed is not None and current is not None
          and committed.target == current.target
          and abs(committed.segment.t1 - current.segment.t1) < 1e-9
        )
        timely = tick == handoff and time.perf_counter() < deadline + self.dt
        results = [task.result() for task in (future, fallback) if task.done()]
        accepted = False
        selected = []
        result = results[0] if results else None
        if timely and identity_ok:
          for option in results:
            if option.finished > deadline:
              continue
            legs = self._live_prefix(option.legs, fruits)
            if not legs or (committed is None and not self._matches(legs[0].segment, q, v)):
              continue
            if committed is not None:
              old_count = sum(leg.target in fruits for leg in self.tail)
              if sum(leg.target is not None for leg in legs) < old_count:
                continue
            self.tail = selected = legs
            result = option
            accepted = True
            break
        late = not timely or not any(option.finished <= deadline for option in results)
        status = ("installed" if accepted else "late" if late else
                  (result.failure if result else None) or "stale_handoff")
        self.records.append(dict(status=status,
                                 search_s=result.elapsed if result else time.perf_counter() - snapshot,
                                 handoff_s=time.perf_counter() - snapshot, accepted=accepted,
                                 planned_cuts=sum(leg.target is not None for leg in selected)))
      if self.handoff_checked and future.done():
        self.pending = None
    if self.active is None:
      if self.tail and self.tail[0].target is not None and self.tail[0].target not in fruits:
        self.tail.clear()
      if self.tail and t >= self.tail[0].segment.t0 - 1e-9:
        leg = self.tail.pop(0)
        if abs(t - leg.segment.t0) < 1e-8 and self._matches(leg.segment, q, v):
          self.active = leg
        else:
          self.tail.clear()
      if self.active is None and completed is not None and completed.recovery is not None:
        backup = completed.recovery
        if self._matches(backup.segment, q, v):
          self.tail.clear()
          self.active = backup

    self.seen.intersection_update(fruits)
    active = self.active
    # A committed recovery remains short and can finish while searches retry.
    new_fruit = bool(fruits.keys() - self.seen)
    idle = active is None and not self.tail
    start = tick + self.lead
    needs_recovery = idle and np.max(np.abs(v)) > 0.15
    if (self.pending is None and start < stop_tick
        and (new_fruit or (idle and (fruits or needs_recovery) and tick >= self.retry))):
      qs, vs, ts = q.copy(), v.copy(), start * self.dt
      committed = None
      predict = active is None
      if active is not None and active.segment.t1 >= ts - 1e-9:
        committed = active
        qs, vs, ts = active.goal_state
      if predict or committed is not None:
        free = {key: fruit for key, fruit in fruits.items()
                if committed is None or key != committed.target}
        depth = self.depth - int(committed is not None and committed.target is not None)
        deadline = float('inf') if self.reference else release + self.lead * self.dt
        snapshot = time.perf_counter()
        if depth > 0 and (free or needs_recovery) and snapshot < deadline:
          fallback = Future()
          future = self.worker.submit(
            self._search, qs, vs, ts, free, stop_tick, deadline - 0.002, predict, depth, fallback
          )
          self.pending = (start, deadline, committed, snapshot, fallback, future)
          self.handoff_checked = False
          self.seen.update(fruits)
          self.retry = tick + 3
    if self.active is None:
      return self.planner.hold(q)
    seg, action = self.planner.track(self.active.segment, t, q, v)
    self.active = replace(self.active, segment=seg)
    return action

  @staticmethod
  def _live_prefix(legs, fruits):
    for index, leg in enumerate(legs):
      if leg.target is not None and leg.target not in fruits:
        if index == 0:
          return []
        prefix = legs[:index]
        recovery = prefix[-1].recovery
        return prefix + [recovery] if recovery is not None else []
    return legs

  @staticmethod
  def _matches(seg, q, v):
    return bool(np.max(np.abs(q - seg.q0)) <= 0.035
                and np.max(np.abs(v - seg.v0)) <= 0.35)
