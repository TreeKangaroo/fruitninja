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
  def __init__(self, planner, validator, worker: ThreadPoolExecutor, lead=2, depth=2,
               reference=False, *, first_feasible=False):
    self.planner, self.validator, self.worker = planner, validator, worker
    self.dt, self.lead, self.depth = planner.cfg.dt, lead, depth
    self.reference = reference
    self.first_feasible = first_feasible
    self.active = None
    self.tail = []
    self.pending = None
    self.handoff_checked = False
    self.seen = set()
    self.retry = 0
    self.records = []
    self.reposition_bucket = 0
    self.repositions_started = 0

  def _search(self, q, v, t, fruits, stop_tick, deadline, predict, depth, fallback,
              reposition=False):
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
    if reposition:
      leg = pl.plan_reposition(q, v, t, stop_tick, validate, deadline)
      finished = time.perf_counter()
      return SearchResult([leg] if leg is not None else [], finished - started, finished,
                          None if leg is not None else "no_feasible_reposition")
    ordered = sorted(fruits.items(), key=lambda item: item[1].landing_time(pl.cfg.z_floor))
    best, score = [], (0, 0.0, 0.0)
    # Keep a verified single-cut incumbent before spending time on another cut.
    for index, (key, fruit) in enumerate(ordered):
      now = time.perf_counter()
      if now >= deadline:
        break
      share = (deadline - now) / max(1, len(ordered) - index)
      first = connection(q, v, t, key, fruit, min(deadline, now + 1.5 * share))
      if first is None:
        continue
      candidate = [first]
      rank = (1, -first.margin, -first.segment.t1)
      if not best or (not self.first_feasible and rank > score):
        best, score = candidate, rank
      if not fallback.done():
        now = time.perf_counter()
        fallback.set_result(SearchResult(candidate, now - started, now, None))
      if depth == 1:
        break
      for second_key, second_fruit in ordered:
        if second_key == key or time.perf_counter() >= deadline:
          continue
        second = connection(*first.goal_state, second_key, second_fruit, deadline)
        if second is None:
          continue
        candidate = [first, second]
        if self.first_feasible:
          finished = time.perf_counter()
          if finished <= deadline:
            return SearchResult(candidate, finished - started, finished, None)
          break
        rank = (2, -max(first.margin, second.margin), -second.segment.t1)
        if rank > score:
          best, score = candidate, rank
    finished = time.perf_counter()
    failure = None
    if not best:
      if finished >= deadline:
        failure = "search_budget_exhausted"
      elif stats["screened"]:
        failure = "held_rollout_failed"
      elif stats["ik"]:
        failure = "no_limit_feasible_connection"
      else:
        failure = "no_reachable_candidate"
    return SearchResult(best, finished - started, finished, failure)

  def __call__(self, tick, q, v, fruits, stop_tick, release, miss_streak=0):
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
        targets = {leg.target for leg in selected if leg.target is not None}
        if targets and committed is not None and committed.target in fruits:
          targets.add(committed.target)
        self.records.append(dict(status=status,
                                 search_s=result.elapsed if result else time.perf_counter() - snapshot,
                                 handoff_s=time.perf_counter() - snapshot, accepted=accepted,
                                 planned_cuts=len(targets)))
      if self.handoff_checked and future.done():
        self.pending = None
    if self.active is None:
      if self.tail and self.tail[0].target is not None and self.tail[0].target not in fruits:
        self.tail.clear()
      if self.tail and t >= self.tail[0].segment.t0 - 1e-9:
        leg = self.tail.pop(0)
        if abs(t - leg.segment.t0) < 1e-8 and self._matches(leg.segment, q, v):
          self.active = leg
          self.repositions_started += int(leg.target is None)
        else:
          self.tail.clear()
    self.seen.intersection_update(fruits)
    active = self.active
    new_fruit = bool(fruits.keys() - self.seen)
    idle = active is None and not self.tail
    start = tick + self.lead
    bucket = miss_streak // 3
    if bucket < self.reposition_bucket:
      self.reposition_bucket = bucket
    home = self.planner.home
    reposition = (idle and bucket > self.reposition_bucket and home is not None
                  and np.max(np.abs(q - home)) > 0.20)
    if (self.pending is None and start < stop_tick
        and (reposition or new_fruit or (idle and fruits and tick >= self.retry))):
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
        if depth > 0 and (free or reposition) and snapshot < deadline:
          fallback = Future()
          future = self.worker.submit(
            self._search, qs, vs, ts, free, stop_tick, deadline - 0.002, predict, depth, fallback,
            reposition,
          )
          self.pending = (start, deadline, committed, snapshot, fallback, future)
          self.handoff_checked = False
          if reposition:
            self.reposition_bucket = bucket
            self.seen.clear()
          else:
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
        return legs[:index]
    return legs

  @staticmethod
  def _matches(seg, q, v):
    return bool(np.max(np.abs(q - seg.q0)) <= 0.035
                and np.max(np.abs(v - seg.v0)) <= 0.35)
