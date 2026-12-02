"""Admission policy for fixed, continuous, and prefix-aware batches."""

from collections import OrderedDict

from . import SchedulerStrategy


class BatchScheduler:
    def __init__(self, strategy, slots, capacity):
        self.strategy = SchedulerStrategy(strategy)
        self.slots = slots
        self.capacity = capacity
        self.waiting = OrderedDict()
        self.active = OrderedDict()
        self.tick = 0

    def enqueue(self, request):
        if request.reservation > self.capacity:
            raise ValueError("request exceeds the configured KV cache capacity")
        self.waiting[request.id] = (self.tick, request)

    def admit(self, hit_length):
        self.tick += 1
        if self.strategy is SchedulerStrategy.STATIC and self.active:
            return []
        free = self.capacity - sum(item.reservation for item in self.active.values())
        ordered = list(self.waiting.values())
        if self.strategy is SchedulerStrategy.CACHE_AWARE:
            # Aged requests outrank hits so repeated prefixes cannot block the queue.
            ordered.sort(key=lambda pair: (
                self.tick - pair[0] < 8,
                -hit_length(pair[1].prompt) if self.tick - pair[0] < 8 else 0,
                pair[0],
            ))
        admitted = []
        for queued, request in ordered:
            if len(self.active) == self.slots:
                break
            if request.reservation <= free:
                self.waiting.pop(request.id)
                self.active[request.id] = request
                free -= request.reservation
                admitted.append(request)
            elif self.strategy is not SchedulerStrategy.CACHE_AWARE or self.tick - queued >= 8:
                break
        return admitted

    def remove(self, request_id):
        waiting = self.waiting.pop(request_id, None)
        return waiting[1] if waiting is not None else self.active.pop(request_id, None)

    @property
    def has_work(self):
        return bool(self.waiting or self.active)
