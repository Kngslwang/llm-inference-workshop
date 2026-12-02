"""Bounded prompt-prefix indexes over inference-owned KV snapshots."""

from collections import OrderedDict
from dataclasses import dataclass, field


class PrefixCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.dirty = False

    def remember(self, tokens, cache):
        if not self.capacity:
            return
        tokens = tuple(tokens)
        snapshot = cache.fork(len(tokens))
        previous = self.entries.pop(tokens, None)
        if previous is not None:
            previous.close()
        self.entries[tokens] = snapshot
        self.dirty = True
        while len(self.entries) > self.capacity:
            self.evict()

    def evict(self):
        if not self.entries:
            return False
        _, cache = self.entries.popitem(last=False)
        cache.close()
        self.dirty = True
        return True

    def close(self):
        while self.evict():
            pass

    def hit_length(self, tokens):
        return self.match(tuple(tokens[:-1]))[0]

    def lookup(self, tokens):
        length, key = self.match(tuple(tokens[:-1]))
        # Recompute the last prompt token to obtain next-token logits.
        if length == 0:
            return 0, None
        self.entries.move_to_end(key)
        return length, self.entries[key].fork(length)


class NoPrefixCache(PrefixCache):
    def __init__(self):
        super().__init__(0)

    def match(self, tokens):
        return 0, None


class HashPrefixCache(PrefixCache):
    """Hash complete token blocks, plus each stored prompt's tail."""

    def __init__(self, capacity, block_size):
        super().__init__(capacity)
        self.block_size = block_size
        self.index = {}

    def match(self, tokens):
        size = self.block_size
        if self.dirty:
            self.index.clear()
            for entry in self.entries:
                lengths = {*range(size, len(entry), size), len(entry), len(entry) - 1}
                for length in lengths:
                    if length:
                        self.index[entry[:length]] = entry
            self.dirty = False
        lengths = dict.fromkeys([len(tokens), *range(len(tokens) // size * size, 0, -size)])
        for length in lengths:
            key = self.index.get(tokens[:length])
            if key is not None:
                return length, key
        return 0, None


@dataclass
class RadixNode:
    edge: tuple = ()
    entry: tuple = ()
    children: dict = field(default_factory=dict)


def common_prefix(left, right):
    count = 0
    for a, b in zip(left, right):
        if a != b:
            break
        count += 1
    return count


class RadixPrefixCache(PrefixCache):
    """Compressed token edges support reuse on non-block boundaries."""

    def __init__(self, capacity):
        super().__init__(capacity)
        self.root = RadixNode()

    def insert(self, entry):
        node = self.root
        rest = entry
        while rest:
            edge = node.children.get(rest[0])
            if edge is None:
                node.children[rest[0]] = RadixNode(rest, entry)
                return
            matched = common_prefix(rest, edge.edge)
            if matched == len(edge.edge):
                node = edge
                rest = rest[matched:]
                continue
            shared = RadixNode(edge.edge[:matched], edge.entry)
            node.children[rest[0]] = shared
            edge.edge = edge.edge[matched:]
            shared.children[edge.edge[0]] = edge
            rest = rest[matched:]
            if rest:
                shared.children[rest[0]] = RadixNode(rest, entry)
            return

    def match(self, tokens):
        if self.dirty:
            self.root = RadixNode()
            for entry in self.entries:
                self.insert(entry)
            self.dirty = False
        node = self.root
        total = 0
        key = None
        while total < len(tokens):
            child = node.children.get(tokens[total])
            if child is None:
                break
            matched = common_prefix(tokens[total:], child.edge)
            total += matched
            key = child.entry
            if matched < len(child.edge):
                break
            node = child
        return total, key
