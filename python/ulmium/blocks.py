"""KV block pool with reference counts and prefix reuse."""

from collections import Counter, OrderedDict
from itertools import islice


class BlockPool:
    """Hands out KV blocks and remembers the contents of full ones.

    A released block keeps its contents until the block is needed again, so a
    later request with the same prefix can pick it up without recomputing it.
    """

    def __init__(self, count: int):
        self._free = OrderedDict((i, None) for i in range(count))  # oldest first
        self._refs = [0] * count
        self._key_of = {}  # block -> key
        self._block_of = {}  # key -> (block, prefix id)
        self._after = Counter()  # prefix id -> known blocks that continue it
        self._next_id = 0

    @property
    def free(self) -> int:
        return len(self._free)

    @property
    def remembered(self) -> int:
        """Free blocks with contents that a later request may use."""
        return sum(block in self._key_of for block in self._free)

    @property
    def count(self) -> int:
        return len(self._refs)

    def grow(self, count: int):
        """Adds empty blocks, which are used first, until there are this many."""
        for block in range(self.count, count):
            self._free[block] = None
            self._free.move_to_end(block, last=False)
            self._refs.append(0)

    def forgets(self, blocks: int) -> bool:
        """Whether allocating this many blocks loses the contents of others, or fails."""
        # The ones without contents come first.
        return blocks > self.free or any(b in self._key_of for b in islice(self._free, blocks))

    def allocate(self) -> int | None:
        if not self._free:
            return None
        block, _ = self._free.popitem(last=False)
        key = self._key_of.pop(block, None)
        if key is not None:
            del self._block_of[key]
            self._after[key[0]] -= 1
            if not self._after[key[0]]:
                del self._after[key[0]]
        self._refs[block] = 1
        return block

    def release(self, blocks: list[int]):
        # Reversed, so that the end of a prefix is evicted before its start.
        for block in reversed(blocks):
            self._refs[block] -= 1
            if self._refs[block] == 0:
                self._free[block] = None
                if block not in self._key_of:
                    self._free.move_to_end(block, last=False)

    def publish(self, block: int, parent: int, tokens: tuple) -> int:
        """Records what a full block holds and returns an id for that prefix.

        parent is the id of the prefix before the block, or 0.
        """
        key = (parent, tokens)
        if key in self._block_of:  # another request computed the same prefix
            return self._block_of[key][1]
        self._next_id += 1
        self._block_of[key] = (block, self._next_id)
        self._key_of[block] = key
        self._after[parent] += 1
        return self._next_id

    def continues(self, prefix: int) -> bool:
        """Whether it knows a full block after this prefix."""
        return prefix in self._after

    def lookup(self, parent: int, tokens: tuple) -> tuple[int, int] | None:
        """Takes a reference to a block that holds tokens after parent.

        Returns the block and the id of the longer prefix.
        """
        found = self._block_of.get((parent, tokens))
        if found is None:
            return None
        block, prefix = found
        if self._refs[block] == 0:
            del self._free[block]
        self._refs[block] += 1
        return block, prefix
